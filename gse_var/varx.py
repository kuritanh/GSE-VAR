from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .data import VARXLaggedDataset, construct_varx_lagged_dataset
from .models import GSEVARX
from .exogenous import ExogenousLayout
from .training import (
    GSEVARTrainingConfig, _training_batches, _make_optimizer, _resolve_device,
    _validate_config, _smoothness_losses, _adam_disarm_step,
)



@dataclass(frozen=True)
class GSEVARXTrainingConfig(GSEVARTrainingConfig):
    """DisARM training with separate endogenous and exogenous selection costs.

    ``None`` exogenous overrides inherit the corresponding endogenous value.
    Each packed feature represents one physical source/lag selection route.

    Attributes:
        exog_order: Largest external lag in the uniform-lag representation.
        include_current_exog: Whether to include external values at the prediction time.
        lambda_l0_exog: External gate-selection weight, or None to inherit the endogenous weight.
        lambda_smooth_exog: External smoothness weight, or None to inherit the endogenous weight.
        lambda_jacobian_exog: External Jacobian penalty weight, or None to inherit the endogenous weight.
        exogenous_gate_probability_init: Initial external gate probability.
        early_stopping: Whether to stop training using validation loss.
        early_stopping_patience: Number of validation checks allowed without sufficient improvement.
        early_stopping_min_delta: Minimum improvement that resets the patience counter.
        restore_best_weights: Whether to restore the best validation state after early stopping."""
    exog_order: int = 0
    include_current_exog: bool = True
    lambda_l0_exog: float | None = None
    lambda_smooth_exog: float | None = None
    lambda_jacobian_exog: float | None = None
    exogenous_gate_probability_init: float | None = None
    early_stopping: bool = False
    early_stopping_patience: int = 100
    early_stopping_min_delta: float = 0.0
    restore_best_weights: bool = True


@dataclass
class GSEVARXFitResult:
    """Store the fitted GSE-VARX model and its training results.

    Attributes:
        model: Model instance. When optional, a new model is constructed if omitted.
        history: Training metrics recorded by epoch.
        endogenous_coeffs: Endogenous coefficient values.
        exogenous_coeffs: External coefficient values.
        endogenous_strength: Endogenous coefficient strengths.
        exogenous_strength: External coefficient strengths.
        endogenous_graph: Selected endogenous relationships.
        exogenous_graph: Selected external relationships.
        exogenous_lags: Physical lags represented by the external predictors.
        exogenous_layout: External source and lag identities, when provided.
        endogenous_names: Names of the endogenous variables, when supplied.
        exogenous_term_graph: Selected external source-lag relationships.
        best_epoch: Epoch with the lowest validation loss.
        best_validation_mse: Lowest validation mean squared error.
        epochs_trained: Number of completed training epochs.
        early_stopped: Whether training stopped early.
        stopped_epoch: Final epoch when early stopping occurred."""
    model: GSEVARX
    history: dict[str, list[float]] = field(default_factory=dict)
    endogenous_coeffs: np.ndarray | None = None
    exogenous_coeffs: np.ndarray | None = None
    endogenous_strength: np.ndarray | None = None
    exogenous_strength: np.ndarray | None = None
    endogenous_graph: np.ndarray | None = None
    exogenous_graph: np.ndarray | None = None
    exogenous_lags: np.ndarray | None = None
    exogenous_layout: ExogenousLayout | None = None
    endogenous_names: tuple[str, ...] | None = None
    exogenous_term_graph: np.ndarray | None = None
    best_epoch: int | None = None
    best_validation_mse: float | None = None
    epochs_trained: int = 0
    early_stopped: bool = False
    stopped_epoch: int | None = None

    @property
    def intercept(self) -> np.ndarray:
        """Return the fitted model intercept."""
        return self.model.intercept.detach().cpu().numpy().copy()

    @property
    def exogenous_source_names(self):
        """Return the names of the external sources."""
        return None if self.exogenous_layout is None else self.exogenous_layout.sources

    @property
    def exogenous_gate_by_lag(self):
        """Return external gates organized by physical lag and source."""
        gate = self.model.exogenous_gate.detach().cpu().numpy()
        return gate if self.exogenous_layout is None else self.exogenous_layout.gate_by_lag(gate)

    @property
    def exogenous_graph_by_lag(self):
        """Return the external graph organized by physical lag and source."""
        gate = self.exogenous_gate_by_lag
        return np.where(np.isfinite(gate), (gate != 0).astype(float), np.nan)

    @property
    def exogenous_coeffs_by_lag(self):
        """Return external coefficients organized by physical lag and source."""
        if self.exogenous_coeffs is None:
            return None
        return (self.exogenous_coeffs if self.exogenous_layout is None else
                self.exogenous_layout.coefficients_by_lag(self.exogenous_coeffs))


@dataclass(frozen=True)
class _TorchVARXLaggedDataset:
    endogenous_predictors: torch.Tensor
    exogenous_predictors: torch.Tensor
    responses: torch.Tensor
    time_index: torch.Tensor
    series_index: torch.Tensor


def _resolved(value: float | None, fallback: float) -> float:
    return fallback if value is None else value


def _validate_optional_nonnegative(
    name: str,
    value: float | None,
) -> None:
    if value is not None and (not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be non-negative")


def _validate_varx_config(config: GSEVARXTrainingConfig) -> None:
    _validate_config(config)
    if not isinstance(config.early_stopping, bool):
        raise ValueError("early_stopping must be a bool")
    if not isinstance(config.restore_best_weights, bool):
        raise ValueError("restore_best_weights must be a bool")
    if (isinstance(config.early_stopping_patience, bool)
            or not isinstance(config.early_stopping_patience, Integral)
            or config.early_stopping_patience <= 0):
        raise ValueError("early_stopping_patience must be a positive integer")
    if (not math.isfinite(config.early_stopping_min_delta)
            or config.early_stopping_min_delta < 0):
        raise ValueError("early_stopping_min_delta must be finite and non-negative")
    if config.early_stopping and config.max_epochs < 1:
        raise ValueError("early stopping requires max_epochs >= 1")
    if config.exog_order < 0:
        raise ValueError("exog_order must be non-negative")
    if config.exog_order == 0 and not config.include_current_exog:
        raise ValueError(
            "include_current_exog must be True when exog_order is zero"
        )
    for name in ("lambda_l0_exog", "lambda_smooth_exog", "lambda_jacobian_exog"):
        _validate_optional_nonnegative(name, getattr(config, name))
    probability = config.exogenous_gate_probability_init
    if probability is not None and (not math.isfinite(probability) or not 0 < probability < 1):
        raise ValueError("exogenous_gate_probability_init must be strictly between 0 and 1")


def _to_torch_varx_dataset(
    dataset: VARXLaggedDataset,
    device: torch.device,
) -> _TorchVARXLaggedDataset:
    return _TorchVARXLaggedDataset(
        endogenous_predictors=torch.as_tensor(
            dataset.endogenous_predictors,
            dtype=torch.float32,
            device=device,
        ),
        exogenous_predictors=torch.as_tensor(
            dataset.exogenous_predictors,
            dtype=torch.float32,
            device=device,
        ),
        responses=torch.as_tensor(
            dataset.responses,
            dtype=torch.float32,
            device=device,
        ),
        time_index=torch.as_tensor(
            dataset.time_index,
            dtype=torch.long,
            device=device,
        ),
        series_index=torch.as_tensor(
            dataset.series_index,
            dtype=torch.long,
            device=device,
        ),
    )


def _prepare_validation_dataset(
    validation_data,
    training: VARXLaggedDataset,
    lag_kwargs: dict,
) -> VARXLaggedDataset | None:
    """Reuse explicit validation inputs, without splitting or fitting scales."""
    if validation_data is None:
        return None
    if isinstance(validation_data, VARXLaggedDataset):
        dataset = validation_data
    elif isinstance(validation_data, tuple) and len(validation_data) == 2:
        dataset = construct_varx_lagged_dataset(*validation_data, **lag_kwargs)
    else:
        raise ValueError("validation_data must be a VARXLaggedDataset or an (endog, exog) tuple")

    y = np.asarray(dataset.endogenous_predictors, dtype=np.float32)
    x = np.asarray(dataset.exogenous_predictors, dtype=np.float32)
    responses = np.asarray(dataset.responses, dtype=np.float32)
    if responses.ndim != 2 or not len(responses):
        raise ValueError("validation responses must be nonempty [sample, target]")
    n = len(responses)
    if y.shape != (n,) + training.endogenous_predictors.shape[1:]:
        raise ValueError("validation endogenous predictor shape does not match training")
    if x.shape != (n,) + training.exogenous_predictors.shape[1:]:
        raise ValueError("validation exogenous predictor shape does not match training")
    if responses.shape[1:] != training.responses.shape[1:]:
        raise ValueError("validation response shape does not match training")
    if dataset.exogenous_layout != training.exogenous_layout:
        raise ValueError("validation exogenous identities do not match training")
    if not np.array_equal(dataset.exogenous_lags, training.exogenous_lags):
        raise ValueError("validation exogenous lags do not match training")
    if not all(np.isfinite(values).all() for values in (y, x, responses)):
        raise ValueError("validation predictors and responses must be finite")
    times, series = np.asarray(dataset.time_index), np.asarray(dataset.series_index)
    if times.shape != (n,) or series.shape != (n,):
        raise ValueError("validation sample indices do not match response count")
    return VARXLaggedDataset(
        endogenous_predictors=y, exogenous_predictors=x, responses=responses,
        time_index=times, series_index=series,
        exogenous_lags=dataset.exogenous_lags, exogenous_layout=dataset.exogenous_layout,
    )


@torch.no_grad()
def _validation_mse(
    model: GSEVARX,
    dataset: _TorchVARXLaggedDataset,
    batch_size: int,
) -> float:
    """Pure prediction MSE, weighted by all response elements, not batches."""
    if batch_size <= 0:
        raise ValueError("validation requires a positive batch_size")
    was_training = model.training
    model.eval()
    try:
        total = torch.zeros((), dtype=torch.float64, device=dataset.responses.device)
        for start in range(0, len(dataset.responses), batch_size):
            stop = start + batch_size
            predictions, _, _ = model(
                dataset.endogenous_predictors[start:stop],
                dataset.exogenous_predictors[start:stop],
            )
            total += nn.functional.mse_loss(
                predictions, dataset.responses[start:stop], reduction="sum",
            ).double()
        value = float((total / dataset.responses.numel()).cpu())
    finally:
        model.train(was_training)
    if not math.isfinite(value):
        raise ValueError("validation MSE must be finite; check training stability")
    return value


def _masked_losses(model, y, x, targets, times, masks, config, pairs=None):
    smooth_weights = (config.lambda_smooth, _resolved(config.lambda_smooth_exog, config.lambda_smooth))
    jacobian_weights = (config.lambda_jacobian, _resolved(config.lambda_jacobian_exog, config.lambda_jacobian))
    prediction, coefficients, mismatches = model.forward_with_masks(
        y, x, masks["endogenous"], masks["exogenous"],
        need_mismatch=any(jacobian_weights))
    error = (prediction[:len(targets)] - targets).square()
    mse = error.mean()
    scores = error.detach().mean(dim=0) / model.num_endogenous
    smooth, jacobian = mse.new_zeros(()), mse.new_zeros(())
    for c, mismatch, sw, jw in zip(coefficients, mismatches, smooth_weights, jacobian_weights):
        if sw:
            scalar, target_scores = _smoothness_losses(
                c, times, config.smoothness_mode, config.smoothness_eps, pairs)
            smooth = smooth + sw * scalar
            scores = scores + sw * target_scores
        if jw:
            squared = mismatch[:len(targets)].square()
            jacobian = jacobian + jw * squared.mean()
            scores = scores + jw * squared.detach().mean(dim=(0, 1, 3)) / model.num_endogenous
    return dict(mse=mse, smooth=smooth, jacobian=jacobian), scores


def _epoch(model, dataset, config, optimizer, rng, generator):
    model.train()
    totals = {}
    samples = 0
    use_smoothness = config.lambda_smooth or config.lambda_smooth_exog
    for indices, forward_indices, pairs in _training_batches(dataset, config, rng, use_smoothness):
        y = dataset.endogenous_predictors[forward_indices]
        x = dataset.exogenous_predictors[forward_indices]
        targets, times = dataset.responses[indices], dataset.time_index[indices]
        evaluate = lambda masks: _masked_losses(model, y, x, targets, times, masks, config, pairs)
        metrics = _adam_disarm_step(model, evaluate,
            {"endogenous": config.lambda_l0,
             "exogenous": _resolved(config.lambda_l0_exog, config.lambda_l0)},
            config, optimizer, generator)
        model.update_causal_gates_()
        for name, value in metrics.items():
            totals[name] = totals.get(name, value.new_zeros(())) + value.detach() * len(targets)
        samples += len(targets)
    return {name: float((value / samples).cpu()) for name, value in totals.items()}


@torch.no_grad()
def _gate_usage(
    model: GSEVARX,
) -> tuple[int, int, int, int]:
    endogenous_graph = model.endogenous_graph_from_gate()
    exogenous_graph = model.exogenous_graph_from_gate()
    return (
        int(endogenous_graph.sum().cpu()),
        endogenous_graph.numel(),
        int(exogenous_graph.sum().cpu()),
        exogenous_graph.numel(),
    )


def _log_epoch(
    epoch: int,
    config: GSEVARXTrainingConfig,
    metrics: dict[str, float],
    model: GSEVARX,
    log_fn: Callable[[str], None] = print,
) -> None:
    if config.verbose <= 0:
        return
    log_every = max(config.log_every, 1)
    if epoch != 1 and epoch != config.max_epochs and epoch % log_every != 0:
        return

    endogenous_active, endogenous_total, exogenous_active, exogenous_total = (
        _gate_usage(model)
    )
    validation_log = f"val_mse={metrics['val_mse']:.6g} | " if "val_mse" in metrics else ""
    log_fn(
        f"Epoch {epoch:>4}/{config.max_epochs:<4} | "
        f"loss={metrics['loss']:.6g} | "
        f"mse={metrics['mse']:.6g} | "
        f"l0={metrics['l0']:.6g} | "
        f"smooth={metrics['smooth']:.6g} | "
        f"jacobian={metrics['jacobian']:.6g} | "
        f"l2={metrics['weight_decay']:.6g} | "
        f"{validation_log}"
        f"endog_edges={endogenous_active}/{endogenous_total} | "
        f"exog_edges={exogenous_active}/{exogenous_total}"
    )


@torch.no_grad()
def _infer(
    model: GSEVARX,
    dataset: _TorchVARXLaggedDataset,
    config: GSEVARXTrainingConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    model.eval()
    endogenous_coefficients = []
    exogenous_coefficients = []
    for start in range(
        0,
        dataset.endogenous_predictors.shape[0],
        config.batch_size,
    ):
        stop = start + config.batch_size
        _, endogenous_batch, exogenous_batch = model(
            dataset.endogenous_predictors[start:stop],
            dataset.exogenous_predictors[start:stop],
        )
        endogenous_coefficients.append(endogenous_batch.cpu())
        exogenous_coefficients.append(exogenous_batch.cpu())

    endogenous_t = torch.cat(endogenous_coefficients)
    exogenous_t = torch.cat(exogenous_coefficients)
    endogenous_strength = model.coefficient_strength(
        endogenous_t,
        aggregation=config.strength_aggregation,
    )
    if model.exogenous_layout is None:
        exogenous_strength = model.coefficient_strength(exogenous_t, aggregation=config.strength_aggregation)
    else:
        exogenous_strength = torch.stack([
            model.coefficient_strength(
                exogenous_t[:, 0].index_select(-1, torch.tensor(group)).permute(0, 2, 1).unsqueeze(-1),
                aggregation=config.strength_aggregation).squeeze(-1)
            for group in model.exogenous_layout.groups
        ], dim=-1)
    endogenous_graph = model.endogenous_graph_from_gate()
    exogenous_graph = model.exogenous_graph_from_gate()
    return (
        endogenous_t.numpy(),
        exogenous_t.numpy(),
        endogenous_strength.numpy(),
        exogenous_strength.numpy(),
        endogenous_graph.cpu().numpy(),
        exogenous_graph.cpu().numpy(),
    )


def fit_gse_varx(
    endog: np.ndarray | list[np.ndarray],
    exog: np.ndarray | list[np.ndarray],
    config: GSEVARXTrainingConfig,
    model: GSEVARX | None = None,
    *,
    exog_features=None,
    exog_names=None,
    exog_lags=None,
    known_future_exog=(),
    endog_names=None,
    validation_data: VARXLaggedDataset | tuple | None = None,
    epoch_callback: Callable | None = None,
) -> GSEVARXFitResult:
    """Fit GSEVARX without assuming application-specific variable names.

    Optional exog_features identifies already-expanded columns. Alternatively,
    exog_names/exog_lags describe raw variables and allowed physical lags;
    negative lags require known_future_exog. Layout-aware mode uses independent
    coefficient generators per physical lag and target, selects each packed
    source/lag route independently, and returns source-level graphs/strengths
    while keeping the coefficient tensor packed. Uniform-lag mode is unchanged.

    Optional validation_data is a preconstructed VARXLaggedDataset or a tuple
    of raw/already-expanded (endog, exog) blocks using the same lag metadata.
    With early_stopping=True it is required. Monitor pure validation MSE once
    per epoch, stopping after patience consecutive epochs without an improvement
    exceeding min_delta. By default restore the lowest-MSE epoch's full state,
    including gates, before inferring coefficients/graphs on training inputs.
    min_delta controls patience resets, not which minimum-MSE state is saved.
    No automatic split, standardization, or validation-to-training concatenation
    is performed; chronological splits and observed context are caller-owned.

    Args:
        endog: Endogenous observations or a list of independent series.
        exog: External observations aligned with the endogenous series.
        config: Training settings.
        model: Model instance. When optional, a new model is constructed if omitted.
        exog_features: Identities of already expanded external source-lag columns.
        exog_names: Names of the raw external variables.
        exog_lags: Physical lags requested for each external variable.
        known_future_exog: External variables known ahead and allowed to use negative lags.
        endog_names: Names of the endogenous variables.
        validation_data: Validation dataset or aligned endogenous and external observations.
        epoch_callback: Optional callback invoked after each training epoch.

    Returns:
        GSEVARXFitResult: Fitted model, training history, coefficients, and graphs."""
    _validate_varx_config(config)
    if config.early_stopping and validation_data is None:
        raise ValueError("early_stopping=True requires explicit validation_data")
    if validation_data is not None and (config.max_epochs < 1 or config.batch_size < 1):
        raise ValueError("validation requires positive max_epochs and batch_size")
    if config.seed is not None:
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    lag_kwargs = dict(
        order=config.order,
        exog_order=config.exog_order,
        include_current_exog=config.include_current_exog,
        exog_features=exog_features, exog_names=exog_names,
        exog_lags=exog_lags, known_future_exog=known_future_exog,
    )
    dataset_np = construct_varx_lagged_dataset(endog, exog, **lag_kwargs)
    validation_np = _prepare_validation_dataset(validation_data, dataset_np, lag_kwargs)
    device = _resolve_device(config.device)
    dataset = _to_torch_varx_dataset(dataset_np, device)
    validation = None if validation_np is None else _to_torch_varx_dataset(validation_np, device)
    num_endogenous = dataset.endogenous_predictors.shape[-1]
    num_exogenous = dataset.exogenous_predictors.shape[-1]

    if model is None:
        model = GSEVARX(
            num_endogenous=num_endogenous,
            num_exogenous=num_exogenous,
            order=config.order,
            exog_order=config.exog_order,
            include_current_exog=config.include_current_exog,
            hidden_layer_size=config.hidden_layer_size,
            num_hidden_layers=config.num_hidden_layers,
            gate_probability_init=config.gate_probability_init,
            exogenous_gate_probability_init=config.exogenous_gate_probability_init,
            exogenous_layout=dataset_np.exogenous_layout,
        )
    if model.num_endogenous != num_endogenous:
        raise ValueError(
            "model num_endogenous does not match endog variable count"
        )
    if model.num_exogenous != num_exogenous:
        raise ValueError(
            "model num_exogenous does not match exog variable count"
        )
    if model.order != config.order:
        raise ValueError("model order does not match config order")
    if model.intercept is None:
        raise ValueError("GSE-VARX requires an intercept")
    if model.exogenous_layout != dataset_np.exogenous_layout:
        raise ValueError("model exogenous identities do not match the dataset layout")
    if endog_names is not None and len(endog_names) != num_endogenous:
        raise ValueError("endog_names must match the endogenous variable count")
    if (
        model.exog_order != config.exog_order
        or model.include_current_exog != config.include_current_exog
    ):
        raise ValueError(
            "model exogenous lag configuration does not match config"
        )

    model.to(device)
    model.update_causal_gates_()
    optimizer = _make_optimizer(config, model)
    generator = torch.Generator(device=device)
    generator.seed() if config.seed is None else generator.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    metric_names = ("loss", "mse", "smooth", "jacobian", "weight_decay", "l0",
                    "l0_endogenous", "l0_exogenous", "expected_lag_edges", "gate_gradient_norm")
    history = {name: [] for name in metric_names}
    if validation is not None:
        history["val_mse"] = []
    best_epoch, best_state = None, None
    best_validation_mse = math.inf
    patience_reference = math.inf
    bad_epochs = 0
    stopped_epoch = None

    for epoch in range(1, config.max_epochs + 1):
        metrics = _epoch(model, dataset, config, optimizer, rng, generator)
        for name, value in metrics.items():
            history[name].append(value)
        if validation is not None:
            val_mse = _validation_mse(model, validation, config.batch_size)
            metrics["val_mse"] = val_mse
            history["val_mse"].append(val_mse)
            if val_mse < best_validation_mse:
                best_validation_mse, best_epoch = val_mse, epoch
                if config.early_stopping and config.restore_best_weights:
                    best_state = {name: value.detach().cpu().clone()
                                  for name, value in model.state_dict().items()}
            if val_mse < patience_reference - config.early_stopping_min_delta:
                patience_reference, bad_epochs = val_mse, 0
            else:
                bad_epochs += 1
        _log_epoch(epoch, config, metrics, model)
        if epoch_callback is not None:
            epoch_callback(epoch, model, metrics)
        if config.early_stopping and bad_epochs >= config.early_stopping_patience:
            stopped_epoch = epoch
            if config.verbose > 0:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}, "
                      f"best val_mse={best_validation_mse:.6g}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if config.verbose > 0:
            print(f"Restored best weights from epoch {best_epoch}")

    (
        endogenous_coeffs,
        exogenous_coeffs,
        endogenous_strength,
        exogenous_strength,
        endogenous_graph,
        exogenous_graph,
    ) = _infer(model, dataset, config)
    return GSEVARXFitResult(
        model=model,
        history=history,
        endogenous_coeffs=endogenous_coeffs,
        exogenous_coeffs=exogenous_coeffs,
        endogenous_strength=endogenous_strength,
        exogenous_strength=exogenous_strength,
        endogenous_graph=endogenous_graph,
        exogenous_graph=exogenous_graph,
        exogenous_lags=dataset_np.exogenous_lags.copy(),
        exogenous_layout=dataset_np.exogenous_layout,
        endogenous_names=None if endog_names is None else tuple(endog_names),
        exogenous_term_graph=model.exogenous_gate.detach().cpu().numpy()[0].astype(bool).astype(int)
        if dataset_np.exogenous_layout is not None else None,
        best_epoch=best_epoch,
        best_validation_mse=None if best_epoch is None else best_validation_mse,
        epochs_trained=len(history["loss"]),
        early_stopped=stopped_epoch is not None,
        stopped_epoch=stopped_epoch,
    )
