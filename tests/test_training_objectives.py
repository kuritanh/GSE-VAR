"""Checks against explicit objectives with fixed model parameters."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gse_var import (
    GSEVAR, GSEVARTrainingConfig, GSEVARX, GSEVARXTrainingConfig,
    evaluate_coefficients, fit_gse_var, fit_gse_varx,
)
from gse_var.cmlp import CMLP, CMLPTrainingConfig, fit_cmlp
from gse_var.gvar import GVARBaselineTrainingConfig, GVARModel, fit_gvar
from gse_var.regularizers import NGCRegularizer, group_lasso_penalty
from gse_var.training import _smoothness_losses, _training_batches


@pytest.mark.parametrize("batch_size, shuffle", [(1, False), (3, True), (5, False), (7, True)])
@pytest.mark.parametrize("mode", ["absolute", "relative"])
def test_minibatch_smoothness_and_gradients_match_all_adjacent_pairs(batch_size, shuffle, mode):
    dataset = SimpleNamespace(
        time_index=torch.tensor([0, 1, 2, 3, 4, 8, 9]),
        series_index=torch.tensor([0, 0, 0, 1, 1, 1, 1]),
    )
    cfg = SimpleNamespace(batch_size=batch_size, shuffle=shuffle)
    values = torch.arange(1, 57, dtype=torch.float64).reshape(7, 2, 2, 2).requires_grad_()
    current = torch.tensor([1, 2, 4, 6])
    previous = values[current - 1]
    differences = (values[current] - previous).square()
    if mode == "relative":
        differences = differences / (previous.square().mean((1, 2, 3), keepdim=True) + 1e-8)
        expected_scores = differences.mean().expand(2)
    else:
        expected_scores = differences.mean((0, 1, 3)) / 2

    loss, scores = 0, 0
    for indices, rows, pairs in _training_batches(dataset, cfg, np.random.default_rng(3), True):
        assert rows.unique().numel() == len(rows)
        times = dataset.time_index[indices]
        penalty, per_target = _smoothness_losses(values[rows], times, mode, 1e-8, pairs)
        loss = loss + penalty * len(times) / len(values)
        scores = scores + per_target * len(times) / len(values)
    torch.testing.assert_close(loss, differences.mean())
    torch.testing.assert_close(scores, expected_scores)
    torch.testing.assert_close(
        torch.autograd.grad(loss, values)[0], torch.autograd.grad(differences.mean(), values)[0]
    )


@pytest.mark.parametrize("kind", ["var", "varx", "gvar"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_fixed_model_losses_match_full_batch(kind, batch_size, monkeypatch):
    # Isolate batching from the stochastic masks and parameter updates.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda self: None)
    monkeypatch.setattr("gse_var.training._antithetic_masks",
                        lambda logits, generator: (torch.ones_like(logits), torch.ones_like(logits)))
    y = [np.arange(10).reshape(5, 2) / 10, np.arange(8).reshape(4, 2) / 10]
    options = dict(order=1, hidden_layer_size=3, max_epochs=1, verbose=0, device="cpu")
    if kind == "var":
        fit, args, model = fit_gse_var, (y,), GSEVAR(2, 1, 3)
        cfg = GSEVARTrainingConfig(**options, lambda_smooth=.2, lambda_jacobian=.3)
    elif kind == "varx":
        fit, args, model = fit_gse_varx, (y, y), GSEVARX(2, 2, 1, 0, True, 3)
        cfg = GSEVARXTrainingConfig(**options, lambda_smooth_exog=.2, lambda_jacobian=.3)
    else:
        fit, args, model = fit_gvar, (y,), GVARModel(2, 1, 3)
        cfg = GVARBaselineTrainingConfig(**options, lambda_smooth=.2, lambda_coeff=.3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(.2)
    full = fit(*args, replace(cfg, shuffle=False), model=deepcopy(model)).history
    mini = fit(*args, replace(cfg, batch_size=batch_size), model=model).history
    assert full["smooth"][0] > 0
    for metric in ("loss", "mse", "smooth", "coeff" if kind == "gvar" else "jacobian"):
        assert mini[metric] == pytest.approx(full[metric], rel=2e-6)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("name", ["group_lasso", "sparse_group_lasso", "hierarchical_group_lasso"])
def test_prox_satisfies_first_order_condition_for_corresponding_penalty(name, reduction):
    options = (dict(sparse_l1_lambda=.3, sparse_group_lambda=.5)
               if name == "sparse_group_lasso" else dict(lam=.5))
    reg = NGCRegularizer(name=name, reduction=reduction, lag_dim=-1, **options)
    original = torch.arange(1, 13, dtype=torch.float64).reshape(2, 2, 3)
    weights = original.clone()
    assert reg.prox_(weights, step_size=.1) is weights
    assert torch.all(weights > 0)  # The penalty is differentiable at this solution.
    gradient, = torch.autograd.grad(reg.penalty(weights.requires_grad_()), weights)
    torch.testing.assert_close(weights + .1 * gradient, original)


def test_negative_lag_axis_preserves_target_source_groups():
    values = torch.arange(24, dtype=torch.float64).reshape(2, 3, 2, 2)
    expected = values.square().sum((0, 1)).sqrt().sum()
    torch.testing.assert_close(group_lasso_penalty(values, lag_dim=-3), expected)
    torch.testing.assert_close(group_lasso_penalty(values.movedim(1, -1), lag_dim=-1), expected)


def test_cmlp_uneven_batches_weight_each_observation_equally():
    y = np.array([[0.], [1.], [2.], [9.]])
    model = CMLP(1, 1, 2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    cfg = CMLPTrainingConfig(1, 2, max_epochs=1, batch_size=2, learning_rate=0.,
                             shuffle=False, device="cpu", verbose=0)
    result = fit_cmlp(y, cfg, model=model)
    assert result.history["mse"] == pytest.approx([np.mean(y[1:] ** 2)])


def test_ista_records_all_terms_before_the_update():
    y = np.zeros((5, 1))
    model = CMLP(1, 1, 2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.networks[0].first_weight.fill_(1.)
    cfg = CMLPTrainingConfig(1, 2, max_epochs=1, learning_rate=.2, optimizer="ista",
                             regularizer="group_lasso", lambda_ngc=.5, device="cpu", verbose=0)
    result = fit_cmlp(y, cfg, model=model)
    assert result.history["ngc"] == pytest.approx([.5 * np.sqrt(2)])
    assert result.history["loss"] == pytest.approx(result.history["ngc"])
    assert model.networks[0].first_weight.norm() < np.sqrt(2) - .05


@pytest.mark.parametrize("fit,config", [(fit_cmlp, CMLPTrainingConfig),
                                         (fit_gvar, GVARBaselineTrainingConfig)])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_baselines_reject_nonfinite_responses(fit, config, invalid):
    with pytest.raises(ValueError, match="finite"):
        fit(np.array([[0.], [1.], [invalid]]), config(1, 2, max_epochs=1, device="cpu"))


@pytest.mark.parametrize("variables,order", [(1, 2), (2, 1)])
def test_gvar_rejects_broadcastable_input_shape(variables, order):
    model = GVARModel(variables, order, 3)
    with pytest.raises(ValueError, match="dimensions"):
        fit_gvar(np.ones((6, 2)), GVARBaselineTrainingConfig(2, 3, device="cpu"), model)
    with pytest.raises(ValueError, match="shape"):
        model(torch.ones(3, 2, 2))


def test_coefficient_evaluation_rejects_two_row_cmlp_prediction():
    data = np.ones((2, 1, 2))
    with pytest.raises(TypeError, match="GSEVAR"):
        evaluate_coefficients(CMLP(2, 1, 2), data, batch_size=2)
    assert evaluate_coefficients(GVARModel(2, 1, 2), data).coeffs.shape == (2, 1, 2, 2)


@pytest.mark.parametrize("kind", ["var", "varx", "varx_inherit"])
def test_reset_restores_gate_logits_and_deterministic_masks(kind):
    if kind == "var":
        model = GSEVAR(2, 1, 3, gate_probability_init=.3)
        masks = [model.causal_gate]
    else:
        model = GSEVARX(2, 2, 1, 0, True, 3, gate_probability_init=.3,
                        exogenous_gate_probability_init=.8 if kind == "varx" else None)
        masks = [model.endogenous_gate, model.exogenous_gate]
    tensors = [*model.gate_logits_by_branch.values(), *masks]
    initial = [value.detach().clone() for value in tensors]
    with torch.no_grad():
        for value in tensors:
            value.fill_(4.)
    model.reset_parameters()
    for value, expected in zip(tensors, initial):
        torch.testing.assert_close(value, expected)
