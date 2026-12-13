from __future__ import annotations

import json
import math
import warnings
from typing import Literal

import torch
from torch import nn

from .exogenous import ExogenousLayout

AggregationName = Literal["max", "mean", "median"]

def _logit(probability: float) -> float:
    return math.log(probability) - math.log1p(-probability)


# GVARの実装に必要なモジュール
class LagwiseMLP(nn.Module):
    """Independent MLP per lag, evaluated as batched tensor operations.

    This class is retained for compatibility with the existing GVAR baseline.
    The gated GSE-VAR model uses :class:`TargetLagwiseMLP` instead.

    Args:
        num_lags: Number of lag-specific networks.
        input_dim: Number of input features per lag.
        hidden_dim: Number of units in each hidden layer.
        output_dim: Number of outputs per lag.
        num_hidden_layers: Number of hidden layers."""

    def __init__(
        self,
        num_lags: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int,
    ) -> None:
        super().__init__()
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")

        dims = [input_dim] + [hidden_dim] * num_hidden_layers + [output_dim]
        self.num_lags = num_lags
        self.weights = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty(num_lags, dims[layer_idx + 1], dims[layer_idx])
                )
                for layer_idx in range(len(dims) - 1)
            ]
        )
        self.biases = nn.ParameterList(
            [
                nn.Parameter(torch.empty(num_lags, dims[layer_idx + 1]))
                for layer_idx in range(len(dims) - 1)
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset the parameters to their initial values."""
        for weight, bias in zip(self.weights, self.biases):
            for lag_idx in range(self.num_lags):
                nn.init.xavier_normal_(weight[lag_idx])
            nn.init.constant_(bias, 0.1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the model on the supplied input tensors."""
        activations = inputs
        final_layer = len(self.weights) - 1
        for layer_idx, (weight, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            activations = (
                torch.einsum("bki,koi->bko", activations, weight)
                + bias.unsqueeze(0)
            )
            if layer_idx != final_layer:
                activations = torch.relu(activations)
        return activations

# 提案手法の実装に必要なモジュール
class TargetLagwiseMLP(nn.Module):
    """Independent MLP for every ``(lag, target)`` pair.

    Inputs and outputs have shape ``[batch, lag, target, feature]``.  The
    target axis is never mixed, which is essential when every target uses a
    different structural input mask.

    Hidden layers use Xavier initialization; the output layer starts at zero.
    The owning model sets the most recent endogenous diagonal to one.

    Args:
        num_lags: Number of lag-specific networks.
        num_targets: Number of prediction targets.
        input_dim: Number of input features per lag.
        hidden_dim: Number of units in each hidden layer.
        output_dim: Number of outputs per lag.
        num_hidden_layers: Number of hidden layers."""

    def __init__(
        self,
        num_lags: int,
        num_targets: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int,
    ) -> None:
        super().__init__()
        if num_lags <= 0:
            raise ValueError("num_lags must be positive")
        if num_targets <= 0:
            raise ValueError("num_targets must be positive")
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")

        dims = [input_dim] + [hidden_dim] * num_hidden_layers + [output_dim]
        self.num_lags = num_lags
        self.num_targets = num_targets
        self.input_dim = input_dim

        self.weights = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty(
                        num_lags,
                        num_targets,
                        dims[layer_idx + 1],
                        dims[layer_idx],
                    )
                )
                for layer_idx in range(len(dims) - 1)
            ]
        )
        self.biases = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty(num_lags, num_targets, dims[layer_idx + 1])
                )
                for layer_idx in range(len(dims) - 1)
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset the parameters to their initial values."""
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            for lag_idx in range(self.num_lags):
                for target_idx in range(self.num_targets):
                    nn.init.xavier_normal_(weight[lag_idx, target_idx])
            nn.init.constant_(bias, 0.1)
        nn.init.zeros_(self.weights[-1])
        nn.init.zeros_(self.biases[-1])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the model on the supplied input tensors."""
        if inputs.ndim != 4:
            raise ValueError(
                "inputs must have shape [batch, lag, target, feature]"
            )
        expected = (self.num_lags, self.num_targets, self.input_dim)
        if inputs.shape[1:] != expected:
            raise ValueError(
                "expected inputs shape "
                f"[batch, {self.num_lags}, {self.num_targets}, "
                f"{self.input_dim}], got {tuple(inputs.shape)}"
            )

        activations = inputs
        final_layer = len(self.weights) - 1
        for layer_idx, (weight, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            activations = (
                torch.einsum("bkti,ktoi->bkto", activations, weight)
                + bias.unsqueeze(0)
            )
            if layer_idx != final_layer:
                activations = torch.relu(activations)
        return activations


class PackedLagwiseMLP(nn.Module):
    """Independent target-wise MLPs for each physical exogenous lag.

    Keep the public packed feature order while restricting each network to
    the features at its own lag, including current and known-ahead inputs.

    Args:
        layout: Ordered external feature identities and lags.
        num_targets: Number of prediction targets.
        hidden_dim: Number of units in each hidden layer.
        num_hidden_layers: Number of hidden layers."""

    def __init__(self, layout: ExogenousLayout, num_targets: int,
                 hidden_dim: int, num_hidden_layers: int) -> None:
        super().__init__()
        self.lags = tuple(int(lag) for lag in layout.lags)
        self.num_features = len(layout.features)
        self.num_targets = num_targets
        self.lag_networks = nn.ModuleList()
        feature_order = []
        for index, lag in enumerate(self.lags):
            group = [i for i, feature in enumerate(layout.features) if feature.lag == lag]
            self.register_buffer(f"feature_indices_{index}", torch.tensor(group, dtype=torch.long))
            feature_order.extend(group)
            self.lag_networks.append(TargetLagwiseMLP(
                num_lags=1, num_targets=num_targets, input_dim=len(group),
                hidden_dim=hidden_dim, output_dim=len(group),
                num_hidden_layers=num_hidden_layers,
            ))
        self.register_buffer("packed_order", torch.argsort(torch.tensor(feature_order)))

    def reset_parameters(self) -> None:
        """Reset the parameters to their initial values."""
        for network in self.lag_networks:
            network.reset_parameters()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the model on the supplied input tensors."""
        expected = (1, self.num_targets, self.num_features)
        if inputs.ndim != 4 or inputs.shape[1:] != expected:
            raise ValueError(
                f"expected packed inputs shape [batch, 1, {self.num_targets}, "
                f"{self.num_features}], got {tuple(inputs.shape)}"
            )
        coefficients = [
            network(inputs.index_select(-1, getattr(self, f"feature_indices_{index}")))
            for index, network in enumerate(self.lag_networks)
        ]
        return torch.cat(coefficients, dim=-1).index_select(-1, self.packed_order)


def _prediction_jacobian_components(
    raw_coefficients: torch.Tensor,
    coefficients: torch.Tensor,
    coefficient_inputs: torch.Tensor,
    gate: torch.Tensor,
    *,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract the target/lag-local coefficient derivative into ``J - C``.

    Callers construct the gated inputs and enable gradients. Keeping their
    graph construction separate preserves the VAR and VARX gate paths.
    """
    contracted_derivative = torch.autograd.grad(
        outputs=raw_coefficients,
        inputs=coefficient_inputs,
        grad_outputs=coefficient_inputs,
        create_graph=create_graph,
        retain_graph=create_graph,
    )[0]
    mismatch = contracted_derivative * gate.unsqueeze(0)
    jacobian = coefficients + mismatch
    return coefficients, jacobian, mismatch


class GSEVAR(nn.Module):
    """GSE-VAR: gated self-explaining vector autoregression.

    The model produces an effective generalized-coefficient tensor with shape
    ``[batch, lag, target, source]``.  For target ``i`` and lag ``k``, the
    coefficient generator receives only
    ``causal_gate[k, i, :] * inputs[:, k, :]``.  The same binary gate is
    then applied to the generated coefficients.

    Consequently, if ``causal_gate[k, i, j] == 0``, source ``j`` has neither a
    direct coefficient path nor an indirect coefficient-generation path to
    target ``i`` at lag ``k``.

    Gated models always have a separate, input-independent prediction intercept.
    It is not part of the coefficient tensor or the causal graph.
    With initially open gates, initial predictions copy the most recent
    observation: only that lag's coefficient diagonal starts at one.

    Args:
        num_vars: Number of endogenous variables.
        order: Number of endogenous lags.
        hidden_layer_size: Number of units in each hidden layer.
        num_hidden_layers: Number of hidden layers.
        gate_probability_init: Initial probability that a gate is open."""

    def __init__(
        self,
        num_vars: int,
        order: int,
        hidden_layer_size: int,
        num_hidden_layers: int = 1,
        gate_probability_init: float = 0.9,
    ) -> None:
        super().__init__()
        if num_vars <= 0:
            raise ValueError("num_vars must be positive")
        if order <= 0:
            raise ValueError("order must be positive")
        if hidden_layer_size <= 0:
            raise ValueError("hidden_layer_size must be positive")
        if not math.isfinite(gate_probability_init) or not 0 < gate_probability_init < 1:
            raise ValueError("gate_probability_init must be strictly between 0 and 1")
        self.num_vars = num_vars
        self.order = order
        self.gate_probability_init = gate_probability_init
        self.hidden_layer_size = hidden_layer_size
        self.num_hidden_layers = num_hidden_layers
        self.coeff_net = TargetLagwiseMLP(order, num_vars, num_vars, hidden_layer_size,
                                        num_vars, num_hidden_layers)
        nn.init.ones_(self.coeff_net.biases[-1][-1].diagonal())
        shape = (order, num_vars, num_vars)
        self.gate_logits = nn.Parameter(torch.full(shape, _logit(gate_probability_init)))
        self.register_buffer("causal_gate", torch.ones(shape))
        self.intercept = nn.Parameter(torch.zeros(num_vars))
        self.update_causal_gate_()

    @property
    def gate_probabilities(self):
        """Return the gate selection probabilities."""
        return self.gate_logits.sigmoid()

    @property
    def gate_logits_by_branch(self):
        """Return the gate logits indexed by model branch."""
        return {"endogenous": self.gate_logits}

    @torch.no_grad()
    def update_causal_gate_(self):
        """Update the deterministic binary gate from the logits."""
        self.causal_gate.copy_((self.gate_logits >= 0).to(self.causal_gate.dtype))
        return self.causal_gate

    def reset_parameters(self) -> None:
        """Reset the parameters to their initial values."""
        self.coeff_net.reset_parameters()
        nn.init.ones_(self.coeff_net.biases[-1][-1].diagonal())
        with torch.no_grad():
            self.intercept.zero_()
            self.gate_logits.fill_(_logit(self.gate_probability_init))
            self.update_causal_gate_()

    def _add_intercept(self, predictions: torch.Tensor) -> torch.Tensor:
        return predictions + self.intercept

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the model on the supplied input tensors."""
        _, coeffs, _, _ = self._coefficient_components(inputs)
        preds = torch.einsum("bkij,bkj->bi", coeffs, inputs)
        return self._add_intercept(preds), coeffs

    def _masked_forward(self, inputs, mask, *, need_mismatch=False):
        if inputs.ndim != 3 or inputs.shape[1:] != (self.order, self.num_vars):
            raise ValueError("inputs must have shape [batch, order, num_vars]")
        if mask.shape != self.causal_gate.shape:
            raise ValueError("mask must have shape [order, target, source]")
        gate = mask.detach().to(device=inputs.device, dtype=inputs.dtype)
        coefficient_inputs = inputs.unsqueeze(2) * gate.unsqueeze(0)
        if need_mismatch and not coefficient_inputs.requires_grad:
            coefficient_inputs.requires_grad_(True)
        raw = self.coeff_net(coefficient_inputs)
        coefficients = raw * gate.unsqueeze(0)
        mismatch = None
        if need_mismatch:
            _, _, mismatch = _prediction_jacobian_components(
                raw, coefficients, coefficient_inputs, gate, create_graph=True,
            )
        prediction = self._add_intercept(torch.einsum("bkij,bkj->bi", coefficients, inputs))
        return prediction, coefficients, mismatch

    def forward_with_mask(self, inputs: torch.Tensor, mask: torch.Tensor):
        """Evaluate one explicit binary mask without changing the inference mask."""
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("mask must contain only 0 and 1")
        prediction, coefficients, _ = self._masked_forward(inputs, mask)
        return prediction, coefficients

    def _coefficient_components(
        self,
        inputs: torch.Tensor,
        *,
        require_coefficient_input_grad: bool = False,
        detach_causal_gate: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape [batch, lag, variables]")
        if inputs.shape[1:] != (self.order, self.num_vars):
            raise ValueError(
                f"expected inputs shape [batch, {self.order}, "
                f"{self.num_vars}], got {tuple(inputs.shape)}"
            )

        causal_gate = self.causal_gate.detach() if detach_causal_gate else self.causal_gate
        coefficient_inputs = inputs.unsqueeze(2) * causal_gate.unsqueeze(0)
        if require_coefficient_input_grad and not coefficient_inputs.requires_grad:
            coefficient_inputs.requires_grad_(True)
        raw_coeffs = self.coeff_net(coefficient_inputs)
        coeffs = raw_coeffs * causal_gate.unsqueeze(0)
        return raw_coeffs, coeffs, coefficient_inputs, causal_gate

    def _jacobian_components(
        self,
        inputs: torch.Tensor,
        *,
        create_graph: bool,
        detach_causal_gate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            raw_coeffs, coeffs, coefficient_inputs, causal_gate = (
                self._coefficient_components(
                    inputs,
                    require_coefficient_input_grad=True,
                    detach_causal_gate=detach_causal_gate,
                )
            )
            if coefficient_inputs is None or causal_gate is None:
                raise RuntimeError(
                    "Jacobian shortcut requires gated coefficient inputs"
                )
            coeffs, jacobian, mismatch = _prediction_jacobian_components(
                raw_coeffs,
                coeffs,
                coefficient_inputs,
                causal_gate,
                create_graph=create_graph,
            )

        return coeffs, jacobian, mismatch

    def forward_with_jacobian(
        self,
        inputs: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return predictions, coefficients, their Jacobian, and mismatch.

        The coefficient tensor and prediction Jacobian both use the layout
        ``[batch, lag, target, source]``.  The Jacobian is
        ``d prediction[target] / d inputs[lag, source]`` and ``mismatch`` is
        ``jacobian - coefficients``.

        Target/lag independence in :class:`TargetLagwiseMLP` makes it possible
        to compute the mismatch with one vector-Jacobian product rather than
        one reverse pass per target.  ``create_graph=True`` retains the graph
        needed to optimize a penalty on this mismatch.
        """
        coeffs, jacobian, mismatch = self._jacobian_components(
            inputs,
            create_graph=create_graph,
            detach_causal_gate=False,
        )
        preds = torch.einsum("bkij,bkj->bi", coeffs, inputs)
        return self._add_intercept(preds), coeffs, jacobian, mismatch

    def coefficient_jacobian_mismatch_for_regularization(
        self,
        inputs: torch.Tensor,
        *,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Return ``J - C`` while treating the causal gate as fixed.

        Both uses of the gate -- the coefficient-network input mask and the
        output coefficient mask -- are detached.  The returned tensor keeps
        gradients for coefficient-network parameters but cannot directly
        shrink or remove causal gates.
        """
        _, _, mismatch = self._jacobian_components(
            inputs,
            create_graph=create_graph,
            detach_causal_gate=True,
        )
        return mismatch

    @torch.no_grad()
    def causal_graph_from_gate(self) -> torch.Tensor:
        """An edge is absent exactly when all its lag routes are zero."""
        return self.causal_gate.ne(0).any(dim=0).to(torch.int64)

    @staticmethod
    def coefficient_strength(
        coeffs: torch.Tensor,
        aggregation: AggregationName = "max",
    ) -> torch.Tensor:
        """Aggregate coefficients into a ``[target, source]`` strength map."""
        abs_coeffs = coeffs.abs()
        if aggregation == "max":
            return abs_coeffs.amax(dim=(0, 1))
        if aggregation == "mean":
            return abs_coeffs.mean(dim=(0, 1))
        if aggregation == "median":
            return abs_coeffs.median(dim=0).values.median(dim=0).values
        raise ValueError(f"unsupported aggregation: {aggregation}")


class GSEVARX(nn.Module):
    """Variable-agnostic GSE-VAR with separate exogenous inputs.

    Endogenous observations are predicted but exogenous observations are not.
    The two additive branches use separate coefficient generators and
    Bernoulli structural gates:

    ``prediction = intercept + endogenous_coefficients * endogenous_lags``
    ``           + exogenous_coefficients * exogenous_terms``.

    Coefficients and gates have layouts ``[batch, lag, target, source]`` and
    ``[lag, target, source]`` respectively. The target dimension is always the
    number of endogenous variables; source dimensions can differ by branch.
    Initial coefficients copy the most recent endogenous observation under
    unit gates, with zero exogenous coefficients and a zero intercept.
    Packed external features are grouped by physical lag internally, with
    independent coefficient generators for every lag and target.

    Args:
        num_endogenous: Number of endogenous variables.
        num_exogenous: Number of external variables or packed features.
        order: Number of endogenous lags.
        exog_order: Largest external lag in the uniform-lag representation.
        include_current_exog: Whether to include external values at the prediction time.
        hidden_layer_size: Number of units in each hidden layer.
        num_hidden_layers: Number of hidden layers.
        gate_probability_init: Initial probability that a gate is open.
        exogenous_gate_probability_init: Initial external gate probability.
        exogenous_layout: External source and lag identities, when provided."""

    def __init__(
        self,
        num_endogenous: int,
        num_exogenous: int,
        order: int,
        exog_order: int,
        include_current_exog: bool,
        hidden_layer_size: int,
        num_hidden_layers: int = 1,
        gate_probability_init: float = 0.9,
        exogenous_gate_probability_init: float | None = None,
        exogenous_layout: ExogenousLayout | None = None,
    ) -> None:
        super().__init__()
        if num_endogenous <= 0:
            raise ValueError("num_endogenous must be positive")
        if num_exogenous <= 0:
            raise ValueError("num_exogenous must be positive")
        if order <= 0:
            raise ValueError("order must be positive")
        if exog_order < 0:
            raise ValueError("exog_order must be non-negative")
        if exog_order == 0 and not include_current_exog:
            raise ValueError(
                "include_current_exog must be True when exog_order is zero"
            )
        if hidden_layer_size <= 0:
            raise ValueError("hidden_layer_size must be positive")
        if exogenous_gate_probability_init is None:
            exogenous_gate_probability_init = gate_probability_init
        for value in (gate_probability_init, exogenous_gate_probability_init):
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError("gate probabilities must be strictly between 0 and 1")

        self.num_endogenous = num_endogenous
        self.num_exogenous = num_exogenous
        self.gate_probability_init = gate_probability_init
        self.exogenous_gate_probability_init = exogenous_gate_probability_init
        self.order = order
        self.exog_order = exog_order
        self.include_current_exog = include_current_exog
        self.num_exogenous_terms = exog_order + int(include_current_exog)
        if exogenous_layout is not None and (
            self.num_exogenous_terms != 1 or num_exogenous != len(exogenous_layout.features)
        ):
            raise ValueError("exogenous_layout requires one packed term and matching feature count")
        self.exogenous_layout = exogenous_layout
        # Keep state_dict tensor-only for the NumPy checkpoint format.
        identity = (
            {"lags": self.exogenous_lags}
            if exogenous_layout is None else
            {"features": [(f.source, int(f.lag), f.known_ahead)
                          for f in exogenous_layout.features]}
        )
        encoded = json.dumps(identity, separators=(",", ":")).encode("utf-8")
        self.register_buffer("_exogenous_identity", torch.tensor(list(encoded), dtype=torch.uint8))
        self.hidden_layer_size = hidden_layer_size
        self.num_hidden_layers = num_hidden_layers

        self.endogenous_coeff_net = TargetLagwiseMLP(
            num_lags=order,
            num_targets=num_endogenous,
            input_dim=num_endogenous,
            hidden_dim=hidden_layer_size,
            output_dim=num_endogenous,
            num_hidden_layers=num_hidden_layers,
        )
        if exogenous_layout is None:
            self.exogenous_coeff_net = TargetLagwiseMLP(
                num_lags=self.num_exogenous_terms,
                num_targets=num_endogenous,
                input_dim=num_exogenous,
                hidden_dim=hidden_layer_size,
                output_dim=num_exogenous,
                num_hidden_layers=num_hidden_layers,
            )
        else:
            self.exogenous_coeff_net = PackedLagwiseMLP(
                exogenous_layout, num_endogenous, hidden_layer_size, num_hidden_layers,
            )
        nn.init.ones_(self.endogenous_coeff_net.biases[-1][-1].diagonal())
        y_shape = (order, num_endogenous, num_endogenous)
        x_shape = (self.num_exogenous_terms, num_endogenous, num_exogenous)
        self.endogenous_gate_logits = nn.Parameter(torch.full(y_shape, _logit(gate_probability_init)))
        self.exogenous_gate_logits = nn.Parameter(torch.full(x_shape, _logit(exogenous_gate_probability_init)))
        self.register_buffer("endogenous_gate", torch.ones(y_shape))
        self.register_buffer("exogenous_gate", torch.ones(x_shape))
        self.intercept = nn.Parameter(torch.zeros(num_endogenous))
        self.update_causal_gates_()

    @property
    def exogenous_lags(self) -> tuple[int, ...]:
        """Return the physical lags used by external inputs."""
        if self.exogenous_layout is not None:
            return tuple(int(lag) for lag in self.exogenous_layout.lags)
        return tuple(range(self.exog_order, -1 if self.include_current_exog else 0, -1))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        """Reject incompatible layouts before copying weights, even in a parent module."""
        key = prefix + "_exogenous_identity"
        identity = state_dict.get(key)
        if identity is not None and not torch.equal(identity.cpu(), self._exogenous_identity.cpu()):
            raise RuntimeError("Checkpoint exogenous features, order or lags differ from the model")
        # Old checkpoints stored the packing indices but no feature identities.
        # An incompatible index would silently connect different physical lags.
        net_prefix = prefix + "exogenous_coeff_net."
        for name, expected in self.exogenous_coeff_net.named_buffers():
            incoming = state_dict.get(net_prefix + name)
            if incoming is not None and not torch.equal(incoming.cpu(), expected.cpu()):
                raise RuntimeError("Checkpoint exogenous lag grouping differs from the model")
        if identity is None:
            warnings.warn(
                "Legacy checkpoint lacks exogenous feature identities. Verify the original "
                "column order and physical lags before using these weights.",
                UserWarning, stacklevel=3,
            )
            state_dict[key] = self._exogenous_identity
        super()._load_from_state_dict(state_dict, prefix, *args)

    @property
    def endogenous_gate_probabilities(self):
        """Return endogenous gate selection probabilities."""
        return self.endogenous_gate_logits.sigmoid()

    @property
    def exogenous_gate_probabilities(self):
        """Return external gate selection probabilities."""
        return self.exogenous_gate_logits.sigmoid()

    @property
    def gate_logits_by_branch(self):
        """Return the gate logits indexed by model branch."""
        return {"endogenous": self.endogenous_gate_logits,
                "exogenous": self.exogenous_gate_logits}

    @torch.no_grad()
    def update_causal_gates_(self):
        """Update both deterministic binary gates from their logits."""
        self.endogenous_gate.copy_((self.endogenous_gate_logits >= 0).to(self.endogenous_gate.dtype))
        self.exogenous_gate.copy_((self.exogenous_gate_logits >= 0).to(self.exogenous_gate.dtype))

    def forward_with_masks(self, endogenous_inputs, exogenous_inputs, endogenous_mask,
                           exogenous_mask, *, need_mismatch=False):
        """Evaluate fixed binary masks; leave the inference buffers unchanged."""
        self._validate_inputs(endogenous_inputs, exogenous_inputs)
        coefficients, mismatches = [], []
        for inputs, net, mask, expected in (
            (endogenous_inputs, self.endogenous_coeff_net, endogenous_mask, self.endogenous_gate),
            (exogenous_inputs, self.exogenous_coeff_net, exogenous_mask, self.exogenous_gate),
        ):
            if mask.shape != expected.shape or not torch.all((mask == 0) | (mask == 1)):
                raise ValueError("masks must be binary and match the branch gate shape")
            mask = mask.detach().to(inputs)
            if need_mismatch:
                c, _, mismatch = self._branch_jacobian_components(
                    inputs, net, mask, create_graph=True, detach_gate=True)
            else:
                _, c, _, _ = self._branch_coefficients(
                    inputs, net, mask, require_input_grad=False, detach_gate=True)
                mismatch = None
            coefficients.append(c)
            mismatches.append(mismatch)
        prediction = self.intercept + sum(torch.einsum("bkij,bkj->bi", c, x)
                                         for c, x in zip(coefficients, (endogenous_inputs, exogenous_inputs)))
        return prediction, coefficients, mismatches

    def reset_parameters(self) -> None:
        """Reset the parameters to their initial values."""
        self.endogenous_coeff_net.reset_parameters()
        self.exogenous_coeff_net.reset_parameters()
        nn.init.ones_(self.endogenous_coeff_net.biases[-1][-1].diagonal())
        with torch.no_grad():
            self.intercept.zero_()
            self.endogenous_gate_logits.fill_(_logit(self.gate_probability_init))
            self.exogenous_gate_logits.fill_(_logit(self.exogenous_gate_probability_init))
            self.update_causal_gates_()

    def _add_intercept(self, predictions: torch.Tensor) -> torch.Tensor:
        return predictions + self.intercept

    def _validate_inputs(
        self,
        endogenous_inputs: torch.Tensor,
        exogenous_inputs: torch.Tensor,
    ) -> None:
        if endogenous_inputs.ndim != 3:
            raise ValueError(
                "endogenous_inputs must have shape [batch, lag, variables]"
            )
        if exogenous_inputs.ndim != 3:
            raise ValueError(
                "exogenous_inputs must have shape [batch, term, variables]"
            )
        if endogenous_inputs.shape != (
            endogenous_inputs.shape[0],
            self.order,
            self.num_endogenous,
        ):
            raise ValueError(
                "expected endogenous_inputs shape "
                f"[batch, {self.order}, {self.num_endogenous}], got "
                f"{tuple(endogenous_inputs.shape)}"
            )
        if exogenous_inputs.shape != (
            exogenous_inputs.shape[0],
            self.num_exogenous_terms,
            self.num_exogenous,
        ):
            raise ValueError(
                "expected exogenous_inputs shape "
                f"[batch, {self.num_exogenous_terms}, {self.num_exogenous}], "
                f"got {tuple(exogenous_inputs.shape)}"
            )
        if endogenous_inputs.shape[0] != exogenous_inputs.shape[0]:
            raise ValueError(
                "endogenous_inputs and exogenous_inputs batch sizes must match"
            )

    @staticmethod
    def _branch_coefficients(
        inputs: torch.Tensor,
        coefficient_network: nn.Module,
        gate_parameter: torch.Tensor,
        *,
        detach_gate: bool,
        require_input_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gate = gate_parameter.detach() if detach_gate else gate_parameter
        coefficient_inputs = inputs.unsqueeze(2) * gate.unsqueeze(0)
        if require_input_grad and not coefficient_inputs.requires_grad:
            coefficient_inputs.requires_grad_(True)
        raw_coefficients = coefficient_network(coefficient_inputs)
        coefficients = raw_coefficients * gate.unsqueeze(0)
        return raw_coefficients, coefficients, coefficient_inputs, gate

    @staticmethod
    def _branch_jacobian_components(
        inputs: torch.Tensor,
        coefficient_network: nn.Module,
        gate_parameter: torch.Tensor,
        *,
        create_graph: bool,
        detach_gate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            raw, coefficients, coefficient_inputs, gate = (
                GSEVARX._branch_coefficients(
                    inputs,
                    coefficient_network,
                    gate_parameter,
                    detach_gate=detach_gate,
                    require_input_grad=True,
                )
            )
            coefficients, jacobian, mismatch = _prediction_jacobian_components(
                raw,
                coefficients,
                coefficient_inputs,
                gate,
                create_graph=create_graph,
            )
        return coefficients, jacobian, mismatch

    def forward(
        self,
        endogenous_inputs: torch.Tensor,
        exogenous_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate the model on the supplied input tensors."""
        self._validate_inputs(endogenous_inputs, exogenous_inputs)
        _, endogenous_coefficients, _, _ = self._branch_coefficients(
            endogenous_inputs,
            self.endogenous_coeff_net,
            self.endogenous_gate,
            detach_gate=False,
            require_input_grad=False,
        )
        _, exogenous_coefficients, _, _ = self._branch_coefficients(
            exogenous_inputs,
            self.exogenous_coeff_net,
            self.exogenous_gate,
            detach_gate=False,
            require_input_grad=False,
        )
        predictions = torch.einsum(
            "bkij,bkj->bi",
            endogenous_coefficients,
            endogenous_inputs,
        ) + torch.einsum(
            "bkij,bkj->bi",
            exogenous_coefficients,
            exogenous_inputs,
        )
        return self._add_intercept(predictions), endogenous_coefficients, exogenous_coefficients

    def forward_with_jacobians(
        self,
        endogenous_inputs: torch.Tensor,
        exogenous_inputs: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return branch coefficients, local Jacobians, and mismatches."""
        self._validate_inputs(endogenous_inputs, exogenous_inputs)
        endogenous_coefficients, endogenous_jacobian, endogenous_mismatch = (
            self._branch_jacobian_components(
                endogenous_inputs,
                self.endogenous_coeff_net,
                self.endogenous_gate,
                create_graph=create_graph,
                detach_gate=False,
            )
        )
        exogenous_coefficients, exogenous_jacobian, exogenous_mismatch = (
            self._branch_jacobian_components(
                exogenous_inputs,
                self.exogenous_coeff_net,
                self.exogenous_gate,
                create_graph=create_graph,
                detach_gate=False,
            )
        )
        predictions = torch.einsum(
            "bkij,bkj->bi",
            endogenous_coefficients,
            endogenous_inputs,
        ) + torch.einsum(
            "bkij,bkj->bi",
            exogenous_coefficients,
            exogenous_inputs,
        )
        return (
            self._add_intercept(predictions),
            endogenous_coefficients,
            exogenous_coefficients,
            endogenous_jacobian,
            exogenous_jacobian,
            endogenous_mismatch,
            exogenous_mismatch,
        )

    def coefficient_jacobian_mismatches_for_regularization(
        self,
        endogenous_inputs: torch.Tensor,
        exogenous_inputs: torch.Tensor,
        *,
        create_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return branch ``J-C`` tensors with both gates held fixed."""
        self._validate_inputs(endogenous_inputs, exogenous_inputs)
        _, _, endogenous_mismatch = self._branch_jacobian_components(
            endogenous_inputs,
            self.endogenous_coeff_net,
            self.endogenous_gate,
            create_graph=create_graph,
            detach_gate=True,
        )
        _, _, exogenous_mismatch = self._branch_jacobian_components(
            exogenous_inputs,
            self.exogenous_coeff_net,
            self.exogenous_gate,
            create_graph=create_graph,
            detach_gate=True,
        )
        return endogenous_mismatch, exogenous_mismatch

    @torch.no_grad()
    def endogenous_graph_from_gate(
        self,
    ) -> torch.Tensor:
        """Return the endogenous graph selected by the gates."""
        return self.endogenous_gate.ne(0).any(dim=0).to(torch.int64)

    @torch.no_grad()
    def exogenous_graph_from_gate(
        self,
    ) -> torch.Tensor:
        """Return the external graph selected by the gates."""
        if self.exogenous_layout is None:
            selected = self.exogenous_gate.ne(0).any(dim=0)
        else:
            selected = torch.stack([
                self.exogenous_gate[0, :, group].ne(0).any(dim=-1)
                for group in self.exogenous_layout.groups
            ], dim=-1)
        return selected.to(torch.int64)

    @staticmethod
    def coefficient_strength(
        coefficients: torch.Tensor,
        aggregation: AggregationName = "max",
    ) -> torch.Tensor:
        """Aggregate coefficient magnitudes across observations and lags."""
        return GSEVAR.coefficient_strength(
            coefficients,
            aggregation=aggregation,
        )
