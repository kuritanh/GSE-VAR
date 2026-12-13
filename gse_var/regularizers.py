from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


RegularizerName = Literal[
    "none",
    "sparse_group_lasso",
    "group_lasso",
    "hierarchical_group_lasso",
]
ReductionName = Literal["sum", "mean"]


def _group_norms_by_pair(tensor: torch.Tensor, lag_dim: int) -> torch.Tensor:
    # Move the lag axis before reducing it and any batch axes together.
    tensor = tensor.movedim(lag_dim, 0)
    return torch.linalg.vector_norm(tensor, ord=2, dim=tuple(range(tensor.ndim - 2)))


def _reduce(values: torch.Tensor, reduction: ReductionName) -> torch.Tensor:
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError(f"unsupported reduction: {reduction}")


def group_lasso_penalty(
    tensor: torch.Tensor,
    *,
    lag_dim: int = 0,
    reduction: ReductionName = "sum",
) -> torch.Tensor:
    """Group lasso over lag blocks for every target-source pair.

    Supports gate tensors ``[lag, target, source]`` and coefficient tensors
    ``[batch, lag, target, source]``.

    Args:
        tensor: Tensor to which the penalty is applied.
        lag_dim: Index of the lag axis.
        reduction: Reduction applied to penalty terms, either sum or mean.

    Returns:
        torch.Tensor: Scalar penalty value."""
    norms = _group_norms_by_pair(tensor, lag_dim=lag_dim)
    return _reduce(norms, reduction)


def sparse_group_lasso_penalty(
    tensor: torch.Tensor,
    *,
    lag_dim: int = 0,
    reduction: ReductionName = "sum",
    l1_lambda: float = 0.0,
    group_lambda: float = 0.0,
) -> torch.Tensor:
    """Sparse group lasso over lag blocks for every target-source pair.

    Neural-GC's cMLP implements ``GSGL`` as lag-level shrinkage followed by
    source-level group shrinkage. For the gate tensor used here, each lag-level
    gate is a scalar, so the lag-level term becomes an L1 penalty while the
    edge-level term is the usual group lasso across lags.

    Args:
        tensor: Tensor to which the penalty is applied.
        lag_dim: Index of the lag axis.
        reduction: Reduction applied to penalty terms, either sum or mean.
        l1_lambda: Weight of the L1 penalty.
        group_lambda: Weight of the group penalty.

    Returns:
        torch.Tensor: Scalar penalty value."""
    penalty = tensor.new_zeros(())
    if group_lambda:
        penalty = penalty + group_lambda * group_lasso_penalty(
            tensor,
            lag_dim=lag_dim,
            reduction=reduction,
        )
    if l1_lambda:
        penalty = penalty + l1_lambda * _reduce(tensor.abs(), reduction)
    return penalty


def hierarchical_group_lasso_penalty(
    tensor: torch.Tensor,
    *,
    lag_dim: int = 0,
    reduction: ReductionName = "sum",
) -> torch.Tensor:
    """Nested lag-prefix group lasso.

    Lag index 0 is assumed to be the most distant lag, matching the GVAR data
    layout and the Neural-GC cMLP hierarchical penalty convention.

    Args:
        tensor: Tensor to which the penalty is applied.
        lag_dim: Index of the lag axis.
        reduction: Reduction applied to penalty terms, either sum or mean.

    Returns:
        torch.Tensor: Scalar penalty value."""
    tensor = tensor.movedim(lag_dim, 0)
    penalties = [
        group_lasso_penalty(
            tensor[: lag_idx + 1],
            lag_dim=0,
            reduction=reduction,
        )
        for lag_idx in range(tensor.shape[0])
    ]
    return torch.stack(penalties).sum()


@torch.no_grad()
def prox_lasso_(param: torch.Tensor, lam: float, step_size: float) -> torch.Tensor:
    """In-place elementwise soft-thresholding.

    Args:
        param: Parameter tensor to update in place.
        lam: Regularization weight.
        step_size: Step size used by the proximal update.

    Returns:
        torch.Tensor: The updated parameter tensor."""
    threshold = lam * step_size
    param.copy_(param.sign() * torch.clamp(param.abs() - threshold, min=0.0))
    return param


@torch.no_grad()
def prox_group_lasso_(
    param: torch.Tensor,
    lam: float,
    step_size: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """In-place proximal operator for group lasso on ``[lag, target, source]``.

    Args:
        param: Parameter tensor to update in place.
        lam: Regularization weight.
        step_size: Step size used by the proximal update.
        eps: Numerical stabilizer.

    Returns:
        torch.Tensor: The updated parameter tensor."""
    if param.ndim != 3:
        raise ValueError("prox_group_lasso_ expects [lag, target, source]")
    threshold = lam * step_size
    norms = torch.linalg.vector_norm(param, ord=2, dim=0, keepdim=True)
    scale = torch.clamp(
        1.0 - threshold / torch.clamp(norms, min=eps),
        min=0.0,
    )
    param.mul_(scale)
    param.masked_fill_(norms <= threshold, 0.0)
    return param


@torch.no_grad()
def prox_sparse_group_lasso_(
    param: torch.Tensor,
    step_size: float,
    *,
    l1_lambda: float = 0.0,
    group_lambda: float = 0.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """In-place proximal operator for sparse group lasso.

    The update mirrors Neural-GC's ``GSGL`` order: first apply within-group
    sparsity, then shrink each target-source lag vector as one group.

    Args:
        param: Parameter tensor to update in place.
        step_size: Step size used by the proximal update.
        l1_lambda: Weight of the L1 penalty.
        group_lambda: Weight of the group penalty.
        eps: Numerical stabilizer.

    Returns:
        torch.Tensor: The updated parameter tensor."""
    if param.ndim != 3:
        raise ValueError("prox_sparse_group_lasso_ expects [lag, target, source]")
    if l1_lambda:
        prox_lasso_(param, l1_lambda, step_size)
    if group_lambda:
        prox_group_lasso_(param, group_lambda, step_size, eps=eps)
    return param


@torch.no_grad()
def prox_hierarchical_group_lasso_(
    param: torch.Tensor,
    lam: float,
    step_size: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """In-place nested proximal update for hierarchical group lasso.

    This follows the iterative nested-group shrinkage used in Neural-GC: each
    prefix ``param[:lag_idx + 1]`` is shrunk as one group for every
    target-source pair.

    Args:
        param: Parameter tensor to update in place.
        lam: Regularization weight.
        step_size: Step size used by the proximal update.
        eps: Numerical stabilizer.

    Returns:
        torch.Tensor: The updated parameter tensor."""
    if param.ndim != 3:
        raise ValueError(
            "prox_hierarchical_group_lasso_ expects [lag, target, source]"
        )
    threshold = lam * step_size
    for lag_idx in range(param.shape[0]):
        block = param[: lag_idx + 1]
        norms = torch.linalg.vector_norm(block, ord=2, dim=0, keepdim=True)
        scale = torch.clamp(
            1.0 - threshold / torch.clamp(norms, min=eps),
            min=0.0,
        )
        block.mul_(scale)
        block.masked_fill_(norms <= threshold, 0.0)
    return param


@dataclass(frozen=True)
class NGCRegularizer:
    """Configure a group or hierarchical sparsity penalty and its proximal update.

    Attributes:
        name: Name of the regularizer.
        lam: Regularization weight.
        reduction: Reduction applied to penalty terms, either sum or mean.
        lag_dim: Index of the lag axis.
        sparse_l1_lambda: Weight of the within-group component of sparse group lasso.
        sparse_group_lambda: Weight of the group component of sparse group lasso."""
    name: RegularizerName = "sparse_group_lasso"
    lam: float = 0.0
    reduction: ReductionName = "sum"
    lag_dim: int = 0
    sparse_l1_lambda: float = 0.0
    sparse_group_lambda: float = 0.0

    def __post_init__(self) -> None:
        if self.reduction not in ("sum", "mean"):
            raise ValueError(f"unsupported reduction: {self.reduction}")
        if self.name == "sparse_group_lasso" and self.lam != 0:
            raise ValueError(
                "sparse_group_lasso does not use lam/lambda_ngc. "
                "Use sparse_group_lambda and sparse_l1_lambda instead."
            )
        if self.name not in ("none", "sparse_group_lasso") and (
            self.sparse_l1_lambda != 0 or self.sparse_group_lambda != 0
        ):
            raise ValueError(
                "sparse_l1_lambda and sparse_group_lambda are only used by "
                "sparse_group_lasso. Use lam/lambda_ngc for this regularizer."
            )

    def penalty(self, tensor: torch.Tensor) -> torch.Tensor:
        """Compute the configured sparsity penalty."""
        if self.name == "none":
            return tensor.new_zeros(())
        if self.name == "sparse_group_lasso":
            return sparse_group_lasso_penalty(
                tensor,
                lag_dim=self.lag_dim,
                reduction=self.reduction,
                l1_lambda=self.sparse_l1_lambda,
                group_lambda=self.sparse_group_lambda,
            )
        if self.lam == 0:
            return tensor.new_zeros(())
        if self.name == "group_lasso":
            return self.lam * group_lasso_penalty(
                tensor,
                lag_dim=self.lag_dim,
                reduction=self.reduction,
            )
        if self.name == "hierarchical_group_lasso":
            return self.lam * hierarchical_group_lasso_penalty(
                tensor,
                lag_dim=self.lag_dim,
                reduction=self.reduction,
            )
        raise ValueError(f"unsupported regularizer: {self.name}")

    @torch.no_grad()
    def prox_(self, param: torch.Tensor, step_size: float) -> torch.Tensor:
        """Apply a signed-weight proximal operator for baseline models."""
        if self.name == "none":
            return param
        if param.ndim != 3:
            raise ValueError("prox_ expects a three-dimensional parameter")
        weights = param.movedim(self.lag_dim, 0)
        # Group terms average over pairs; the L1 term averages over entries.
        pair_count = weights.shape[1] * weights.shape[2] if self.reduction == "mean" else 1
        entry_count = weights.numel() if self.reduction == "mean" else 1
        if self.name == "sparse_group_lasso":
            prox_sparse_group_lasso_(weights, step_size,
                l1_lambda=self.sparse_l1_lambda / entry_count,
                group_lambda=self.sparse_group_lambda / pair_count)
        elif self.name == "group_lasso":
            prox_group_lasso_(weights, self.lam / pair_count, step_size)
        elif self.name == "hierarchical_group_lasso":
            prox_hierarchical_group_lasso_(weights, self.lam / pair_count, step_size)
        else:
            raise ValueError(f"unsupported regularizer: {self.name}")
        return param
