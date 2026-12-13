from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Any, Literal
from dataclasses import dataclass

import numpy as np

from .prediction import evaluate_coefficients

GateSummaryName = Literal["norm", "max", "mean"]
BoxplotValueName = Literal["signed", "absolute"]


_PAPER_RC = {
    "axes.edgecolor": "#222222",
    "axes.labelcolor": "#222222",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "font.size": 10,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
}


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "gse_var visualization functions require matplotlib. "
            "Install it with `pip install matplotlib` or `pip install -e .[viz]`."
        ) from exc
    return plt


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _get_model(result_or_model: Any) -> Any:
    return getattr(result_or_model, "model", result_or_model)


def _get_gate(result_or_model: Any) -> np.ndarray:
    model = _get_model(result_or_model)
    gate = getattr(model, "causal_gate", None)
    if gate is None:
        raise ValueError("plot_causal_gate_by_lag requires an GSE-VAR model with causal_gate.")
    gate_np = _to_numpy(gate)
    if gate_np.ndim != 3:
        raise ValueError("causal_gate must have shape [lag, target, source].")
    if np.any(gate_np < 0):
        raise ValueError("causal_gate must be non-negative.")
    return gate_np


def _get_coeffs(result: Any) -> np.ndarray:
    coeffs = getattr(result, "coeffs", None)
    if coeffs is None:
        raise ValueError("plot_edge_lag_boxplots requires result.coeffs from fit_gse_var.")
    coeffs_np = _to_numpy(coeffs)
    if coeffs_np.ndim != 4:
        raise ValueError("result.coeffs must have shape [sample, lag, target, source].")
    return coeffs_np


def _resolve_variable_names(n_vars: int, variable_names: list[str] | tuple[str, ...] | None) -> list[str]:
    if variable_names is None:
        return [f"x{idx}" for idx in range(n_vars)]
    if len(variable_names) != n_vars:
        raise ValueError("variable_names length must match the number of variables.")
    return list(variable_names)


def _lag_titles(order: int) -> list[str]:
    return [f"lag {order - lag_idx}" for lag_idx in range(order)]


def _summary_gate(gate: np.ndarray, summary: GateSummaryName) -> np.ndarray:
    valid = np.isfinite(gate).any(axis=0)
    if summary == "norm":
        result = np.sqrt(np.nansum(gate ** 2, axis=0))
    elif summary == "max":
        result = np.max(np.where(np.isfinite(gate), gate, -np.inf), axis=0)
    elif summary == "mean":
        result = np.nansum(gate, axis=0) / np.maximum(np.isfinite(gate).sum(axis=0), 1)
    else:
        raise ValueError(f"unsupported gate summary: {summary}")
    return np.where(valid, result, np.nan)


def _heatmap_limits(mats: list[np.ndarray], percentile: float) -> tuple[float, float]:
    values = np.concatenate([np.ravel(mat[np.isfinite(mat)]) for mat in mats])
    if values.size == 0:
        return 0.0, 1.0
    percentile = float(np.clip(percentile, 0.0, 100.0))
    vmax = float(np.percentile(values, percentile))
    vmax = max(vmax, np.finfo(float).eps)
    return 0.0, vmax


def _auto_tick_label_step(n_names: int) -> int:
    return max(1, ceil(n_names / 12))


def _format_ticks(ax: Any, names: list[str], label_step: int, source_names=None) -> None:
    sources = names if source_names is None else source_names
    ax.set_xticks(np.arange(len(sources)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels([n if i % label_step == 0 else "" for i, n in enumerate(sources)],
                       rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels([n if i % label_step == 0 else "" for i, n in enumerate(names)])
    ax.set_xlabel("source")
    ax.set_ylabel("target")


def _annotate_heatmap(ax: Any, mat: np.ndarray, fmt: str) -> None:
    for row in range(mat.shape[0]):
        for col in range(mat.shape[1]):
            if not np.isfinite(mat[row, col]):
                continue
            ax.text(
                col,
                row,
                format(float(mat[row, col]), fmt),
                ha="center",
                va="center",
                fontsize=7,
                color="#111111",
            )


def _finish_figure(fig: Any, save_path: str | Path | None, dpi: int, show: bool) -> None:
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    if show:
        fig.canvas.draw_idle()


def plot_causal_gate_by_lag(
    result_or_model: Any,
    *,
    variable_names: list[str] | tuple[str, ...] | None = None,
    branch: str = "endogenous",
    target_names=None,
    source_names=None,
    binary: bool = False,
    include_summary: bool = True,
    summary: GateSummaryName = "norm",
    percentile: float = 99.0,
    cmap: str | None = None,
    annotate: bool | None = None,
    annotation_format: str = ".2g",
    title: str = "Lag-wise causal gate",
    figsize: tuple[float, float] | None = None,
    ncols: int | None = None,
    tick_label_step: int | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
    show: bool = True,
) -> tuple[Any, Any]:
    """Plot causal gates or binary edge matrices for GSE-VAR/GSE-VARX.

    VARX uses branch='endogenous'/'exogenous'. Layout-aware exogenous views
    retain actual lag/current/lead numbers, original sources, and NaN holes.
    binary=True selects exactly the nonzero lag routes and their union.

    Args:
        result_or_model: Fitted result object or model.
        variable_names: Optional variable labels.
        branch: Endogenous or external model branch to display.
        target_names: Optional target labels.
        source_names: Optional source labels.
        binary: Whether to display binary selected edges.
        include_summary: Whether to add an aggregated panel.
        summary: Aggregation used for the summary panel.
        percentile: Percentile used to set the heatmap color scale.
        cmap: Matplotlib colormap name.
        annotate: Whether to label cells with their values.
        annotation_format: Numeric format used for cell labels.
        title: Optional figure title.
        figsize: Optional figure size in inches.
        ncols: Number of subplot columns.
        tick_label_step: Spacing between displayed tick labels.
        save_path: Optional output path for the figure.
        dpi: Resolution for saving the figure.
        show: Whether to display the figure.

    Returns:
        tuple: Matplotlib figure and axes."""
    plt = _require_matplotlib()
    gate, lags, names, sources = _branch_gate(result_or_model, branch, variable_names,
                                            target_names, source_names)
    order, n_targets, n_sources = gate.shape
    if binary and include_summary and summary != "norm":
        raise ValueError("binary graph summaries use lag-direction L2 norms")
    mats = [_binary_gate(gate[k]) if binary else gate[k] for k in range(order)]
    titles = [_lag_title(lag) for lag in lags]
    if include_summary:
        mats.append(_binary_graph(gate) if binary else _summary_gate(gate, summary))
        titles.append("Aggregated graph" if binary else f"{summary} summary")

    vmin, vmax = _heatmap_limits(mats, percentile=percentile)
    if binary:
        vmin, vmax = 0.0, 1.0
    cmap = plt.get_cmap(cmap or "viridis").with_extremes(bad="#BDBDBD")

    n_panels = len(mats)
    if ncols is None:
        max_cols = 3 if n_targets >= 12 else 4
        ncols = min(max_cols, n_panels)
    nrows = ceil(n_panels / ncols)
    if figsize is None:
        figsize = (3.35 * ncols + 1.2, 3.25 * nrows + 0.8)
    if annotate is None:
        annotate = n_targets <= 6
    if tick_label_step is None:
        tick_label_step = _auto_tick_label_step(n_targets)
    tick_label_step = max(1, int(tick_label_step))

    with plt.rc_context(_PAPER_RC):
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        grid = fig.add_gridspec(
            nrows=nrows,
            ncols=ncols + 1,
            width_ratios=[1.0] * ncols + [0.055],
            wspace=0.08,
            hspace=0.18,
        )
        axes = np.empty((nrows, ncols), dtype=object)
        fig.suptitle(title, fontsize=14, fontweight="semibold")
        image = None

        for idx, (mat, panel_title) in enumerate(zip(mats, titles)):
            row, col = divmod(idx, ncols)
            ax = fig.add_subplot(grid[row, col])
            axes[row, col] = ax
            image = ax.imshow(
                mat,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_title(panel_title, fontsize=10, fontweight="semibold")
            _format_ticks(ax, names, label_step=tick_label_step, source_names=sources)
            ax.set_xticks(np.arange(-0.5, n_sources, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n_targets, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.8)
            ax.tick_params(which="minor", bottom=False, left=False)
            if annotate:
                _annotate_heatmap(ax, mat, annotation_format)

        for idx in range(n_panels, nrows * ncols):
            row, col = divmod(idx, ncols)
            ax = fig.add_subplot(grid[row, col])
            axes[row, col] = ax
            ax.axis("off")

        if image is not None:
            cax = fig.add_subplot(grid[:, -1])
            cbar = fig.colorbar(image, cax=cax)
            cbar.set_label("edge (0/1)" if binary else "gate", rotation=270, labelpad=14)
            if binary:
                cbar.set_ticks([0, 1])

        _finish_figure(fig, save_path, dpi=dpi, show=show)
        return fig, axes


def _binary_gate(gate):
    return np.where(np.isfinite(gate), (gate != 0).astype(float), np.nan)


def _binary_graph(gate):
    valid = np.isfinite(gate)
    selected = np.any(valid & (gate != 0), axis=0)
    return np.where(valid.any(axis=0), selected.astype(float), np.nan)


def _lag_title(lag):
    return f"lead {-lag}" if lag < 0 else ("current" if lag == 0 else f"lag {lag}")


def _branch_gate(result_or_model, branch, variable_names=None, target_names=None, source_names=None):
    if branch not in ("endogenous", "exogenous"):
        raise ValueError("branch must be 'endogenous' or 'exogenous'")
    model = _get_model(result_or_model)
    if hasattr(model, "endogenous_gate"):
        gate = _to_numpy(getattr(model, f"{branch}_gate"))
        if not np.isfinite(gate).all() or (gate < 0).any():
            raise ValueError("model gates must be finite and nonnegative")
        if branch == "exogenous" and model.exogenous_layout is not None:
            layout = model.exogenous_layout
            gate = layout.gate_by_lag(gate)
            lags, default_sources = layout.lags, layout.labels
        elif branch == "exogenous":
            lags = np.arange(model.exog_order, -1 if model.include_current_exog else 0, -1)
            default_sources = None
        else:
            lags, default_sources = np.arange(model.order, 0, -1), None
        default_targets = getattr(result_or_model, "endogenous_names", None)
    else:
        if branch == "exogenous":
            raise ValueError("exogenous plots require a GSE-VARX model")
        gate = _get_gate(result_or_model)
        if not np.isfinite(gate).all():
            raise ValueError("model gates must be finite")
        lags, default_sources, default_targets = np.arange(gate.shape[0], 0, -1), None, None
    if np.any(gate[np.isfinite(gate)] < 0) or np.isinf(gate).any():
        raise ValueError("gates must be finite and nonnegative at valid source/lag slots")
    targets = _resolve_variable_names(gate.shape[1], target_names if target_names is not None
                                      else variable_names if variable_names is not None else default_targets)
    sources = _resolve_variable_names(gate.shape[2], source_names if source_names is not None
                                      else variable_names if variable_names is not None
                                      else targets if branch == "endogenous" else default_sources)
    return gate, lags, targets, sources


def _branch_coeffs(result_or_model, branch, data=None, exog_inputs=None, batch_size=256):
    obj = (evaluate_coefficients(result_or_model, data, exog_inputs=exog_inputs, batch_size=batch_size)
           if data is not None else result_or_model)
    model = _get_model(obj)
    if hasattr(model, "endogenous_gate"):
        raw = getattr(obj, f"{branch}_coeffs", None)
        if raw is None:
            raise ValueError("provide data to evaluate coefficients for this branch")
        coefficients = _to_numpy(raw)
        if branch == "exogenous" and model.exogenous_layout is not None:
            coefficients = model.exogenous_layout.coefficients_by_lag(coefficients)
    else:
        coefficients = _get_coeffs(obj)
    if coefficients.ndim != 4 or coefficients.shape[0] == 0:
        raise ValueError("coefficients must be nonempty [sample, lag, target, source]")
    return coefficients


@dataclass(frozen=True)
class CausalGateMatrices:
    """Store lag-specific and aggregated gate matrices.

    Attributes:
        lags: Physical lags represented by the matrices.
        by_lag: Gate matrices indexed by lag.
        aggregated: Graph aggregated across the selected lags.
        target_names: Optional target labels.
        source_names: Optional source labels."""
    lags: np.ndarray
    by_lag: np.ndarray
    aggregated: np.ndarray
    target_names: tuple[str, ...]
    source_names: tuple[str, ...]


def causal_gate_matrices(result_or_model, *, branch="endogenous",
                         lag_scope="all", variable_names=None, target_names=None, source_names=None):
    """Nonzero lag routes and their binary union; NaN = unused.

    ``lag_scope='past'`` excludes current/lead inputs. An all-input exogenous
    graph is a predictive dependency graph, not a Granger significance test.

    Args:
        result_or_model: Fitted result object or model.
        branch: Endogenous or external model branch to display.
        lag_scope: Lags included in the graph.
        variable_names: Optional variable labels.
        target_names: Optional target labels.
        source_names: Optional source labels.

    Returns:
        CausalGateMatrices: Lag-specific and aggregated gate matrices."""
    gate, lags, targets, sources = _branch_gate(result_or_model, branch, variable_names,
                                              target_names, source_names)
    if lag_scope not in ("all", "past"):
        raise ValueError("lag_scope must be 'all' or 'past'")
    if lag_scope == "past":
        gate, lags = gate[lags > 0], lags[lags > 0]
    return CausalGateMatrices(lags=lags.copy(), by_lag=_binary_gate(gate),
                             aggregated=_binary_graph(gate),
                             target_names=tuple(targets), source_names=tuple(sources))


def plot_causal_graph_matrix(result_or_model, *, branch="endogenous",
                             lag_scope="all", variable_names=None, target_names=None,
                             source_names=None, title=None, figsize=None, annotate=None,
                             tick_label_step=1, cmap="viridis", save_path=None, dpi=300, show=True):
    """Plot the lag-aggregated binary graph separately from lag panels.

    Args:
        result_or_model: Fitted result object or model.
        branch: Endogenous or external model branch to display.
        lag_scope: Lags included in the graph.
        variable_names: Optional variable labels.
        target_names: Optional target labels.
        source_names: Optional source labels.
        title: Optional figure title.
        figsize: Optional figure size in inches.
        annotate: Whether to label cells with their values.
        tick_label_step: Spacing between displayed tick labels.
        cmap: Matplotlib colormap name.
        save_path: Optional output path for the figure.
        dpi: Resolution for saving the figure.
        show: Whether to display the figure.

    Returns:
        tuple: Matplotlib figure and axes."""
    plt = _require_matplotlib()
    matrices = causal_gate_matrices(result_or_model, branch=branch,
                                    lag_scope=lag_scope, variable_names=variable_names,
                                    target_names=target_names, source_names=source_names)
    mat = matrices.aggregated
    if figsize is None:
        figsize = (max(5, 0.25 * mat.shape[1] + 2), max(4, 0.23 * mat.shape[0] + 1))
    if annotate is None:
        annotate = max(mat.shape) <= 8
    color_map = plt.get_cmap(cmap).with_extremes(bad="#BDBDBD")
    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=color_map, interpolation="nearest", aspect="auto")
        _format_ticks(ax, list(matrices.target_names), max(1, int(tick_label_step)),
                      source_names=list(matrices.source_names))
        if annotate:
            _annotate_heatmap(ax, mat, ".0f")
        ax.set_title(title or ("Aggregated endogenous Granger structure" if branch == "endogenous"
                              else "Aggregated exogenous input dependencies"))
        fig.colorbar(im, ax=ax, ticks=[0, 1], label="edge (0/1)")
        _finish_figure(fig, save_path, dpi, show)
        return fig, ax


def plot_edge_lag_forest(result_or_model, data, *, branch="endogenous", exog_inputs=None,
                          edges=None, top_n=6, exclude_self=True, variable_names=None,
                          target_names=None, source_names=None, quantiles=(0.05, 0.95),
                          center="mean", dataset_label="Provided inputs", batch_size=256,
                          title=None, figsize=None, save_path=None, dpi=300, show=True):
    """Forest plot of effective coefficients evaluated on supplied inputs ONLY.

    Dots are period means/medians; bars are within-input empirical quantiles,
    NOT confidence intervals. No training coefficients, responses or bootstrap
    estimates are used. Every displayed row is a valid (target, source, lag).

    Args:
        result_or_model: Fitted result object or model.
        data: Input observations or a list of independent series.
        branch: Endogenous or external model branch to display.
        exog_inputs: External predictors corresponding to the supplied endogenous predictors.
        edges: Optional target-source index pairs to plot.
        top_n: Maximum number of edges selected automatically.
        exclude_self: Whether automatic edge selection excludes self-edges.
        variable_names: Optional variable labels.
        target_names: Optional target labels.
        source_names: Optional source labels.
        quantiles: Lower and upper quantiles for the displayed interval.
        center: Statistic used for the central coefficient estimate.
        dataset_label: Label describing the supplied predictors.
        batch_size: Number of samples per batch.
        title: Optional figure title.
        figsize: Optional figure size in inches.
        save_path: Optional output path for the figure.
        dpi: Resolution for saving the figure.
        show: Whether to display the figure.

    Returns:
        tuple: Matplotlib figure and axes."""
    if data is None:
        raise ValueError("forest plots require explicit input data")
    if center not in ("mean", "median"):
        raise ValueError("center must be 'mean' or 'median'")
    if len(quantiles) != 2 or not (0 <= quantiles[0] < quantiles[1] <= 1):
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
    coeffs = _branch_coeffs(result_or_model, branch, data, exog_inputs, batch_size)
    _, lags, targets, sources = _branch_gate(result_or_model, branch, variable_names,
                                            target_names, source_names)
    selected = _select_edges(None, coeffs, edges, top_n, exclude_self and branch == "endogenous")
    rows = []
    for target, source in selected:
        for k, lag in enumerate(lags):
            values = coeffs[:, k, target, source]
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            low, high = np.quantile(values, quantiles)
            point = np.mean(values) if center == "mean" else np.median(values)
            label = f"{_edge_label(target, source, targets, sources)} | {_lag_title(lag)}"
            rows.append((label, float(point), float(low), float(high)))
    if not rows:
        raise ValueError("no valid edge/lag rows selected")
    plt = _require_matplotlib()
    with plt.rc_context(_PAPER_RC):
        fig, ax = plt.subplots(figsize=figsize or (8, max(3, 0.3 * len(rows) + 1.5)),
                               constrained_layout=True)
        positions = np.arange(len(rows))
        ax.hlines(positions, [r[2] for r in rows], [r[3] for r in rows], color="#4C78A8", linewidth=1.5)
        ax.scatter([r[1] for r in rows], positions, color="#4C78A8", s=22, zorder=3)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.8)
        ax.set_yticks(positions, [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("effective coefficient (fitted input/output scales)")
        ax.set_title(title or f"{dataset_label}: {center} and {100 * quantiles[0]:g}–{100 * quantiles[1]:g}% "
                     f"within-input range (not CI), n={coeffs.shape[0]}")
        ax.spines[["top", "right"]].set_visible(False)
        _finish_figure(fig, save_path, dpi, show)
        return fig, ax


def _strength_from_result_or_coeffs(result: Any, coeffs: np.ndarray) -> np.ndarray:
    strength = getattr(result, "causal_strength", None)
    if strength is not None:
        strength_np = _to_numpy(strength)
        if strength_np.shape == coeffs.shape[2:]:
            return strength_np
    return np.nanquantile(np.abs(coeffs), 0.95, axis=(0, 1))


def _select_edges(
    result: Any,
    coeffs: np.ndarray,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None,
    top_n: int,
    exclude_self: bool,
) -> list[tuple[int, int]]:
    n_targets, n_sources = coeffs.shape[2:]
    if edges is not None:
        selected = [(int(target), int(source)) for target, source in edges]
        for target, source in selected:
            if not (0 <= target < n_targets and 0 <= source < n_sources):
                raise ValueError("edge indices must be valid (target, source) pairs.")
        return selected

    strength = _strength_from_result_or_coeffs(result, coeffs).copy()
    if exclude_self:
        np.fill_diagonal(strength, -np.inf)
    flat_order = np.argsort(strength.ravel())[::-1]
    selected = []
    for flat_idx in flat_order:
        if len(selected) >= top_n:
            break
        target, source = np.unravel_index(flat_idx, strength.shape)
        if not np.isfinite(strength[target, source]):
            continue
        selected.append((int(target), int(source)))
    return selected


def _boxplot_ylim(values: list[np.ndarray], signed: bool, percentile: float) -> tuple[float, float]:
    finite = np.concatenate([np.ravel(value[np.isfinite(value)]) for value in values if value.size])
    if finite.size == 0:
        return -1.0, 1.0
    percentile = float(np.clip(percentile, 0.0, 100.0))
    if signed:
        bound = float(np.percentile(np.abs(finite), percentile))
        bound = max(bound, np.finfo(float).eps)
        return -1.08 * bound, 1.08 * bound
    upper = float(np.percentile(finite, percentile))
    upper = max(upper, np.finfo(float).eps)
    return -0.02 * upper, 1.08 * upper


def _edge_label(target: int, source: int, names: list[str], sources=None) -> str:
    return f"{(names if sources is None else sources)[source]} -> {names[target]}"


def plot_edge_lag_boxplots(
    result: Any,
    *,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
    top_n: int = 6,
    exclude_self: bool = True,
    value: BoxplotValueName = "signed",
    variable_names: list[str] | tuple[str, ...] | None = None,
    branch: str = "endogenous",
    target_names=None,
    source_names=None,
    data=None,
    exog_inputs=None,
    batch_size: int = 256,
    percentile_ylim: float = 99.0,
    title: str = "Effective coefficient distributions by lag",
    figsize: tuple[float, float] | None = None,
    ncols: int | None = None,
    box_color: str = "#4C78A8",
    median_color: str = "#C43C39",
    save_path: str | Path | None = None,
    dpi: int = 300,
    show: bool = True,
) -> tuple[Any, Any]:
    """Plot per-edge boxplots with lag on the x-axis and coefficient on the y-axis.

    VARX supports separate branches and rectangular target/source axes. Supply
    data to evaluate the requested train/valid/test inputs; without data the
    fitted result's cached coefficients are used for backward compatibility.
    Invalid source/lag combinations are shaded, never treated as observations.

    ``edges`` are specified as ``(target, source)`` pairs, matching the tensor
    convention ``coeffs[:, lag, target, source]``. If ``edges`` is omitted, the
    strongest edges are selected from ``result.causal_strength``.

    Args:
        result: Fitted result object.
        edges: Optional target-source index pairs to plot.
        top_n: Maximum number of edges selected automatically.
        exclude_self: Whether automatic edge selection excludes self-edges.
        value: Coefficient transformation to display.
        variable_names: Optional variable labels.
        branch: Endogenous or external model branch to display.
        target_names: Optional target labels.
        source_names: Optional source labels.
        data: Input observations or a list of independent series.
        exog_inputs: External predictors corresponding to the supplied endogenous predictors.
        batch_size: Number of samples per batch.
        percentile_ylim: Percentile used to set the vertical axis limits.
        title: Optional figure title.
        figsize: Optional figure size in inches.
        ncols: Number of subplot columns.
        box_color: Color used for boxes.
        median_color: Color used for median lines.
        save_path: Optional output path for the figure.
        dpi: Resolution for saving the figure.
        show: Whether to display the figure.

    Returns:
        tuple: Matplotlib figure and axes."""
    plt = _require_matplotlib()
    coeffs = _branch_coeffs(result, branch, data, exog_inputs, batch_size)
    _, lags, names, sources = _branch_gate(result, branch, variable_names, target_names, source_names)
    n_samples, order, n_targets, n_sources = coeffs.shape
    if n_samples == 0:
        raise ValueError("result.coeffs must contain at least one sample.")
    if value not in ("signed", "absolute"):
        raise ValueError("value must be 'signed' or 'absolute'.")

    selected_edges = _select_edges(None if data is not None else result, coeffs, edges,
                                   top_n=top_n, exclude_self=exclude_self and branch == "endogenous")
    if not selected_edges:
        raise ValueError("no edges selected for plotting.")

    signed = value == "signed"
    edge_values = []
    for target, source in selected_edges:
        lag_values = [coeffs[:, k, target, source] for k in range(order)
                      if np.isfinite(coeffs[:, k, target, source]).any()]
        if not signed:
            lag_values = [np.abs(values) for values in lag_values]
        edge_values.extend(lag_values)
    ymin, ymax = _boxplot_ylim(edge_values, signed=signed, percentile=percentile_ylim)

    n_panels = len(selected_edges)
    if ncols is None:
        ncols = min(3, n_panels)
    nrows = ceil(n_panels / ncols)
    if figsize is None:
        panel_width = max(3.5, 0.65 * order + 0.9)
        figsize = (panel_width * ncols + 0.6, 2.8 * nrows + 0.9)

    xlabels = [_lag_title(lag) for lag in lags]
    ylabel = "effective coefficient" if signed else "|effective coefficient|"

    with plt.rc_context(_PAPER_RC):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            squeeze=False,
            sharey=True,
            constrained_layout=True,
        )
        fig.suptitle(title, fontsize=14, fontweight="semibold")

        for idx, (target, source) in enumerate(selected_edges):
            ax = axes.flat[idx]
            valid_lags = [k for k in range(order) if np.isfinite(coeffs[:, k, target, source]).any()]
            values_by_lag = [coeffs[:, k, target, source] for k in valid_lags]
            if not signed:
                values_by_lag = [np.abs(values) for values in values_by_lag]

            box = ax.boxplot(
                values_by_lag,
                patch_artist=True,
                widths=0.58,
                positions=np.asarray(valid_lags) + 1,
                showmeans=True,
                showfliers=False,
                medianprops={"color": median_color, "linewidth": 1.5},
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "white",
                    "markeredgecolor": "#222222",
                    "markersize": 3.5,
                },
                whiskerprops={"color": "#333333", "linewidth": 0.9},
                capprops={"color": "#333333", "linewidth": 0.9},
            )
            for patch in box["boxes"]:
                patch.set_facecolor(box_color)
                patch.set_alpha(0.78)
                patch.set_edgecolor("#222222")
                patch.set_linewidth(0.9)

            if signed:
                ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", alpha=0.7)
            ax.set_ylim(ymin, ymax)
            ax.set_title(_edge_label(target, source, names, sources), fontsize=10, fontweight="semibold")
            for k in set(range(order)) - set(valid_lags):
                ax.axvspan(k + 0.6, k + 1.4, color="#BDBDBD", alpha=0.35)
            ax.set_xticks(np.arange(1, order + 1))
            ax.set_xticklabels(xlabels)
            ax.set_xlabel("lag")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for idx in range(n_panels, nrows * ncols):
            axes.flat[idx].axis("off")

        _finish_figure(fig, save_path, dpi=dpi, show=show)
        return fig, axes
