"""Figures for the notebooks and the report (static matplotlib images).

Each function takes a table computed elsewhere (pipeline.evaluate, sensitivity.*,
analysis.*) and returns a matplotlib Figure; save_fig writes it to results/figs/
as PDF (for LaTeX) and PNG. Nothing is recomputed here.

Every method keeps the same color in every figure. The exact values are in the
tables, which the notebooks display next to the figures.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import resolve_path
from pipeline import METHODS

# Categorical palette, slots 1-8 in their fixed order; one slot per method, never reassigned.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = dict(zip(METHODS, PALETTE))
METHOD_LABELS = {"sd": "SD", "se": "SE", "p_true": "P(True)", "deg": "Deg",
                 "nl": "NL", "ne": "NE", "pe": "PE"}
METRIC_LABELS = {"auroc": "AUROC", "aupr": "AUPR"}

# Part 2 (reasoning model): at most 8 methods per figure, so that each one gets its
# own slot; the other methods are only in the tables.
LRM_PLOT_METHODS = ["sd_answer", "sd_output", "sd_output_end", "sd_uniform", "sd_embedding", "vote", "se", "deg"]
# A separate map: Part 1 colors never change.
LRM_COLORS = dict(zip(LRM_PLOT_METHODS, [PALETTE[i] for i in (0, 1, 7, 2, 3, 4, 5, 6)]))
METHOD_LABELS.update({"sd_answer": "SD answer (ours)", "sd_output": "SD as is", "sd_output_end": "SD as is, output end",
                      "sd_uniform": "SD uniform w",
                      "sd_embedding": "SD embedding", "vote": "Vote", "nl_answer": "NL answer",
                      "sd_answer_fullw": "SD answer, full w"})

INK = "#191919"        # titles, value labels
INK_SOFT = "#666666"   # axis ticks and titles, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CHANCE = 0.5           # AUROC and averaged AUPR of a random score


def save_fig(fig: plt.Figure, name: str, figs_dir: str = "results/figs") -> None:
    """Save {figs_dir}/{name}.pdf (for the report) and {figs_dir}/{name}.png."""
    folder = resolve_path(figs_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def plot_method_bars(table: pd.DataFrame, x: str = "model", facet: str | None = "dataset",
                     metric: str = "auroc", methods: list[str] = METHODS, highlight: str = "sd",
                     colors: dict = METHOD_COLORS) -> plt.Figure:
    """Grouped bars: one group per value of `x`, one bar per method, one panel per
    value of `facet`. Bars start at 0.5, the score of a random confidence; only the
    bars of the `highlight` method carry their value."""
    panels = [None] if facet is None else list(dict.fromkeys(table[facet]))
    methods = [m for m in methods if m in set(table["method"])]
    groups = list(dict.fromkeys(table[x]))

    width = 0.6 + len(panels) * (0.6 + 0.16 * len(methods) * len(groups))
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 3.4), sharey=True, squeeze=False)
    slot = 0.8 / len(methods)
    for ax, panel in zip(axes[0], panels):
        data = table if panel is None else table[table[facet] == panel]
        for k, method in enumerate(methods):
            values = [_value(data, {x: g, "method": method}, metric) for g in groups]
            positions = np.arange(len(groups)) - 0.4 + slot * (k + 0.5)
            heights = [v - CHANCE for v in values]
            ax.bar(positions, heights, bottom=CHANCE, width=slot * 0.85, color=colors[method],
                   label=METHOD_LABELS.get(method, method))
            if method == highlight:
                for pos, value in zip(positions, values):
                    if np.isfinite(value):
                        ax.text(pos, value + 0.005, f"{value:.2f}", ha="center", va="bottom",
                                fontsize=7, color=INK)
        ax.set_xticks(np.arange(len(groups)), groups)
        if panel is not None:
            ax.set_title(panel, color=INK, fontsize=10)
        _style(ax)
    axes[0][0].set_ylabel(f"{METRIC_LABELS.get(metric, metric)} (0.5 = random)", color=INK_SOFT)
    low = min(CHANCE, np.nanmin(table[metric]) - 0.02)
    axes[0][0].set_ylim(low, min(1.0, np.nanmax(table[metric]) + 0.05))
    _figure_legend(fig, axes[0][0])
    fig.tight_layout()
    return fig


def plot_metric_vs_param(table: pd.DataFrame, param: str, metric: str = "auroc",
                         xlabel: str | None = None, log_x: bool = False,
                         methods: list[str] = METHODS, colors: dict = METHOD_COLORS) -> plt.Figure:
    """One line per method against a numeric parameter (number of references,
    temperature, threshold, beam rank...). A band of +-1 std is drawn when the
    table has a "<metric>_std" column (random repeats). log_x: logarithmic x axis
    with a tick at each value of the parameter."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    methods = [m for m in methods if m in set(table["method"])]
    for method in methods:
        data = table[table["method"] == method].sort_values(param)
        color = colors.get(method, INK_SOFT)
        ax.plot(data[param], data[metric], color=color, lw=1.5, marker="o", ms=6,
                mec="white", mew=1.2, solid_capstyle="round", label=METHOD_LABELS.get(method, method))
        std_col = f"{metric}_std"
        if std_col in data and (data[std_col] > 0).any():
            ax.fill_between(data[param], data[metric] - data[std_col], data[metric] + data[std_col],
                            color=color, alpha=0.10, lw=0)
    if log_x:
        values = sorted(table[param].unique())
        ax.set_xscale("log")
        ax.set_xticks(values, [f"{v:g}" for v in values])
        ax.minorticks_off()
    ax.set_xlabel(xlabel or param, color=INK_SOFT)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), color=INK_SOFT)
    _style(ax)
    if len(methods) > 1:
        _figure_legend(fig, ax)
    fig.tight_layout()
    return fig


def plot_score_histograms(scores: pd.DataFrame, method: str = "sd", bins: int = 20) -> plt.Figure:
    """Distribution of a confidence score for correct and incorrect responses
    (one row per unique response)."""
    targets = scores[scores["is_first"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    edges = np.linspace(0.0, 1.0, bins + 1) if targets[method].between(0, 1).all() else bins
    for label, value, color in (("correct", 1, PALETTE[0]), ("incorrect", 0, PALETTE[1])):
        values = targets.loc[targets["correct"] == value, method]
        ax.hist(values, bins=edges, density=True, histtype="stepfilled", color=color, alpha=0.10)
        ax.hist(values, bins=edges, density=True, histtype="step", color=color, lw=1.5,
                label=f"{label} (n = {len(values)})")
    ax.set_xlabel(METHOD_LABELS.get(method, method), color=INK_SOFT)
    ax.set_ylabel("density", color=INK_SOFT)
    _style(ax)
    _figure_legend(fig, ax)
    fig.tight_layout()
    return fig


def plot_reliability(reliability: pd.DataFrame, method: str = "sd") -> plt.Figure:
    """Accuracy per confidence bin (analysis.reliability_table) against the diagonal
    of a perfectly calibrated score."""
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=INK_SOFT, lw=1.1, ls=(0, (6, 4)))
    ax.text(0.98, 0.93, "perfect calibration", ha="right", va="top", fontsize=8, color=INK_SOFT)
    data = reliability.dropna(subset=["accuracy"])
    ax.plot(data["mean_confidence"], data["accuracy"], color=METHOD_COLORS.get(method, PALETTE[0]),
            lw=1.5, marker="o", ms=6, mec="white", mew=1.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"mean {METHOD_LABELS.get(method, method)} in the bin", color=INK_SOFT)
    ax.set_ylabel("accuracy in the bin", color=INK_SOFT)
    _style(ax, grid_x=True)
    fig.tight_layout()
    return fig


def _value(data: pd.DataFrame, where: dict, column: str) -> float:
    mask = np.ones(len(data), dtype=bool)
    for key, value in where.items():
        mask &= (data[key] == value).to_numpy()
    return float(data.loc[mask, column].iloc[0]) if mask.any() else float("nan")


def _style(ax: plt.Axes, grid_x: bool = False) -> None:
    """Recessive chrome: solid hairline grid behind the data, light axis, soft ticks."""
    ax.set_axisbelow(True)
    ax.grid(axis="both" if grid_x else "y", color=GRID, lw=0.7, ls="-")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)


def _figure_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(labels), 7),
               frameon=False, fontsize=8, labelcolor=INK_SOFT, handlelength=1.4, columnspacing=1.2)


def plot_budget_curve(fixed: pd.DataFrame, adaptive: pd.DataFrame, metric: str = "auroc",
                      method: str = "sd_answer") -> plt.Figure:
    """(C) AUROC against the average number of samples per question: fixed budgets
    (first m samples) as a line, adaptive stopping (one point per tolerance) as dots."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    data = fixed[fixed["method"] == method].sort_values("m")
    ax.plot(data["m"], data[metric], color=PALETTE[0], lw=1.5, marker="o", ms=6, mec="white", mew=1.2,
            label="fixed number of samples")
    ax.plot(adaptive["mean_samples"], adaptive[metric], ls="none", color=PALETTE[1], marker="D", ms=7,
            mec="white", mew=1.2, label="adaptive stopping")
    # One label per cluster of nearby points, so that the tolerances stay readable.
    clusters: list[list] = []
    for _, row in adaptive.sort_values("mean_samples").iterrows():
        last = clusters[-1] if clusters else None
        if last and row["mean_samples"] - last[-1]["mean_samples"] < 0.6 and abs(row[metric] - last[-1][metric]) < 0.02:
            last.append(row)
        else:
            clusters.append([row])
    for cluster in clusters:
        label = "tol " + " / ".join(f"{row['tol']:g}" for row in cluster)
        ax.annotate(label, (cluster[0]["mean_samples"], cluster[0][metric]), xytext=(0, -13),
                    textcoords="offset points", fontsize=7, color=INK_SOFT)
    ax.set_xlabel("average number of sampled responses per question", color=INK_SOFT)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), color=INK_SOFT)
    _style(ax)
    _figure_legend(fig, ax)
    fig.tight_layout()
    return fig

