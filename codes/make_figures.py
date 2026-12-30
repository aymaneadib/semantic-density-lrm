"""Figures of the extension section of the report, with French labels.

    python codes/make_figures.py

Reads the Part 2 tables (results/tables/gpu/) and writes report/figures/*.pdf.
Nothing is recomputed: no model, no cache.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables" / "gpu"
FIGURES = ROOT / "report" / "figures"
DATASETS = {"trivia_qa": "TriviaQA", "sciq": "SciQ"}

# method: (label, color, marker, line style); same colors as codes/plotting.py
STYLES = {
    "sd_answer": ("SD réponse (A)", "#257de0", "o", "-"),
    "sd_output": ("SD telle quelle", "#f47230", "s", "-"),
    "sd_embedding": ("SD embeddings (B)", "#f2a600", "^", "-"),
    "vote": ("Vote", "#ee7fac", "D", "--"),
    "se": ("SE", "#008a17", "v", "--"),
    "deg": ("Deg", "#6a4ce2", "x", "--"),
}
ADAPTIVE_COLOR = "#191919"


def panels(ylabel: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True)
    for ax, title in zip(axes, DATASETS.values()):
        ax.set_title(title, fontsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(ylabel, fontsize=8)
    return fig, axes


def plot_methods(ax, table: pd.DataFrame, x: str, methods: list[str]) -> None:
    for method in methods:
        label, color, marker, line = STYLES[method]
        data = table[table["method"] == method]
        ax.plot(data[x], data["auroc"], line, color=color, marker=marker, markersize=3.5,
                linewidth=1.3, label=label)


def save(fig, axes, name: str, ncol: int) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def samples_figure() -> None:
    """AUROC (first answer) against the number of samples, with (C) adaptive stopping."""
    fig, axes = panels("AUROC (1re réponse)")
    for ax, dataset in zip(axes, DATASETS):
        fixed = pd.read_csv(TABLES / f"lrm_samples_{dataset}.csv")
        plot_methods(ax, fixed[fixed["m"] >= 2], "m", ["sd_answer", "sd_output", "vote"])
        adaptive = pd.read_csv(TABLES / f"lrm_adaptive_{dataset}.csv")
        adaptive = adaptive[adaptive["tol"] > 0].sort_values("mean_samples")
        ax.plot(adaptive["mean_samples"], adaptive["auroc"], ":", color=ADAPTIVE_COLOR, marker="*",
                markersize=6, linewidth=1.1, label="(A) avec arrêt adaptatif (C)")
        ax.set_xlabel("nombre d'échantillons (moyen pour C)", fontsize=8)
    save(fig, axes, "lrm_echantillons", ncol=4)


def threshold_figure() -> None:
    """AUROC (unique answers) against the ROUGE-L threshold of a correct answer."""
    fig, axes = panels("AUROC (réponses uniques)")
    for ax, dataset in zip(axes, DATASETS):
        table = pd.read_csv(TABLES / f"lrm_threshold_{dataset}.csv")
        plot_methods(ax, table, "threshold", list(STYLES))
        ax.axvline(0.3, color="#c2c2c2", linewidth=0.8, linestyle=":")
        ax.set_xlabel("seuil ROUGE-L", fontsize=8)
    save(fig, axes, "lrm_seuil", ncol=6)


if __name__ == "__main__":
    samples_figure()
    threshold_figure()
