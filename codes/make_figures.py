"""Figures of the report, with French labels.

    python codes/make_figures.py

Reads the tables of Part 1 (results/tables/cpu_proxy/) and Part 2 (results/tables/gpu/)
and writes report/figures/*.pdf.
Nothing is recomputed: no model, no cache.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables" / "gpu"
TABLES_PART1 = ROOT / "results" / "tables" / "cpu_proxy"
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
STYLES_PART1 = {"sd": ("SD", "#257de0", "o", "-"), "deg": STYLES["deg"], "se": STYLES["se"]}
# study: (parameter column, x label, value used in the paper)
SENSITIVITY = {
    "references": ("m", "références $M$", 10),
    "groups": ("beam", "rang de la cible", None),
    "thresholds": ("threshold", "seuil ROUGE-L", 0.3),
    "weight_temperature": ("weight_temperature", "température des poids", 0.1),
}
ADAPTIVE_COLOR = "#191919"


def panels(ylabel: str, titles: list[str], height: float = 1.75):
    fig, axes = plt.subplots(1, len(titles), figsize=(6.3, height), sharey=True)
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=9)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(ylabel, fontsize=8)
    return fig, axes


def plot_methods(ax, table: pd.DataFrame, x: str, methods: list[str], styles: dict = STYLES) -> None:
    for method in methods:
        label, color, marker, line = styles[method]
        data = table[table["method"] == method]
        ax.plot(data[x], data["auroc"], line, color=color, marker=marker, markersize=3.5,
                linewidth=1.3, label=label)


def save(fig, axes, name: str, ncol: int) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def sensitivity_figure() -> None:
    """Part 1, SciQ: one panel per study; the dotted line marks the value of the paper."""
    fig, axes = panels("AUROC", ["(a)", "(b)", "(c)", "(d)"], height=1.65)
    for ax, (study, (x, xlabel, paper_value)) in zip(axes, SENSITIVITY.items()):
        table = pd.read_csv(TABLES_PART1 / f"sensitivity_{study}_qwen2.5-0.5b_sciq_diverse_beam.csv")
        plot_methods(ax, table, x, [m for m in STYLES_PART1 if m in set(table["method"])], STYLES_PART1)
        ax.axhline(0.5, color="#c2c2c2", linewidth=0.8)
        if paper_value is not None:
            ax.axvline(paper_value, color="#999999", linewidth=0.9, linestyle=":")
        ax.set_xlabel(xlabel, fontsize=8)
    axes[0].set_xticks([2, 4, 6, 8, 10])
    axes[1].set_xticks([2, 4, 6, 8, 10])
    axes[3].set_xscale("log")
    axes[3].set_xticks([0.1, 0.5, 2], ["0.1", "0.5", "2"])
    axes[3].minorticks_off()
    save(fig, axes, "sensibilite", ncol=3)


def samples_figure() -> None:
    """AUROC (first answer) against the number of samples, with (C) adaptive stopping."""
    fig, axes = panels("AUROC", list(DATASETS.values()))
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
    fig, axes = panels("AUROC", list(DATASETS.values()))
    for ax, dataset in zip(axes, DATASETS):
        table = pd.read_csv(TABLES / f"lrm_threshold_{dataset}.csv")
        plot_methods(ax, table, "threshold", list(STYLES))
        ax.axvline(0.3, color="#c2c2c2", linewidth=0.8, linestyle=":")
        ax.set_xlabel("seuil ROUGE-L", fontsize=8)
    save(fig, axes, "lrm_seuil", ncol=6)


if __name__ == "__main__":
    sensitivity_figure()
    samples_figure()
    threshold_figure()
