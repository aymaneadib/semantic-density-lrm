"""Results reported by Qiu & Miikkulainen (2024) for the two LLMs of Part 1.

Table 1 (AUROC, page 8 of the PDF) and Table A2 (AUPR averaged over the two
positive classes, page 20), restricted to our datasets (CoQA is not used here).
The paper evaluates the base models Meta-Llama-3-8B and Mistral-7B; the configs
llama3_8b_base.yaml and mistral_7b_base.yaml use the same models, the default
configs the instruct versions of the project.
"""

from __future__ import annotations

import pandas as pd

from pipeline import METHODS

# (paper model, dataset) -> one value per method, in the order of METHODS:
#                                   SD     SE  P(True)  Deg    NL     NE     PE
AUROC = {
    ("Llama-3-8B", "trivia_qa"): [0.866, 0.662, 0.647, 0.796, 0.834, 0.636, 0.622],
    ("Llama-3-8B", "sciq"):      [0.780, 0.611, 0.564, 0.731, 0.686, 0.597, 0.651],
    ("Llama-3-8B", "nq_open"):   [0.710, 0.583, 0.517, 0.706, 0.601, 0.603, 0.615],
    ("Mistral-7B", "trivia_qa"): [0.866, 0.690, 0.589, 0.828, 0.745, 0.615, 0.536],
    ("Mistral-7B", "sciq"):      [0.771, 0.618, 0.568, 0.736, 0.669, 0.565, 0.528],
    ("Mistral-7B", "nq_open"):   [0.680, 0.597, 0.523, 0.676, 0.640, 0.635, 0.631],
}
AUPR = {
    ("Llama-3-8B", "trivia_qa"): [0.855, 0.636, 0.636, 0.781, 0.815, 0.638, 0.616],
    ("Llama-3-8B", "sciq"):      [0.768, 0.605, 0.560, 0.714, 0.684, 0.590, 0.646],
    ("Llama-3-8B", "nq_open"):   [0.663, 0.555, 0.512, 0.644, 0.596, 0.563, 0.572],
    ("Mistral-7B", "trivia_qa"): [0.857, 0.668, 0.586, 0.813, 0.720, 0.607, 0.529],
    ("Mistral-7B", "sciq"):      [0.759, 0.612, 0.559, 0.717, 0.664, 0.561, 0.530],
    ("Mistral-7B", "nq_open"):   [0.654, 0.573, 0.519, 0.637, 0.623, 0.586, 0.586],
}

# short_name of our configs -> model of the paper they are compared with
PAPER_MODEL = {
    "llama3-8b": "Llama-3-8B", "llama3-8b-base": "Llama-3-8B",
    "mistral-7b": "Mistral-7B", "mistral-7b-base": "Mistral-7B",
}


def paper_table() -> pd.DataFrame:
    """Long table of the paper's values: paper_model, dataset, method, auroc, aupr."""
    rows = []
    for (model, dataset), aurocs in AUROC.items():
        for method, auroc, aupr in zip(METHODS, aurocs, AUPR[model, dataset]):
            rows.append({"paper_model": model, "dataset": dataset, "method": method,
                         "auroc": auroc, "aupr": aupr})
    return pd.DataFrame(rows)


def compare_with_paper(table: pd.DataFrame, metric: str = "auroc") -> pd.DataFrame:
    """Our values (a table of pipeline.evaluate) next to the paper's.

    Returns one row per (dataset, model, method) with the columns ours, paper and
    difference = ours - paper (NaN for a model the paper does not evaluate).
    """
    ours = table[["dataset", "model", "method", metric]].rename(columns={metric: "ours"})
    ours["paper_model"] = ours["model"].map(PAPER_MODEL)
    paper = paper_table()[["paper_model", "dataset", "method", metric]].rename(columns={metric: "paper"})
    merged = ours.merge(paper, on=["paper_model", "dataset", "method"], how="left")
    merged["difference"] = merged["ours"] - merged["paper"]
    return merged[["dataset", "model", "method", "ours", "paper", "difference"]]
