"""Result tables laid out like Table 1 of the paper, and their LaTeX export."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import METHODS

LABELS = {"sd": "SD", "se": "SE", "p_true": "P(True)", "deg": "Deg", "nl": "NL", "ne": "NE", "pe": "PE"}


def wide_table(table: pd.DataFrame, metric: str = "auroc") -> pd.DataFrame:
    """One row per (dataset, model), one column per method, as in Table 1."""
    wide = table.pivot_table(index=["dataset", "model"], columns="method", values=metric, sort=False)
    return wide[[m for m in METHODS if m in wide.columns]]


def parameter_table(table: pd.DataFrame, param: str, metric: str = "auroc") -> pd.DataFrame:
    """One row per value of a sensitivity parameter, one column per method (in the
    order of Table 1), from the long tables of sensitivity.py."""
    wide = table.pivot_table(index=param, columns="method", values=metric, sort=False, dropna=False)
    return wide[[m for m in METHODS if m in wide.columns]]


def to_latex(wide: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """LaTeX table (booktabs) with the best method of each row in bold."""
    methods = list(wide.columns)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\begin{tabular}{ll" + "c" * len(methods) + "}", r"\toprule",
        "Dataset & Model & " + " & ".join(LABELS.get(m, m) for m in methods) + r" \\", r"\midrule",
    ]
    previous = None
    for (dataset, model), row in wide.iterrows():
        best = np.nanmax(row.to_numpy(dtype=float))
        cells = [rf"\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}" if np.isfinite(v) else "--"
                 for v in row.to_numpy(dtype=float)]
        if previous is not None and dataset != previous:
            lines.append(r"\midrule")
        name = dataset.replace("_", r"\_") if dataset != previous else ""
        lines.append(f"{name} & {model} & " + " & ".join(cells) + r" \\")
        previous = dataset
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)
