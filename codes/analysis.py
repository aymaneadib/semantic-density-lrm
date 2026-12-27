"""Does a high semantic density guarantee a correct answer?

SD is high when the reference responses agree with the target and are likely, so
it cannot catch an error the model makes consistently (a "confident
hallucination"). These helpers find such cases and measure how the accuracy
grows with SD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import select_targets


def high_density_errors(scores: pd.DataFrame, records: list[dict], threshold: float = 0.9,
                        method: str = "sd") -> pd.DataFrame:
    """Incorrect responses whose confidence is above `threshold`, most confident first,
    with their question and gold answers."""
    questions = {r["id"]: (r["question"], r["answers"]) for r in records}
    targets = select_targets(scores, "unique")
    errors = targets[(targets["correct"] == 0) & (targets[method] > threshold)]
    errors = errors.sort_values(method, ascending=False)
    return pd.DataFrame({
        "question_id": errors["question_id"],
        "question": [questions[q][0] for q in errors["question_id"]],
        "answers": [questions[q][1] for q in errors["question_id"]],
        "text": errors["text"],
        method: errors[method],
        "rouge_l": errors["rouge_l"],
    }).reset_index(drop=True)


def reliability_table(scores: pd.DataFrame, method: str = "sd", n_bins: int = 10) -> pd.DataFrame:
    """Accuracy of the responses in each confidence bin of [0, 1] (reliability diagram).

    A score in [0, 1] (SD, Deg, P(True)) would be calibrated if the accuracy of each
    bin matched its mean confidence.
    """
    targets = select_targets(scores, "unique")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(targets[method], edges[1:-1]), 0, n_bins - 1)
    grouped = targets.assign(bin=bins).groupby("bin")
    table = pd.DataFrame({
        "low": edges[:-1],
        "high": edges[1:],
        "mean_confidence": grouped[method].mean(),
        "accuracy": grouped["correct"].mean(),
        "n": grouped.size(),
    }, index=range(n_bins))
    table["n"] = table["n"].fillna(0).astype(int)
    return table


def share_correct_above(scores: pd.DataFrame, thresholds=(0.5, 0.7, 0.8, 0.9, 0.95),
                        method: str = "sd") -> pd.DataFrame:
    """For each threshold t: share of the responses with confidence > t, and accuracy
    among them. An accuracy below 1 means that a high density is no guarantee."""
    targets = select_targets(scores, "unique")
    rows = []
    for t in thresholds:
        kept = targets[targets[method] > t]
        rows.append({"threshold": t, "coverage": len(kept) / len(targets),
                     "accuracy": kept["correct"].mean() if len(kept) else float("nan"), "n": len(kept)})
    return pd.DataFrame(rows)
