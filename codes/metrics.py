"""Evaluation of confidence scores (Section 4.1, Appendices A.2 and A.4).

A good confidence score ranks correct responses above incorrect ones.
- AUROC: probability that a random correct response gets a higher confidence than
  a random incorrect one (0.5 = random guess, 1 = perfect).
- AUPR: as in Appendix A.4, the average of two areas under the precision-recall
  curve, one with the correct responses as positives (scored by the confidence),
  one with the incorrect responses as positives (scored by minus the confidence).
  Each area is estimated by the average precision.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """AUROC of a confidence score; NaN when only one class is present."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=int)
    if correct.min() == correct.max():
        return float("nan")
    return float(roc_auc_score(correct, confidence))


def aupr(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Average of the AUPR with correct responses as positives and the AUPR with
    incorrect responses as positives; NaN when only one class is present."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=int)
    if correct.min() == correct.max():
        return float("nan")
    detect_correct = average_precision_score(correct, confidence)
    detect_incorrect = average_precision_score(1 - correct, -confidence)
    return float(0.5 * (detect_correct + detect_incorrect))


def bootstrap_ci(metric: Callable, confidence: np.ndarray, correct: np.ndarray,
                 groups: np.ndarray | None = None, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of metric(confidence, correct).

    The responses to one question are not independent (they share the question and
    the question-level scores), so whole questions (`groups`) are resampled.
    """
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=int)
    groups = np.arange(len(correct)) if groups is None else np.asarray(groups)
    _, group_index = np.unique(groups, return_inverse=True)
    order = np.argsort(group_index, kind="stable")
    rows_of_group = np.split(order, np.cumsum(np.bincount(group_index))[:-1])

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(rows_of_group), size=len(rows_of_group))
        rows = np.concatenate([rows_of_group[g] for g in picked])
        values.append(metric(confidence[rows], correct[rows]))
    low, high = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def evaluation_table(scores: pd.DataFrame, methods: list[str], n_boot: int = 0,
                     seed: int = 0) -> pd.DataFrame:
    """One row per method: auroc, aupr, bootstrap interval of the AUROC (NaN if
    n_boot == 0), number of responses n and accuracy (share of correct responses).

    `scores` needs a "correct" column, a "question_id" column and one confidence
    column per method (higher = more confident).
    """
    rows = []
    for method in methods:
        if method not in scores or scores[method].isna().all():
            continue
        kept = scores[scores[method].notna()]
        confidence = kept[method].to_numpy(dtype=float)
        correct = kept["correct"].to_numpy(dtype=int)
        low = high = float("nan")
        if n_boot:
            low, high = bootstrap_ci(auroc, confidence, correct, kept["question_id"].to_numpy(),
                                     n_boot=n_boot, seed=seed)
        rows.append({
            "method": method,
            "auroc": auroc(confidence, correct),
            "aupr": aupr(confidence, correct),
            "auroc_low": low,
            "auroc_high": high,
            "n": len(kept),
            "accuracy": float(correct.mean()),
        })
    return pd.DataFrame(rows)


def paired_t_test(table: pd.DataFrame, reference: str = "sd", metric: str = "auroc") -> pd.DataFrame:
    """Paired t-test of `reference` against every other method, the pairs being the
    (model, dataset) runs of `table` (Appendix A.2). Two-sided p-values.

    With few runs (e.g. 2 models x 3 datasets) the test has little power: the paper
    pairs 28 runs (7 LLMs x 4 datasets).
    """
    wide = table.pivot_table(index=["model", "dataset"], columns="method", values=metric)
    rows = []
    for method in wide.columns:
        if method == reference:
            continue
        pairs = wide[[reference, method]].dropna()
        if len(pairs) < 2:
            continue
        t_stat, p_value = stats.ttest_rel(pairs[reference], pairs[method])
        rows.append({
            "method": method,
            f"mean_{metric}_gain": float((pairs[reference] - pairs[method]).mean()),
            "t": float(t_stat),
            "p_value": float(p_value),
            "n_pairs": len(pairs),
        })
    return pd.DataFrame(rows)
