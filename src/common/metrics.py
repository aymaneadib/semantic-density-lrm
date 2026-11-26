# =============================================================================
# metrics.py — Evaluation metrics for confidence scores
# -----------------------------------------------------------------------------
# Role: measure how well a confidence score separates correct from incorrect
# responses (scikit-learn is enough).
#
# DATA CONTRACT
#   confidences: np.ndarray float, shape (N,), higher = more confident
#   labels:      np.ndarray int,   shape (N,), values in {0, 1}, 1 = correct
#   If labels contain a single class, auroc / aupr return float("nan") (no crash).
#
# To implement:
#   - auroc(confidences: np.ndarray, labels: np.ndarray) -> float
#
#   - aupr(confidences: np.ndarray, labels: np.ndarray) -> float
#       As in the paper: average of the AUPR with "correct" as positive class and
#       the AUPR with "incorrect" as positive class (score = -confidence).
#
#   - bootstrap_ci(metric_fn, confidences, labels, n_boot: int = 1000,
#                  seed: int = 0, alpha: float = 0.05) -> tuple[float, float]
#       Returns (low, high) bootstrap confidence interval, resampling rows.
#
#   - results_table(confidences: dict[str, np.ndarray], labels: np.ndarray,
#                   n_boot: int = 0) -> pd.DataFrame
#       One row per method. Columns (in this order):
#         method (str), auroc (float), aupr (float),
#         auroc_low, auroc_high (float, NaN if n_boot == 0), n (int), accuracy (float)
#       accuracy = labels.mean(). Displayed in the notebooks, exportable with df.to_latex.
# =============================================================================
