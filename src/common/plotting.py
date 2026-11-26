# =============================================================================
# plotting.py — Figure helpers used in the result notebooks
# -----------------------------------------------------------------------------
# Role: keep plotting code out of the notebooks. Each function takes already
# computed results (DataFrames from experiments.py), returns a matplotlib Figure,
# and the notebook saves it to results/figs/ (the report includes figures from there).
# Style: simple matplotlib, one fixed color per method across all figures.
#
# DATA CONTRACT
#   Method names = the score column names of the Scores DataFrame:
#       "sd", "se", "pe", "ne", "nl", "deg" (+ extension: "sd_answer", "sd_embedding", ...)
#   METHOD_COLORS: dict[str, str] module constant, one color per method name.
#   METHOD_LABELS: dict[str, str] module constant, display name ("sd" -> "SD", ...).
#   Inputs are the DataFrames defined in reimplementation/experiments.py
#   (Evaluation DataFrame, Ablation DataFrame); functions never recompute metrics.
#
# To implement:
#   - save_fig(fig, name: str, figs_dir: str = "results/figs") -> None
#       Saves "{figs_dir}/{name}.pdf" (for LaTeX) and "{figs_dir}/{name}.png".
#
#   - plot_method_comparison(eval_df: pd.DataFrame, metric: str = "auroc") -> Figure
#       eval_df: Evaluation DataFrame with columns model, dataset, method, <metric>.
#       Grouped bar plot: x = (model, dataset), one bar per method (main result).
#
#   - plot_metric_vs_param(ablation_df: pd.DataFrame, x: str,
#                          y: str = "auroc_mean", err: str | None = "auroc_std") -> Figure
#       ablation_df: Ablation DataFrame (columns x, method, y, err).
#       One line per method, error band = ±err.
#       Used for: number of references m, temperature, adaptive tolerance...
#
#   - plot_score_histograms(scores_df: pd.DataFrame, method: str = "sd") -> Figure
#       Histogram of scores_df[method] for correct == 1 vs correct == 0
#       ("does a high density guarantee a correct answer?").
#
#   - (optional) plot_reliability(scores_df: pd.DataFrame, method: str = "sd",
#                                 n_bins: int = 10) -> Figure
#       Calibration curve of a score in [0, 1] (accuracy per score bin).
# =============================================================================
