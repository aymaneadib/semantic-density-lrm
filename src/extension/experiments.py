# =============================================================================
# experiments.py — Experiment functions for PART 2 (called from results/03 notebook)
# -----------------------------------------------------------------------------
# Role: run SD and its extensions on an LRM and return comparable tables.
# Reuses the PART 1 pipeline (src/reimplementation/experiments.py) for caching,
# generation and evaluation; only adds what is LRM-specific.
#
# DATA CONTRACT
#   Reuses the PART 1 contracts (reimplementation/experiments.py):
#   - GenerationRecord whose target / references are LRM Responses (reasoning.py)
#   - NLIRecord: answer-level NLI records have the same keys, with
#     "texts" = deduplicated final answers (index 0 = greedy target's answer),
#     "logprobs" / "lengths" = answer_logprob / answer_n_tokens.
#     Cache kind: "nli-answers-{nli_short}".
#   - LRM Scores DataFrame = Scores DataFrame columns, one row per (question,
#     unique final answer), + extension columns:
#       sd_original   float  SD as in the paper (full text truncated for NLI,
#                            full-sequence weights)
#       sd_answer     float  (A) answer_density.py
#       sd_embedding  float  (B) embedding_density.py
#     (se, deg computed on final answers). Higher = more confident everywhere.
#   - adaptive_budget_study returns an Ablation DataFrame with param column "tol"
#     and an extra column "mean_refs_used" (float).
#
# To implement:
#   - get_lrm_generations(cfg: dict, dataset: str, overwrite: bool = False)
#         -> list[GenerationRecord]
#       Calls get_generations from PART 1, then for every response adds the
#       LRM Response keys (reasoning.py).
#
#   - get_answer_nli_matrices(cfg, dataset, generations, overwrite=False) -> list[NLIRecord]
#       Same as get_nli_matrices but on (x + final answer), deduplicated on answers.
#
#   - compute_lrm_scores(cfg, generations, nli_full, nli_answers) -> pd.DataFrame
#       LRM Scores DataFrame (above).
#
#   - adaptive_budget_study(nli_records, scores, tols: list[float]) -> pd.DataFrame
#       (C) AUROC and average number of references used, for each tolerance.
#
#   - compare_methods(scores: pd.DataFrame) -> pd.DataFrame
#       Evaluation DataFrame of all variants (uses evaluate from PART 1).
# =============================================================================
