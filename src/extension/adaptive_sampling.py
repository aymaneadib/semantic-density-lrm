# =============================================================================
# adaptive_sampling.py — (C) Adaptive number of reference responses
# -----------------------------------------------------------------------------
# Motivation: LRM generations are expensive (long traces), so generating 10
# references per question is costly. SD is a weighted average of kernel values:
# once enough references agree, adding more barely changes it. We add
# references one by one and stop when SD has stabilized.
# Answers "can we reduce the number of generations?" with a per-question budget
# instead of a fixed M.
#
# To implement:
#   - adaptive_semantic_density(nli_matrix: np.ndarray, weights: np.ndarray,
#                               target_idx: int, min_refs: int, tol: float,
#                               patience: int) -> tuple[float, int]
#       Simulated on cached references (taken in generation order): returns
#       (final SD, number of references actually used).
#       Stop rule: |SD_m - SD_{m-1}| < tol for `patience` consecutive steps.
#   - (optional) a variant stopping on a confidence interval of SD
#       (bootstrap over the current references).
# =============================================================================
