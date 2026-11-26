# =============================================================================
# semantic_density.py — Core of the Semantic Density reimplementation
# -----------------------------------------------------------------------------
# Role: compute the confidence SD(y*|x) of a target response y* from the NLI
# probabilities (src/common/nli.py) and the reference log-probabilities
# (src/common/generation.py).
#
# Idea: responses are embedded in a semantic space (||v|| = 1/2) where
# equivalent responses are at distance 0, unrelated ones at sqrt(2)/2 and
# contradictory ones at 1. The probability density at v* is estimated with a
# kernel estimator weighted by the probabilities of the references.
#
# Formulas (to be justified in the report, method section):
#   expected squared distance :  d_i = E||v* - v_i||^2 = p_c + 1/2 * p_n
#   Epanechnikov kernel (without normalization constant):
#                                K_i = (1 - d_i) * 1{d_i <= 1}
#   reference weights :          w_i = p(y_i|x)^{1/L_i}
#                                (length normalization, optionally with a
#                                temperature on token probabilities)
#   semantic density :           SD(y*|x) = Σ_i w_i K_i / Σ_i w_i     ∈ [0, 1]
# Identical references are deduplicated before the computation.
#
# DATA CONTRACT
#   Inputs come from an NLIRecord (reimplementation/experiments.py):
#     nli_matrix: float32 (M, M, 3), convention of common/nli.py (nli[i, j]: premise i)
#     weights:    float64 (M,), > 0, NOT required to sum to 1
#   Index i always refers to NLIRecord["texts"][i]; index 0 = greedy target.
#   For target t and reference i, the NLI probs used are nli_matrix[t, i]
#   (premise = target, hypothesis = reference).
#   Outputs: SD values are float in [0, 1]; semantic_density_all returns float64 (M,).
#   Edge case M == 1: SD = 1.0.
#
# To implement:
#   - normalize_text(text: str) -> str
#       Lowercase, collapse whitespace, strip, remove trailing punctuation.
#       Used as the deduplication key (also used by the extension).
#
#   - deduplicate(responses: list[Response]) -> tuple[list[Response], np.ndarray]
#       Keeps the FIRST occurrence of each normalized text, preserving order.
#       Returns (unique responses, counts) with counts: int (M,), number of
#       occurrences of each unique text. The caller passes [target] + references,
#       so the greedy target is always at index 0.
#
#   - expected_sq_distance(nli_probs: np.ndarray) -> np.ndarray
#       (..., 3) -> (...) : p_c + 0.5 * p_n
#
#   - epanechnikov_kernel(sq_dist: np.ndarray) -> np.ndarray
#       Same shape as input, values in [0, 1].
#
#   - reference_weights(logprobs: np.ndarray, lengths: np.ndarray,
#                       temperature: float = 1.0) -> np.ndarray
#       exp(logprob / (L * temperature)), float64 (M,).
#       Compute in log space, subtract the max before exp for stability.
#
#   - semantic_density(target_idx: int, nli_matrix: np.ndarray,
#                      weights: np.ndarray) -> float
#       SD of response target_idx with respect to the references.
#       (Decide and document: is the target included in its own references?
#       If included, its kernel value is 1.)
#       Taking `weights` (not logprobs) lets the extension plug in other weights.
#
#   - semantic_density_all(nli_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray
#       SD of each unique response, each taken in turn as the target
#       (as in the paper, all responses are used as targets for the AUROC).
# =============================================================================
