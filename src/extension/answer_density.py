# =============================================================================
# answer_density.py — (A) Semantic Density at the final-answer level
# -----------------------------------------------------------------------------
# Motivation: for an LRM, a response is (r, a) with r the reasoning trace and a
# the final answer. What we want the confidence of is a, and r is a latent variable:
#     p(a|x) = Σ_r p(a|r,x) p(r|x)
# Sampled references are already draws r_i ~ p(r|x), so a natural weight is
#     w_i = p(a_i | r_i, x)^{1/L_{a_i}}      (answer tokens only)
# instead of p(r_i, a_i | x)^{1/L_i}, which flattens towards uniform weights when
# L_i ~ thousands of tokens. The NLI is applied on (x + final answer), which
# also respects the 512-token limit of the NLI model.
# Variant to compare: uniform weights (pure Monte-Carlo estimate of p(r|x)).
#
# To implement:
#   - answer_level_weights(answer_logprobs: np.ndarray, answer_lengths: np.ndarray,
#                          temperature: float = 1.0) -> np.ndarray
#   - answer_semantic_density(target_idx: int, nli_matrix_answers: np.ndarray,
#                             weights: np.ndarray) -> float
#       Reuses expected_sq_distance / epanechnikov_kernel / semantic_density
#       from src/reimplementation/semantic_density.py (do not duplicate them).
#   - answer_semantic_density_all(nli_matrix_answers, weights) -> np.ndarray
# =============================================================================
