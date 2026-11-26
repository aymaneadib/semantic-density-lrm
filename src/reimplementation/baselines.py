# =============================================================================
# baselines.py — Competing uncertainty methods
# -----------------------------------------------------------------------------
# Role: implement the methods Semantic Density is compared to.
#
# DATA CONTRACT
#   Inputs come from an NLIRecord (reimplementation/experiments.py):
#     nli_matrix: float32 (M, M, 3)   (convention of common/nli.py)
#     logprobs:   float64 (M,)        natural-log p(y_i|x), unique responses
#     lengths:    int     (M,)        n_tokens of each unique response
#     counts:     int     (M,)        occurrences of each unique response
#   Sign convention:
#     *_entropy functions return the ENTROPY (>= 0, natural log, higher = less confident).
#     The negation into a confidence is done ONCE, in compute_scores
#     (columns se, pe, ne = -entropy). All other functions return confidences.
#   Question-level scores: se, pe, ne (one float per question).
#   Response-level scores: nl, deg (one float per unique response).
#
# To implement:
#   - cluster_by_equivalence(nli_matrix: np.ndarray) -> np.ndarray
#       Groups responses into semantic equivalence classes: i and j are equivalent
#       iff argmax(nli[i, j]) == ENTAILMENT and argmax(nli[j, i]) == ENTAILMENT.
#       Greedy algorithm of Kuhn et al. (2023): compare to the first member of
#       each existing cluster. Returns int (M,) cluster ids 0..K-1, numbered in
#       order of first appearance (response 0 is always in cluster 0).
#
#   - semantic_entropy(cluster_ids: np.ndarray, logprobs: np.ndarray,
#                      lengths: np.ndarray | None = None) -> float
#       SE = - Σ_C p(C|x) log p(C|x), where p(C|x) is the normalized sum of the
#       p(y|x) of the responses in cluster C (length-normalized if lengths given).
#
#   - discrete_semantic_entropy(cluster_ids: np.ndarray, counts: np.ndarray) -> float
#       Same with p(C|x) = share of sampled responses (counts) in cluster C.
#
#   - predictive_entropy(logprobs: np.ndarray) -> float
#       Monte-Carlo estimate: - mean of log p(y_i|x).
#
#   - normalized_entropy(logprobs: np.ndarray, lengths: np.ndarray) -> float
#       - mean of log p(y_i|x) / L_i.
#
#   - normalized_likelihood(logprob: float, length: int) -> float
#       Confidence of one response: log p(y|x) / L.
#
#   - degree_score(nli_matrix: np.ndarray, target_idx: int) -> float
#       "Deg" (Lin et al., 2023): mean of p_e = nli[target, j, ENTAILMENT]
#       over j != target, in [0, 1]. M == 1 -> 1.0.
#
#   - (optional) p_true(model, tokenizer, question: str, answer: str,
#                       samples: list[str]) -> float
#       Kadavath et al. (2022): probability that the model answers "True" to
#       "Is the proposed answer correct?". Confidence in [0, 1].
# =============================================================================
