# =============================================================================
# nli.py — NLI model and entailment probabilities between responses
# -----------------------------------------------------------------------------
# Role: estimate the semantic relation between two responses to the same question.
# For a pair (y_a, y_b), with x the question:
#     NLI(premise = x + y_a, hypothesis = x + y_b) -> (p_c, p_n, p_e)
#     c = contradiction, n = neutral, e = entailment
# Bidirectional version: average of both directions (a->b and b->a).
#
# Default model: microsoft/deberta-large-mnli. For the sensitivity study, try
# other models (e.g. roberta-large-mnli, a smaller DeBERTa-v3 NLI model, ...).
# Warning: the label order depends on the model -> read config.id2label and
# reorder to the fixed order below.
#
# DATA CONTRACT
#   Module constants (import them, never hard-code 0/1/2 elsewhere):
#       CONTRADICTION = 0, NEUTRAL = 1, ENTAILMENT = 2
#   Text given to the NLI model for a response y to question x:
#       f"{x} {y}"   (question, one space, response)
#   NLI matrix: np.ndarray, dtype float32, shape (M, M, 3)
#       nli[i, j] = (p_c, p_n, p_e) with premise = texts[i], hypothesis = texts[j]
#       each nli[i, j] sums to 1
#       bidirectional=True  -> symmetric: nli[i, j] == nli[j, i] = mean of both directions
#       diagonal nli[i, i] = (0, 0, 1) (set directly, not computed)
#
# To implement:
#   - class NLIModel
#       __init__(self, model_name: str, device: str)
#       predict(self, premises: list[str], hypotheses: list[str],
#               batch_size: int = 32) -> np.ndarray
#           Returns an (N, 3) float32 array, columns in the fixed order (c, n, e).
#
#   - pairwise_probs(nli: NLIModel, question: str, responses: list[str],
#                    bidirectional: bool = True, batch_size: int = 32) -> np.ndarray
#       NLI matrix (contract above) between all pairs of `responses`
#       (already deduplicated by the caller). M = len(responses).
# =============================================================================
