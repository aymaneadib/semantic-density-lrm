# =============================================================================
# correctness.py — Correct / incorrect labels for responses
# -----------------------------------------------------------------------------
# Role: produce the binary labels used for AUROC / AUPR.
# Paper's criterion (from Kuhn et al.): a response is correct if
# ROUGE-L(response, one of the gold answers) > 0.3.
# For GSM8K (LRM): numeric equality of the extracted final answer.
#
# DATA CONTRACT
#   Inputs: pred = Response["text"] (str), refs = QAExample["answers"] (list[str]),
#           dataset = one of "trivia_qa", "sciq", "nq_open", "gsm8k".
#   Output of is_correct: bool. Stored as int {0, 1} in the Scores DataFrame.
#   Comparison is strict: correct iff rouge_l(pred, refs) > threshold.
#
# To implement:
#   - rouge_l(pred: str, refs: list[str]) -> float
#       Max ROUGE-L F-score over the gold answers (rouge-score package), in [0, 1].
#
#   - numeric_match(pred: str, ref: str) -> bool
#       Normalizes (commas, units, spaces) then compares the numbers.
#
#   - is_correct(pred: str, refs: list[str], dataset: str,
#                threshold: float = 0.3) -> bool
#       Picks the criterion from the dataset: ROUGE-L for QA, numeric_match for GSM8K.
# =============================================================================
