# =============================================================================
# reasoning.py — Processing of Large Reasoning Model (LRM) outputs
# -----------------------------------------------------------------------------
# Role: an LRM outputs "<think> reasoning trace </think> final answer".
# The trace is long (hundreds to thousands of tokens): it exceeds the NLI model
# limit (512 tokens for DeBERTa) and makes the p^{1/L} normalization nearly
# uninformative. This module separates trace and answer.
#
# DATA CONTRACT
#   LRM Response = Response (common/generation.py) + the following keys:
#     "trace":            str    text inside <think> ... </think> ("" if absent)
#     "answer":           str    final answer after </think>, extracted
#                                (extract_final_answer); "" if invalid
#     "answer_logprob":   float  natural-log p(answer tokens | prompt, trace)
#     "answer_n_tokens":  int    number of answer tokens (>= 1 if valid)
#     "valid":            bool   False if </think> is missing (truncated generation)
#   "text" / "logprob" / "n_tokens" keep their meaning (full output, trace included).
#
# To implement:
#   - split_reasoning(text: str) -> tuple[str, str]
#       Returns (trace, final answer). Handle a missing </think> (truncated
#       generation): empty answer, flagged as invalid.
#
#   - extract_final_answer(answer_text: str, dataset: str) -> str
#       GSM8K: content of \boxed{...}, else the last number. QA: short answer.
#
#   - answer_token_span(tokenizer, token_ids: list[int]) -> tuple[int, int]
#       (start, end) indices of the final-answer tokens in the generated
#       sequence, to compute log p(answer | trace, x) only.
#
#   - (optional) reasoning_stats(text: str) -> dict
#       Trace length, number of "wait" / hesitations, etc. (for analysis).
# =============================================================================
