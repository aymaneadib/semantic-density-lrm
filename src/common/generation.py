# =============================================================================
# generation.py — Response generation and sequence probabilities
# -----------------------------------------------------------------------------
# Role: for each prompt x, produce
#   - a target response y* (greedy decoding),
#   - M reference responses y_1..y_M: diverse beam search for LLMs (as in the
#     paper), temperature sampling for LRMs,
#   - for each response: log p(y|x) = Σ_j log p(y_j | y_<j, x) and its length L.
# These quantities feed the weights w_i = p(y_i|x)^{1/L_i} of Semantic Density
# and the likelihood-based baselines (entropies, normalized likelihood).
#
# DATA CONTRACT
#   Response (dict, JSON-serializable):
#     "text":           str          cleaned answer (clean_answer applied, stripped).
#                                    LRM: full decoded output, trace included.
#     "logprob":        float        natural-log p(text | prompt) = sum(token_logprobs),
#                                    ALWAYS recomputed with sequence_logprob on the
#                                    cleaned text (never the beam/sampling scores).
#                                    EOS token not included.
#     "n_tokens":       int          L = len(token_logprobs), always >= 1
#     "token_logprobs": list[float]  one natural-log prob per token of `text`
#   Empty responses (text == "" after cleaning) are discarded from the references.
#   generate_target never returns an empty text (fallback: stripped raw output).
#   References are returned in generation order (beam group order / sample order):
#   this order is kept downstream (used by the number-of-references ablation).
#
# To implement:
#   - load_llm(model_name: str, dtype: str, device: str) -> (model, tokenizer)
#
#   - generate_target(model, tokenizer, prompt: str, max_new_tokens: int) -> Response
#       Greedy decoding.
#
#   - generate_references(model, tokenizer, prompt: str, n: int, method: str,
#                         temperature: float, top_p: float,
#                         diversity_penalty: float, max_new_tokens: int) -> list[Response]
#       method = "diverse_beam" (num_beams = num_beam_groups = n)
#             or "sampling"     (do_sample=True, num_return_sequences = n).
#       Returns <= n responses (empty ones dropped), duplicates NOT removed here
#       (deduplication is done in reimplementation/semantic_density.py).
#
#   - sequence_logprob(model, tokenizer, prompt: str, response: str)
#         -> tuple[float, int, list[float]]
#       Returns (logprob, n_tokens, token_logprobs) of `response` given `prompt`
#       with one forward pass on prompt + response.
#
#   - clean_answer(text: str) -> str
#       Cuts the response at the first newline / stop pattern ("Question:", ...).
#       (Not applied to LRM outputs: see src/extension/reasoning.py.)
# =============================================================================
