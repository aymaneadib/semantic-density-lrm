# =============================================================================
# data.py — Dataset loading and prompt construction
# -----------------------------------------------------------------------------
# Role: provide a uniform list of questions, whatever the dataset.
# Planned datasets (via HuggingFace `datasets`):
#   - reimplementation (LLMs): trivia_qa (rc.nocontext), sciq, nq_open — short QA, as in the paper
#   - extension (LRM):         gsm8k (math reasoning, numeric answer) + trivia_qa (comparison)
# Dataset names used everywhere (configs, run_name, is_correct):
#   "trivia_qa", "sciq", "nq_open", "gsm8k"
#
# DATA CONTRACT
#   QAExample (dict):
#     "id":       str        unique within the dataset, "{dataset}-{original id or row index}"
#     "question": str        question text, stripped
#     "context":  str | None None for all our datasets (kept for CoQA-like datasets)
#     "answers":  list[str]  gold answers / aliases, len >= 1, raw case.
#                            gsm8k: one string with the final number only (e.g. "72")
#   The subsample is deterministic: same (name, split, n, seed) -> same ids, same order.
#
# To implement:
#   - load_qa_dataset(name: str, split: str, n: int, seed: int) -> list[QAExample]
#       Loads the dataset, converts it to QAExample, and deterministically
#       subsamples n questions (seed).
#
#   - get_few_shot_examples(name: str, k: int, seed: int) -> list[QAExample]
#       Draws k examples (train split, disjoint from evaluation) for the prompt.
#
#   - build_prompt(example: QAExample, dataset: str, few_shot: list[QAExample] | None,
#                  tokenizer=None, chat: bool = True) -> str
#       Returns the full prompt string, ready to tokenize (chat template already
#       applied if chat=True, with add_generation_prompt=True).
#       Instruction: answer briefly (QA), or reason then give the final answer
#       in \boxed{} (GSM8K / LRM).
# =============================================================================
