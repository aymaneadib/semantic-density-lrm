"""Datasets and prompts of Part 2 (Semantic Density on a reasoning model).

* GSM8K (openai/gsm8k, config "main", test split): grade-school math problems
  whose gold answer is the number after "####" in the solution.
* MATH level 5 (DigitalLearningGmbH/MATH-lighteval, test split): competition
  problems, much harder than GSM8K (which the LRM solves almost always, leaving
  no errors to detect). Only the problems whose gold answer (last \\boxed{} of
  the solution) is a whole number are kept, to check them as GSM8K.
* TriviaQA: validation questions of Part 1 (data.py), to compare with an LLM.
* SciQ: the evaluated questions of Part 1 (data.py), for the same comparison.

The questions are shuffled once with data_seed and cfg["n_questions"] keeps the
first n of them, so a small run is a prefix of a larger one (and its cache can be
extended).

LRMs are not prompted with few-shot examples: DeepSeek recommends a zero-shot
chat prompt without system message, asking for the final answer in \\boxed{}
(model card of DeepSeek-R1). The same instruction is used for TriviaQA so that the
answer is extracted the same way.
"""

from __future__ import annotations

import re

import numpy as np
from datasets import load_dataset

from data import _load_trivia_qa, load_qa_dataset
from reasoning import find_boxed

LRM_DATASETS = ("gsm8k", "math5", "trivia_qa", "sciq")

INSTRUCTIONS = {
    "gsm8k": "Please reason step by step, and put your final answer within \\boxed{}.",
    "math5": "Please reason step by step, and put your final answer within \\boxed{}.",
    "trivia_qa": ("Answer with a short answer only (a few words), "
                  "and put your final answer within \\boxed{}."),
}
INSTRUCTIONS["sciq"] = INSTRUCTIONS["trivia_qa"]


def load_lrm_dataset(name: str, cfg: dict) -> list[dict]:
    """Evaluated questions of one dataset, as {"id", "question", "answers"} dicts."""
    if name == "gsm8k":
        pool = _load_gsm8k()
    elif name == "math5":
        pool = _load_math5()
    elif name == "trivia_qa":
        pool, _ = _load_trivia_qa(n_shot=0)
    elif name == "sciq":
        pool, _ = load_qa_dataset("sciq", {**cfg, "n_questions": None})
    else:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {LRM_DATASETS}")
    order = np.random.default_rng(cfg["data_seed"]).permutation(len(pool))
    questions = [pool[i] for i in order]
    return questions if cfg["n_questions"] is None else questions[: cfg["n_questions"]]


def build_chat_prompt(tokenizer, question: str, dataset: str) -> str:
    """Chat prompt of the LRM: one user turn, then the start of the assistant turn
    (for R1-Distill the template ends with "<think>\\n", forcing the reasoning)."""
    messages = [{"role": "user", "content": f"{question}\n{INSTRUCTIONS[dataset]}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _load_gsm8k() -> list[dict]:
    rows = load_dataset("openai/gsm8k", "main", split="test")
    return [
        {
            "id": f"gsm8k-{i}",
            "question": row["question"].strip(),
            "answers": [row["answer"].split("####")[-1].strip().replace(",", "")],
        }
        for i, row in enumerate(rows)
    ]


def _load_math5() -> list[dict]:
    rows = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="test")
    questions = []
    for i, row in enumerate(rows):
        span = find_boxed(row["solution"])
        if row["level"] != "Level 5" or span is None:
            continue
        gold = row["solution"][span[0]:span[1]].strip()
        if re.fullmatch(r"-?\d+", gold):
            questions.append({"id": f"math5-{i}", "question": row["problem"].strip(), "answers": [gold]})
    return questions
