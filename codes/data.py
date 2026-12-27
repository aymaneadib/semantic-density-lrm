"""Question-answering datasets and the few-shot prompt.

Protocol of Qiu & Miikkulainen (2024), Appendix A.1, which is also the one of
their code:

* TriviaQA: HF dataset "trivia_qa" (config rc.nocontext), validation split.
  1705 questions are drawn with datasets.train_test_split(seed=10). The few-shot
  examples are the first 10 questions of the train split.
* SciQ: test split of LitCab (github.com/launchnlp/LitCab, 1000 questions).
  The first 10 are the few-shot examples, the 990 others are evaluated.
* NQ: test split of LitCab (NQ-open, 3610 questions). The first 10 are the
  few-shot examples, 1800 of the others are drawn with train_test_split(seed=10).

Every dataset uses the 10-shot prompt of Kuhn et al. (2023), see build_prompt.

An example is a dict {"id": str, "question": str, "answers": list[str]}, where
"answers" holds the gold answers used by the ROUGE-L correctness check.
"""

from __future__ import annotations

import urllib.request

from datasets import Dataset, load_dataset

from config import resolve_path

DATASETS = ("trivia_qa", "sciq", "nq_open")

# Number of evaluated questions in the paper (None = every question).
PAPER_N_QUESTIONS = {"trivia_qa": 1705, "sciq": None, "nq_open": 1800}

LITCAB_URL = "https://raw.githubusercontent.com/launchnlp/LitCab/main/{folder}/test.txt"
LITCAB_FOLDER = {"sciq": "sciq", "nq_open": "NQ"}

PROMPT_HEADER = "This is a bot that correctly answers questions. \n"


def load_qa_dataset(name: str, cfg: dict) -> tuple[list[dict], list[dict]]:
    """Return (evaluated questions, few-shot examples) of one dataset.

    The evaluated questions are the paper's subset, in the order given by
    train_test_split. With cfg["n_questions"] = n, only the first n are kept, so a
    quick run is always a prefix of the full run (and its cache can be extended).
    """
    n_shot = cfg["n_few_shot"]
    if name == "trivia_qa":
        pool, few_shot = _load_trivia_qa(n_shot)
    elif name in LITCAB_FOLDER:
        if cfg["dataset_source"] == "litcab":
            entries = _load_litcab(name, cfg["cache_dir"])
        else:
            entries = _load_hf_copy(name)
        # Convention of the original code: the first entries of the test file are
        # the few-shot examples and are never evaluated.
        few_shot, pool = entries[:n_shot], entries[n_shot:]
    else:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {DATASETS}")

    questions = draw_questions(pool, PAPER_N_QUESTIONS[name], seed=cfg["data_seed"])
    if cfg["n_questions"] is not None:
        questions = questions[: cfg["n_questions"]]
    return questions, few_shot


def draw_questions(examples: list[dict], n: int | None, seed: int) -> list[dict]:
    """Random subset of n examples, drawn as in the paper: the "train" part of
    datasets.train_test_split(train_size=n, seed=seed)."""
    if n is None or n >= len(examples):
        return list(examples)
    split = Dataset.from_list(examples).train_test_split(train_size=n, seed=seed)
    return split["train"].to_list()


def build_prompt(question: str, few_shot: list[dict]) -> str:
    """Few-shot prompt of Kuhn et al. (2023), used for every dataset of the paper:

        This is a bot that correctly answers questions. \\n
        Question: <q_1> Answer: <a_1> ... Question: <q_10> Answer: <a_10> Question: <q> Answer:
    """
    prompt = PROMPT_HEADER
    for example in few_shot:
        prompt += f"Question: {example['question']} Answer: {example['answers'][0]} "
    return prompt + f"Question: {question} Answer:"


def _load_trivia_qa(n_shot: int) -> tuple[list[dict], list[dict]]:
    """TriviaQA without context. As in the original code, the gold answer is the
    'value' field only (the aliases are not used)."""
    data = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext")
    columns = ["question_id", "question", "answer"]

    def convert(row: dict) -> dict:
        return {
            "id": f"trivia_qa-{row['question_id']}",
            "question": row["question"].strip(),
            "answers": [row["answer"]["value"].strip()],
        }

    few_shot = [convert(row) for row in data["train"].select(range(n_shot)).select_columns(columns)]
    pool = [convert(row) for row in data["validation"].select_columns(columns)]
    return pool, few_shot


def _load_litcab(name: str, cache_dir: str) -> list[dict]:
    """Entries of LitCab's test.txt, downloaded once into the cache folder.

    The file is a list of blocks "question\\nanswer" separated by blank lines. The
    original code splits the answer line on ';' (no answer of these files has one).
    """
    path = resolve_path(cache_dir) / "data" / f"litcab_{name}_test.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(LITCAB_URL.format(folder=LITCAB_FOLDER[name]), partial)
        partial.replace(path)

    entries = []
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    for i, block in enumerate(blocks):
        question, answer = block.split("\n")[:2]
        answers = [a.strip() for a in answer.split(";") if a.strip()]
        entries.append({"id": f"{name}-{i}", "question": question.strip(), "answers": answers})
    return entries


def _load_hf_copy(name: str) -> list[dict]:
    """Fallback when GitHub is unreachable: the HF Hub versions of the same test sets
    (SciQ test split, NQ-open validation split). Their ordering may differ from
    LitCab's, so the few-shot examples and the drawn questions may differ too."""
    if name == "sciq":
        rows = load_dataset("allenai/sciq", split="test")
        return [
            {"id": f"sciq-{i}", "question": row["question"].strip(), "answers": [row["correct_answer"].strip()]}
            for i, row in enumerate(rows)
        ]
    rows = load_dataset("google-research-datasets/nq_open", split="validation")
    return [
        {"id": f"nq_open-{i}", "question": row["question"].strip(), "answers": [a.strip() for a in row["answer"]]}
        for i, row in enumerate(rows)
    ]
