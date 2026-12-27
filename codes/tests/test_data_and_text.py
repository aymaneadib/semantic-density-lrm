import numpy as np

from config import load_config
from data import _load_litcab, build_prompt, draw_questions, load_qa_dataset
from model import clean_answer, temperature_key

STOP_STRINGS = load_config("configs/reimplementation/llama3_8b.yaml")["stop_strings"]


def test_prompt_of_kuhn_et_al():
    shots = [{"question": "Q1?", "answers": ["A1"]}, {"question": "Q2?", "answers": ["A2", "alias"]}]
    assert build_prompt("Q?", shots) == ("This is a bot that correctly answers questions. \n"
                                          "Question: Q1? Answer: A1 Question: Q2? Answer: A2 Question: Q? Answer:")


def test_questions_are_drawn_like_train_test_split():
    examples = [{"id": str(i), "question": f"q{i}", "answers": ["a"]} for i in range(50)]
    drawn = draw_questions(examples, 7, seed=10)
    # HF keeps the end of a seeded permutation as the "train" part.
    tail = np.random.default_rng(10).permutation(50)[50 - 7:]
    assert [e["id"] for e in drawn] == [str(i) for i in tail]
    assert draw_questions(examples, None, seed=10) == examples


def write_litcab_file(root, n):
    folder = root / "data"
    folder.mkdir()
    blocks = [f"question {i}?\nanswer {i}" for i in range(n)]
    (folder / "litcab_sciq_test.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def test_litcab_files(tmp_path):
    write_litcab_file(tmp_path, 3)
    entries = _load_litcab("sciq", str(tmp_path))
    assert entries[1] == {"id": "sciq-1", "question": "question 1?", "answers": ["answer 1"]}
    assert len(entries) == 3


def test_few_shot_entries_are_never_evaluated(tmp_path):
    write_litcab_file(tmp_path, 30)
    cfg = {"n_few_shot": 10, "dataset_source": "litcab", "cache_dir": str(tmp_path),
           "data_seed": 10, "n_questions": 5}
    questions, few_shot = load_qa_dataset("sciq", cfg)
    assert [e["question"] for e in few_shot] == [f"question {i}?" for i in range(10)]
    # SciQ: every remaining question in file order, here capped at 5
    assert [e["question"] for e in questions] == [f"question {i}?" for i in range(10, 15)]


def test_answers_are_trimmed_like_the_original_code():
    assert clean_answer(" Paris. Question: What is", STOP_STRINGS) == "Paris"
    assert clean_answer(" Sinclair Lewis Question: Who", STOP_STRINGS) == "Sinclair Lewis"
    assert clean_answer(" 1945\nQuestion", STOP_STRINGS) == "1945"
    assert clean_answer(" Answer: yes", STOP_STRINGS) == ""
    assert clean_answer(" St. Louis", STOP_STRINGS) == "St"  # known side effect of cutting at '.'


def test_temperature_keys():
    assert [temperature_key(t) for t in (0.1, 1, 1.0, 0.25, 2)] == ["0.1", "1", "1", "0.25", "2"]
