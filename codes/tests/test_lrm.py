import numpy as np
import pandas as pd
import pytest

from adaptive_sampling import adaptive_density, sd_trajectory, stopping_point
from answer_density import answer_kernel, answer_semantic_density, sample_weights, vote_share
from conftest import one_hot_nli, random_nli
from embedding_density import embedding_kernel, embedding_sq_distances
from lrm_data import load_lrm_dataset
from lrm_pipeline import compute_lrm_scores, evaluate_lrm, unique_answers
from lrm_studies import paired_differences, rouge_thresholds
from nli import CONTRADICTION, ENTAILMENT
from reasoning import (answer_key, extract_final_answer, find_boxed, gsm8k_correct, parse_number,
                       split_reasoning)

CFG = {"weight_temperature": 0.1, "se_clustering": "no_contradiction", "rouge_threshold": 0.3,
       "embedding_bandwidth": 0.5}


# --------------------------------------------------------------------------- #
# reasoning.py
# --------------------------------------------------------------------------- #

def test_split_reasoning():
    assert split_reasoning("Let me think.\n</think>\n\nSo \\boxed{4}.") == ("Let me think.", "So \\boxed{4}.", True)
    assert split_reasoning("<think>\nstill thinking") == ("still thinking", "", False)


def test_boxed_with_nested_braces_and_truncation():
    text = "x = \\boxed{\\frac{1}{2}} done"
    start, end = find_boxed(text)
    assert text[start:end] == "\\frac{1}{2}"
    assert find_boxed("\\boxed{12") is None


def test_extract_final_answer_only_after_the_trace():
    text = "maybe \\boxed{5}? no.</think>The total is $\\boxed{1,200}$."
    answer, (start, end) = extract_final_answer(text, "gsm8k")
    assert answer == "1,200" and text[start:end] == "1,200"
    assert extract_final_answer("no closing tag \\boxed{3}", "gsm8k") == ("", None)
    # Without a box: last number for GSM8K, first line for QA
    assert extract_final_answer("</think>So she pays 18 dollars.", "gsm8k")[0] == "18"
    assert extract_final_answer("</think>\n\nParis\nIt is the capital.", "trivia_qa")[0] == "Paris"
    assert extract_final_answer("</think>\\boxed{\\text{Paris}}", "trivia_qa")[0] == "Paris"


def test_answer_keys_and_numeric_correctness():
    assert answer_key("1,200.0", "gsm8k") == answer_key("1200", "gsm8k") == "1200"
    assert answer_key("The Beatles!", "trivia_qa") == "beatles"
    assert parse_number("$3/4") == 0.75
    assert gsm8k_correct("18.00", "18") and not gsm8k_correct("17", "18") and not gsm8k_correct("", "18")


def test_math_expressions_are_not_read_as_their_last_number():
    assert not gsm8k_correct("\\frac{3}{4}", "4") and not gsm8k_correct("2\\sqrt{3}", "3")
    assert answer_key("\\frac{3}{4}", "math5") != answer_key("4", "math5")
    assert answer_key("1{,}200", "math5") == "1200"
    assert extract_final_answer("</think>So the total is 18.", "math5")[0] == "18"


# --------------------------------------------------------------------------- #
# answer_density.py, embedding_density.py, adaptive_sampling.py
# --------------------------------------------------------------------------- #

def two_answer_kernel():
    """Two unique answers that contradict each other: K = 1 on the diagonal, 0 off it."""
    probs = one_hot_nli(ENTAILMENT, (2, 2))
    probs[0, 1] = probs[1, 0] = one_hot_nli(CONTRADICTION)
    return answer_kernel(probs)


def test_uniform_answer_density_is_the_vote_share_with_a_hard_kernel():
    of_sample = np.array([0, 0, 1, 0])
    sd = answer_semantic_density(two_answer_kernel(), of_sample, np.zeros(4))
    np.testing.assert_allclose(sd, [0.75, 0.25])
    np.testing.assert_allclose(vote_share(of_sample, 2), [0.75, 0.25])


def test_answer_weights_reweight_the_draws():
    of_sample = np.array([0, 1])
    log_w = np.log([3.0, 1.0])
    np.testing.assert_allclose(answer_semantic_density(two_answer_kernel(), of_sample, log_w), [0.75, 0.25])
    # Only the first sample as reference
    np.testing.assert_allclose(answer_semantic_density(two_answer_kernel(), of_sample, log_w, [0]), [1.0, 0.0])


def test_sample_weights():
    samples = [{"answer_logprob": {"0.1": -2.0}, "answer_n_tokens": 2, "logprob": {"0.1": -30.0}, "n_tokens": 300}]
    assert sample_weights(samples, "answer", "0.1")[0] == -1.0
    assert sample_weights(samples, "full", "0.1")[0] == -0.1
    assert sample_weights(samples, "uniform", "0.1")[0] == 0.0
    with pytest.raises(ValueError):
        sample_weights(samples, "other", "0.1")


def test_embedding_geometry_matches_the_paper():
    e = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    np.testing.assert_allclose(embedding_sq_distances(e)[0], [0.0, 0.5, 1.0])  # same, unrelated, opposite
    np.testing.assert_allclose(embedding_kernel(e, bandwidth=1.0)[0], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(embedding_kernel(e, bandwidth=0.5)[0], [1.0, 0.0, 0.0])


def test_adaptive_stopping():
    assert stopping_point(np.array([1.0, 1.0, 1.0, 0.5, 0.5]), tol=0.01, patience=2) == 3
    assert stopping_point(np.array([1.0, 0.5, 1.0, 0.5]), tol=0.01, patience=2) == 4  # never stable
    of_sample = np.array([0, 0, 0, 0, 1, 1])
    trajectory = sd_trajectory(two_answer_kernel(), of_sample, np.zeros(6), target=0)
    np.testing.assert_allclose(trajectory, [1, 1, 1, 1, 0.8, 4 / 6])
    assert adaptive_density(two_answer_kernel(), of_sample, np.zeros(6), 0, tol=0.01) == (1.0, 3)


# --------------------------------------------------------------------------- #
# lrm_pipeline.py
# --------------------------------------------------------------------------- #

def fake_sample(answer: str, valid: bool = True, logprob: float = -50.0, answer_logprob: float = -1.0) -> dict:
    sample = {"text": f"trace</think>\\boxed{{{answer}}}", "n_tokens": 100, "finished": valid, "valid": valid,
              "answer": answer if valid else "", "key": answer_key(answer, "gsm8k") if valid else "",
              "logprob": {"0.1": logprob, "1": logprob}, "trace_n_tokens": 90, "n_wait": 0}
    if valid:
        sample.update(answer_n_tokens=1, answer_logprob={"0.1": answer_logprob, "1": answer_logprob})
    return sample


def fake_record(qid: str, answers: list[str], gold: str) -> dict:
    samples = [fake_sample(a) for a in answers] + [fake_sample("", valid=False)]
    return {"id": qid, "dataset": "gsm8k", "model": "fake", "question": "Q?", "answers": [gold], "samples": samples}


def test_unique_answers_skip_invalid_samples_and_merge_keys():
    record = fake_record("q", ["12", "12.0", "13"], "12")
    texts, of_sample = unique_answers(record)
    assert texts == ["12", "13"] and of_sample.tolist() == [0, 0, 1]


def test_lrm_scores_and_evaluation():
    rng = np.random.default_rng(0)
    records = [fake_record("a", ["12", "12", "13"], "12"), fake_record("b", ["7", "8", "9"], "8")]
    nli = {r["id"]: random_nli(len(unique_answers(r)[0]), rng) for r in records}
    nli_outputs = {r["id"]: random_nli(3, rng) for r in records}
    embeddings = {r["id"]: np.eye(len(unique_answers(r)[0])) for r in records}
    scores = compute_lrm_scores(CFG, records, nli, nli_outputs, embeddings, nli_outputs_end=nli_outputs)
    np.testing.assert_allclose(scores["sd_output_end"], scores["sd_output"])  # same NLI, same score

    assert len(scores) == 2 + 3
    assert scores["correct"].tolist() == [1, 0, 0, 1, 0]
    assert scores["n_votes"].tolist() == [2, 1, 1, 1, 1]
    assert scores["is_first"].sum() == 2
    np.testing.assert_allclose(scores["vote"], [2 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3])
    for column in ("sd_answer", "sd_uniform", "sd_output", "sd_embedding", "deg"):
        assert scores[column].between(0, 1).all()
    table = evaluate_lrm(scores, ["sd_answer", "vote"])
    assert set(table["method"]) == {"sd_answer", "vote"} and table["n"].tolist() == [5, 5]


def test_sciq_questions_leave_out_the_few_shot_examples_of_part_1(tmp_path):
    (tmp_path / "data").mkdir()
    blocks = [f"question {i}?\nanswer {i}" for i in range(30)]
    (tmp_path / "data" / "litcab_sciq_test.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    cfg = {"n_few_shot": 10, "dataset_source": "litcab", "cache_dir": str(tmp_path),
           "data_seed": 10, "n_questions": None}
    questions = load_lrm_dataset("sciq", cfg)
    assert sorted(q["id"] for q in questions) == sorted(f"sciq-{i}" for i in range(10, 30))
    assert load_lrm_dataset("sciq", {**cfg, "n_questions": 5}) == questions[:5]


def test_threshold_study_and_paired_differences():
    scores = pd.DataFrame({"question_id": [1, 2, 3, 4], "dataset": "d", "model": "m", "is_first": True,
                           "correct": [1, 1, 0, 0], "rouge_l": [1.0, 0.4, 0.2, 0.0],
                           "sd_answer": [0.9, 0.8, 0.2, 0.1],
                           "vote": [0.1, 0.2, 0.8, 0.9]})
    table = rouge_thresholds(scores, thresholds=(0.1, 0.5), methods=["sd_answer"])
    assert list(table["accuracy"]) == [0.75, 0.25]
    gap = paired_differences(scores, methods=["sd_answer", "vote"], n_boot=50)
    assert list(gap["method"]) == ["vote"] and gap["difference"][0] == 1.0
