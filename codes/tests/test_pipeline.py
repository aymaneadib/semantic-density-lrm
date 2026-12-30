"""Score table and studies on hand-made records (no model is loaded)."""

import numpy as np
import pytest

import sensitivity
from config import load_config
from nli import CONTRADICTION, ENTAILMENT
from pipeline import METHODS, _generation_settings, compute_scores, evaluate, select_targets
from tables import parameter_table
from conftest import one_hot_nli

CFG = load_config("configs/reimplementation/debug_tiny.yaml")


def response(text, logprob, n_tokens):
    return {"text": text, "n_tokens": n_tokens, "logprob": {"1": logprob, "0.1": 3 * logprob}}


def record(qid, cleaned, responses, answers):
    return {"id": qid, "dataset": "toy", "model": "toy", "question": "q?", "answers": answers,
            "generations": cleaned, "cleaned": cleaned, "responses": responses}


@pytest.fixture
def toy_run():
    records = [
        record("q1", ["Paris", "Paris", "Lyon", ""],
               [response("Paris", -0.5, 1), response("Lyon", -2.0, 1)], ["Paris"]),
        record("q2", ["Rome", "Milan", "Rome"],
               [response("Rome", -1.0, 1), response("Milan", -1.5, 2)], ["Milan"]),
    ]
    contradict = one_hot_nli(CONTRADICTION, (2, 2))
    contradict[[0, 1], [0, 1]] = one_hot_nli(ENTAILMENT)
    nli = {"q1": one_hot_nli(ENTAILMENT, (2, 2)), "q2": contradict}
    p_true = {"q1": [0.9, 0.2], "q2": [0.4, 0.6]}
    return records, nli, p_true


def test_score_table(toy_run):
    records, nli, p_true = toy_run
    scores = compute_scores(CFG, records, nli, p_true)
    assert len(scores) == 6  # one row per non-empty generation
    assert scores.loc[scores["question_id"] == "q1", "correct"].tolist() == [1, 1, 0]
    assert len(select_targets(scores, "unique")) == 4
    assert len(select_targets(scores, 0)) == 2
    # prompt-wise methods give the same score to every response of a question
    assert (scores.groupby("question_id")[["se", "pe", "ne"]].nunique() == 1).all().all()
    # q1: both responses agree, so SD = 1; q2: they contradict each other, so SD < 1
    assert np.allclose(scores.loc[scores["question_id"] == "q1", "sd"], 1.0)
    assert (scores.loc[scores["question_id"] == "q2", "sd"] < 1.0).all()

    table = evaluate(scores, METHODS)
    assert table["method"].tolist() == METHODS
    assert table["n"].eq(4).all() and table["accuracy"].eq(0.5).all()


def test_all_references_give_the_main_results(toy_run):
    records, nli, _ = toy_run
    methods = ["sd", "se", "deg", "ne", "pe"]
    main = evaluate(compute_scores(CFG, records, nli), methods).set_index("method")
    study = sensitivity.number_of_references(CFG, records, nli, m_values=[1, 4], methods=methods)
    full = study[study["m"] == 4].set_index("method")
    np.testing.assert_allclose(full.loc[methods, "auroc"], main.loc[methods, "auroc"])
    assert study["auroc_std"].eq(0).all()
    wide = parameter_table(study, "m")
    assert list(wide.index) == [1, 4] and list(wide.columns) == methods

    # drawing every generation at random also gives back the main results
    drawn = sensitivity.number_of_references(CFG, records, nli, m_values=[4], methods=methods,
                                             strategy="random", n_repeats=3).set_index("method")
    np.testing.assert_allclose(drawn.loc[methods, "auroc"], main.loc[methods, "auroc"])
    np.testing.assert_allclose(drawn["auroc_std"], 0.0, atol=1e-12)


def test_references_among_generations(toy_run):
    q1 = toy_run[0][0]
    np.testing.assert_array_equal(sensitivity.references_among(q1, range(2)), [0])
    np.testing.assert_array_equal(sensitivity.references_among(q1, range(4)), [0, 1])
    assert len(sensitivity.references_among(q1, [3])) == 0  # empty output only


def test_8bit_generations_are_not_mixed_with_16bit_ones():
    assert "load_in_8bit" not in _generation_settings(CFG)
    assert _generation_settings({**CFG, "load_in_8bit": True})["load_in_8bit"] is True
