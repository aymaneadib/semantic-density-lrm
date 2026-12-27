import numpy as np
import pandas as pd
import pytest

from correctness import correct_labels, rouge_l
from metrics import aupr, auroc, bootstrap_ci, evaluation_table, paired_t_test
from paper_results import AUPR, AUROC, compare_with_paper


def test_paper_values_and_comparison():
    assert AUROC.keys() == AUPR.keys() and all(len(v) == 7 for v in [*AUROC.values(), *AUPR.values()])
    ours = pd.DataFrame({"dataset": ["sciq", "sciq"], "model": ["llama3-8b", "debug-smollm2"],
                         "method": ["sd", "sd"], "auroc": [0.80, 0.60]})
    comparison = compare_with_paper(ours)
    assert comparison.loc[0, "paper"] == 0.780  # Table 1, Llama-3-8B, SciQ
    assert comparison.loc[0, "difference"] == pytest.approx(0.02)
    assert np.isnan(comparison.loc[1, "paper"])  # a model the paper does not evaluate


def test_rouge_l():
    assert rouge_l("Paris", ["paris"]) == 1.0
    assert rouge_l("Sinclair Lewis", ["Lewis"]) == pytest.approx(2 / 3)  # precision 1/2, recall 1
    assert rouge_l("London", ["Paris", "London"]) == 1.0
    assert rouge_l("", ["Paris"]) == 0.0


def test_threshold_is_strict_and_one_means_exact():
    np.testing.assert_array_equal(correct_labels([0.29, 0.3, 0.31], 0.3), [0, 0, 1])
    np.testing.assert_array_equal(correct_labels([0.99, 1.0], 1.0), [0, 1])


def test_auroc_and_aupr():
    correct = np.array([0, 0, 1, 1])
    assert auroc([0.1, 0.2, 0.8, 0.9], correct) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], correct) == 0.0
    assert aupr([0.1, 0.2, 0.8, 0.9], correct) == 1.0
    assert np.isnan(auroc([0.1, 0.2], [1, 1]))


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    correct = rng.integers(0, 2, size=400)
    confidence = correct + rng.normal(size=400)
    low, high = bootstrap_ci(auroc, confidence, correct, groups=np.repeat(np.arange(100), 4), n_boot=200)
    assert low < auroc(confidence, correct) < high


def test_evaluation_table_and_paired_t_test():
    scores = pd.DataFrame({"question_id": ["a", "a", "b", "b"], "correct": [1, 0, 1, 0],
                           "sd": [0.9, 0.1, 0.8, 0.3], "se": [0.5, 0.5, 0.2, 0.2]})
    table = evaluation_table(scores, ["sd", "se", "missing"])
    assert table["method"].tolist() == ["sd", "se"]
    assert table.loc[0, "auroc"] == 1.0 and table.loc[1, "auroc"] == 0.5

    runs = pd.DataFrame({
        "model": ["m1"] * 4 + ["m2"] * 4,
        "dataset": ["d1", "d1", "d2", "d2"] * 2,
        "method": ["sd", "se"] * 4,
        "auroc": [0.80, 0.60, 0.75, 0.62, 0.82, 0.59, 0.70, 0.61],
    })
    tests = paired_t_test(runs)
    assert tests["method"].tolist() == ["se"] and tests.loc[0, "n_pairs"] == 4
    assert tests.loc[0, "mean_auroc_gain"] == pytest.approx(0.1625)
