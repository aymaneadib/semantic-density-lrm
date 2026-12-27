import numpy as np
import pytest

from baselines import (degree, length_normalized_likelihood, p_true_few_shot, p_true_prompt,
                       predictive_entropy, semantic_clusters, semantic_entropy)
from nli import CONTRADICTION, ENTAILMENT, NEUTRAL
from conftest import one_hot_nli


def neutral_matrix(m: int) -> np.ndarray:
    probs = one_hot_nli(NEUTRAL, (m, m))
    probs[np.arange(m), np.arange(m)] = one_hot_nli(ENTAILMENT)
    return probs


def test_no_contradiction_rule_follows_the_original_loop():
    probs = neutral_matrix(3)
    probs[0, 2] = one_hot_nli(CONTRADICTION)  # a single direction is enough to keep 0 and 2 apart
    # (0, 1) merge, (0, 2) do not, then (1, 2) merge: 2 joins the class of 1, which is
    # the class of 0. The original code has no transitivity check.
    np.testing.assert_array_equal(semantic_clusters(probs, "no_contradiction"), [0, 0, 0])
    np.testing.assert_array_equal(semantic_clusters(neutral_matrix(3), "no_contradiction"), [0, 0, 0])


def test_entailment_rule_needs_both_directions():
    probs = neutral_matrix(3)
    probs[0, 1] = probs[1, 0] = one_hot_nli(ENTAILMENT)
    probs[1, 2] = one_hot_nli(ENTAILMENT)  # one direction only
    np.testing.assert_array_equal(semantic_clusters(probs, "entailment"), [0, 0, 1])
    with pytest.raises(ValueError):
        semantic_clusters(probs, "unknown")


def test_semantic_entropy_extreme_clusterings():
    log_likelihoods = np.log([0.5, 0.3, 0.2])
    assert semantic_entropy(log_likelihoods, np.array([0, 0, 0])) == pytest.approx(0.0)
    assert semantic_entropy(log_likelihoods, np.array([0, 1, 2])) == pytest.approx(predictive_entropy(log_likelihoods))


def test_entropies_and_normalized_likelihood():
    logprobs, lengths = np.array([-2.0, -6.0]), np.array([2, 3])
    assert predictive_entropy(logprobs) == pytest.approx(4.0)
    np.testing.assert_allclose(length_normalized_likelihood(logprobs, lengths), [-1.0, -2.0])


def test_degree_is_the_mean_bidirectional_entailment():
    probs = one_hot_nli(ENTAILMENT, (3, 3))
    np.testing.assert_allclose(degree(probs), 1.0)
    probs[0, 1] = one_hot_nli(NEUTRAL)  # entailment 0 in one direction, 1 in the other
    np.testing.assert_allclose(degree(probs), [2.5 / 3, 2.5 / 3, 1.0])
    np.testing.assert_allclose(degree(probs, references=[1]), [0.5, 1.0, 1.0])


def test_p_true_prompt_is_the_original_template():
    prompt = p_true_prompt("Who wrote Hamlet?", ["Shakespeare", "Marlowe"], "Shakespeare")
    assert prompt == ("Question: Who wrote Hamlet? \n Here are some ideas that were brainstormed: Shakespeare\n"
                      " Marlowe\n Possible answer: Shakespeare\n Is the possible answer:\n (A) True\n"
                      " (B) False\n The possible answer is:")
    block = p_true_few_shot([("Q?", ["a"], "a", True), ("Q2?", ["b"], "b", False)])
    assert block == (p_true_prompt("Q?", ["a"], "a") + " True\n" + p_true_prompt("Q2?", ["b"], "b") + " False\n")
