import numpy as np

from nli import CONTRADICTION, ENTAILMENT, NEUTRAL
from semantic_density import (epanechnikov_kernel, expected_squared_distance, log_weights,
                              semantic_density)
from conftest import one_hot_nli, random_nli


def test_kernel_of_the_three_extreme_cases():
    # Section 3.4: kernel 1, 1/2 and 0 for equivalent, unrelated and contradictory responses.
    probs = np.eye(3)[[ENTAILMENT, NEUTRAL, CONTRADICTION]]
    np.testing.assert_allclose(epanechnikov_kernel(expected_squared_distance(probs)), [1.0, 0.5, 0.0])


def test_same_values_as_a_literal_transcription_of_algorithm_1():
    # Loop of Algorithm 1 with both NLI directions, written as in the original code.
    rng = np.random.default_rng(0)
    m = 6
    probs = random_nli(m, rng)
    logprobs = -rng.uniform(0.5, 5.0, size=m)
    lengths = rng.integers(1, 6, size=m)
    expected = []
    for t in range(m):
        density = weight_sum = 0.0
        for i in range(m):
            weight = np.exp(logprobs[i] / lengths[i])
            forward = probs[t, i, CONTRADICTION] + 0.5 * probs[t, i, NEUTRAL]
            reverse = probs[i, t, CONTRADICTION] + 0.5 * probs[i, t, NEUTRAL]
            density += 0.5 * (1.0 - forward) * weight + 0.5 * (1.0 - reverse) * weight
            weight_sum += weight
        expected.append(density / weight_sum)
    np.testing.assert_allclose(semantic_density(probs, log_weights(logprobs, lengths)), expected)


def test_density_is_one_when_everything_agrees_and_bounded():
    m = 4
    np.testing.assert_allclose(semantic_density(one_hot_nli(ENTAILMENT, (m, m)), np.zeros(m)), 1.0)

    # Every other response contradicts the target: only its own term remains.
    contradict = one_hot_nli(CONTRADICTION, (m, m))
    contradict[np.arange(m), np.arange(m)] = one_hot_nli(ENTAILMENT)
    np.testing.assert_allclose(semantic_density(contradict, np.zeros(m)), 1.0 / m)

    rng = np.random.default_rng(1)
    sd = semantic_density(random_nli(8, rng), rng.normal(size=8))
    assert np.all((sd >= 0.0) & (sd <= 1.0))


def test_only_relative_weights_matter():
    rng = np.random.default_rng(2)
    probs, log_w = random_nli(5, rng), rng.normal(size=5)
    np.testing.assert_allclose(semantic_density(probs, log_w), semantic_density(probs, log_w + 123.0))


def test_likely_references_dominate_the_density():
    # Target 0 agrees with response 1 and contradicts response 2.
    probs = one_hot_nli(NEUTRAL, (3, 3))
    probs[np.arange(3), np.arange(3)] = one_hot_nli(ENTAILMENT)
    probs[0, 1] = probs[1, 0] = one_hot_nli(ENTAILMENT)
    probs[0, 2] = probs[2, 0] = one_hot_nli(CONTRADICTION)
    likely_1 = semantic_density(probs, np.log([1e-3, 1.0, 1e-3]), targets=[0])[0]
    likely_2 = semantic_density(probs, np.log([1e-3, 1e-3, 1.0]), targets=[0])[0]
    assert likely_1 > 0.99 and likely_2 < 0.01


def test_subset_of_references():
    rng = np.random.default_rng(3)
    probs, log_w = random_nli(6, rng), rng.normal(size=6)
    refs = [0, 2, 3]
    alone = semantic_density(probs[np.ix_(refs, refs)], log_w[refs])
    np.testing.assert_allclose(semantic_density(probs, log_w, targets=refs, references=refs), alone)
    assert semantic_density(probs, log_w, references=[4]).shape == (6,)
