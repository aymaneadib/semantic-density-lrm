"""Semantic Density (Qiu & Miikkulainen, 2024): Sections 3.2-3.6 and Algorithm 1.

Responses are points of a semantic space where every vector has norm 1/2, so that
two responses are at distance 0 if they are equivalent, sqrt(2)/2 if unrelated and
1 if contradictory (Eq. 3). The NLI model gives the probability of each case, hence
the expected squared distance between the target y* and a reference y_i (Eq. 9):

    E||v* - v_i||^2 = p_c(y*, y_i | x) + 1/2 * p_n(y*, y_i | x).

The density at v* is then estimated with the Epanechnikov kernel without its
normalization constant (Eq. 8), K(v) = (1 - ||v||^2) 1{||v|| <= 1}, evaluated at
this expected squared distance, and with one weight per unique reference equal to
its length-normalized probability w_i = p(y_i|x)^{1/L_i} (Eq. 6 and Section 3.3):

    SD(y*|x) = sum_i w_i K(v* - v_i) / sum_i w_i,    which lies in [0, 1].

Implementation choices, taken from the paper or, where it is silent, from the
original code:
- the M references are the *unique* responses (duplicates removed beforehand),
- the target is one of them and stays in its own reference set,
- the NLI probabilities are averaged over the two directions (target as premise,
  then reference as premise),
- the token probabilities behind w_i are temperature-scaled with T = 0.1 (model.py).
"""

from __future__ import annotations

import numpy as np

from nli import CONTRADICTION, NEUTRAL, symmetrize


def expected_squared_distance(nli_probs: np.ndarray) -> np.ndarray:
    """Eq. 9: p_c + p_n / 2, for NLI probabilities of shape (..., 3)."""
    return nli_probs[..., CONTRADICTION] + 0.5 * nli_probs[..., NEUTRAL]


def epanechnikov_kernel(sq_dist: np.ndarray) -> np.ndarray:
    """Eq. 8 written with the squared distance: 1 - d^2 if d^2 <= 1, else 0.

    With NLI probabilities d^2 = p_c + p_n / 2 never exceeds 1, so the indicator
    never fires; it is kept to match the definition."""
    return np.where(sq_dist <= 1.0, 1.0 - sq_dist, 0.0)


def kernel_matrix(nli_probs: np.ndarray) -> np.ndarray:
    """(M, M) kernel values K(v_i - v_j) between all unique responses.

    The kernel is linear in the NLI probabilities, so averaging the probabilities
    first gives the same result as averaging the kernels of both directions."""
    return epanechnikov_kernel(expected_squared_distance(symmetrize(nli_probs)))


def log_weights(logprobs: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """log w_i = log p(y_i|x)^{1/L_i}: the length-normalized log-likelihood."""
    return np.asarray(logprobs, dtype=float) / np.asarray(lengths, dtype=float)


def semantic_density(nli_probs: np.ndarray, log_w: np.ndarray,
                     targets=None, references=None) -> np.ndarray:
    """SD of each target response with respect to the reference responses (Eq. 6).

    nli_probs:  (M, M, 3) NLI probabilities between the unique responses (nli.nli_matrix).
    log_w:      (M,) log-weights log p(y_i|x)^{1/L_i}; only their differences matter.
    targets, references: indices of responses, all M by default. The paper uses
        every unique response both as a target and as a reference.
    Returns one SD value per target.
    """
    m = nli_probs.shape[0]
    targets = np.arange(m) if targets is None else np.asarray(targets)
    references = np.arange(m) if references is None else np.asarray(references)

    log_w = np.asarray(log_w, dtype=float)[references]
    w = np.exp(log_w - log_w.max())  # the normalization of Eq. 6 cancels the shift
    kernel = kernel_matrix(nli_probs)[np.ix_(targets, references)]
    return kernel @ w / w.sum()
