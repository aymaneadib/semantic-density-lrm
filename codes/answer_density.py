"""(A) Semantic Density at the level of the final answer (Part 2, our proposal).

For an LRM a response is a pair (r, a): a reasoning trace r and a final answer a.
The quantity whose confidence we want is the answer, and the trace is a latent
variable:

    p(a | x) = sum_r p(a | r, x) p(r | x).

Applying the paper as is raises two problems:
1. the NLI model reads x + the whole output, but the output has thousands of
   tokens and DeBERTa reads 512: the comparison is truncated (and, with the input
   format of the paper, the second text is cut away first);
2. the weight p(r, a | x)^{1/L} is a geometric mean over L ~ 10^3 tokens, almost
   all of them in the trace: it measures how fluent the trace is, not how likely
   the answer is, and it is nearly constant across responses.

Answer-level SD keeps the estimator of the paper (Eq. 6 with the Epanechnikov
kernel of Eq. 8 and the NLI distance of Eq. 9) and changes what it is applied to:

* the semantic space holds the final answers: NLI on (x + a_i, x + a_j);
* the references are the N sampled responses, duplicated answers *included*:
  they are i.i.d. draws (r_i, a_i) ~ p(r, a | x), so a kernel density estimate
  needs no importance weight for p(r | x) (Monte-Carlo integration of the trace).
  The paper removes duplicates because diverse beam search is not a sampler and
  the weights must restore the likelihood; with sampling, keeping them is what
  makes the estimate consistent;
* each draw keeps a weight that only depends on the answer given its trace,
  w_i = p(a_i | r_i, x)^{1/L_{a_i}} (temperature-scaled as in the paper): a draw
  whose answer was hesitant given its own trace counts less.

    SD_A(a* | x) = sum_i w_i K(a*, a_i) / sum_i w_i,      i = 1..N.

With uniform weights (w_i = 1) this is the plain Monte-Carlo estimate of the
expected kernel E_{a ~ p(a|x)} K(a*, a), a soft version of the majority vote.
"""

from __future__ import annotations

import numpy as np

from semantic_density import kernel_matrix

WEIGHTINGS = ("answer", "uniform", "full")


def sample_weights(samples: list[dict], weighting: str, temperature_key: str) -> np.ndarray:
    """Log-weights of the valid samples of one question.

    "answer":  log p(a_i | r_i, x) / L_{a_i}   (our proposal)
    "uniform": 0                               (Monte-Carlo, every draw counts once)
    "full":    log p(r_i, a_i | x) / L_i       (the weight of the paper, whole output)
    """
    if weighting == "answer":
        return np.array([s["answer_logprob"][temperature_key] / s["answer_n_tokens"] for s in samples])
    if weighting == "uniform":
        return np.zeros(len(samples))
    if weighting == "full":
        return np.array([s["logprob"][temperature_key] / s["n_tokens"] for s in samples])
    raise ValueError(f"Unknown weighting {weighting!r}, expected one of {WEIGHTINGS}")


def answer_semantic_density(kernel: np.ndarray, answer_of_sample: np.ndarray,
                            log_w: np.ndarray, references=None) -> np.ndarray:
    """SD_A of every unique answer of one question.

    kernel:            (U, U) kernel values between the U unique answers
                       (answer_kernel, or embedding_density.embedding_kernel).
    answer_of_sample:  (N,) index of the unique answer of each sample.
    log_w:             (N,) log-weights of the samples (sample_weights).
    references:        indices of the samples used as references (default: all).
    Returns (U,) values in [0, 1].
    """
    answer_of_sample = np.asarray(answer_of_sample)
    references = np.arange(len(answer_of_sample)) if references is None else np.asarray(references)
    log_w = np.asarray(log_w, dtype=float)[references]
    w = np.exp(log_w - log_w.max())
    return kernel[:, answer_of_sample[references]] @ w / w.sum()


def answer_kernel(nli_probs: np.ndarray) -> np.ndarray:
    """(U, U) Epanechnikov kernel between unique answers from their NLI probabilities
    (same distance and kernel as the paper, semantic_density.kernel_matrix)."""
    return kernel_matrix(nli_probs)


def vote_share(answer_of_sample: np.ndarray, n_answers: int, references=None) -> np.ndarray:
    """Share of the samples giving each unique answer (self-consistency / majority
    vote, Wang et al., 2023): the hard-kernel, uniform-weight limit of SD_A."""
    answer_of_sample = np.asarray(answer_of_sample)
    if references is not None:
        answer_of_sample = answer_of_sample[np.asarray(references)]
    return np.bincount(answer_of_sample, minlength=n_answers) / len(answer_of_sample)
