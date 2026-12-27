"""Uncertainty / confidence methods compared with Semantic Density (Section 4.1).

    SE      semantic entropy (Kuhn et al., 2023)               prompt-wise
    PE      predictive entropy (Kadavath et al., 2022)         prompt-wise
    NE      length-normalized entropy (Malinin & Gales, 2021)  prompt-wise
    NL      length-normalized likelihood (Murray & Chiang, 2018)
    Deg     degree (Lin et al., 2023)
    P(True) self-evaluation (Kadavath et al., 2022); only the prompt is built here,
            the probability is computed with the LLM in pipeline.py.

Sign convention: functions named *_entropy return an entropy (higher = less
confident); the other ones return a confidence. Entropies are negated once, when
the score table is built (pipeline.py), so that every score reads "higher = more
confident". Likelihood-based methods use the model's own probabilities (T = 1),
following "the original implementation and parametric setup" of Kuhn et al.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from nli import CONTRADICTION, ENTAILMENT, symmetrize


def length_normalized_likelihood(logprobs: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """NL: log p(y|x) / L for each response."""
    return np.asarray(logprobs, dtype=float) / np.asarray(lengths, dtype=float)


def predictive_entropy(log_likelihoods: np.ndarray) -> float:
    """Monte-Carlo estimate of the predictive entropy, -1/M sum_i log p(y_i|x)
    (implementation of Kuhn et al.).

    PE is computed with log p(y_i|x), NE with the length-normalized log p(y_i|x) / L_i.
    """
    return -float(np.mean(log_likelihoods))


def semantic_clusters(nli_probs: np.ndarray, rule: str = "no_contradiction") -> np.ndarray:
    """Group the responses into semantic equivalence classes.

    rule="no_contradiction": two responses are merged unless the NLI model predicts
        a contradiction in one of the two directions. This is what the original code
        of Kuhn et al. does, hence what the paper uses for SE.
    rule="entailment": entailment in both directions, as written in Kuhn et al.'s paper.

    Decisions use the argmax label of each direction. As in the original code, the
    pairs (i, j) with i < j are visited in order and j joins the current class of i.
    Returns class ids 0..K-1, numbered by first appearance.
    """
    labels = nli_probs.argmax(axis=-1)
    if rule == "no_contradiction":
        same = (labels != CONTRADICTION) & (labels.T != CONTRADICTION)
    elif rule == "entailment":
        same = (labels == ENTAILMENT) & (labels.T == ENTAILMENT)
    else:
        raise ValueError(f"Unknown clustering rule {rule!r}")

    ids = list(range(len(labels)))
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if same[i, j]:
                ids[j] = ids[i]
    renumber: dict[int, int] = {}
    return np.array([renumber.setdefault(c, len(renumber)) for c in ids])


def semantic_entropy(log_likelihoods: np.ndarray, cluster_ids: np.ndarray) -> float:
    """SE as implemented by Kuhn et al.: the Monte-Carlo estimate over the K classes

        SE(x) = -1/K sum_C log p(C|x),   with p(C|x) = sum_{y in C} p(y|x),

    computed with length-normalized likelihoods log p(y|x) / L, as in their code.
    (Their code also subtracts a constant 5 from every log p(C|x): it changes no
    ranking, so it is left out.)
    """
    log_likelihoods = np.asarray(log_likelihoods, dtype=float)
    log_p_class = [logsumexp(log_likelihoods[cluster_ids == c]) for c in np.unique(cluster_ids)]
    return -float(np.mean(log_p_class))


def degree(nli_probs: np.ndarray, targets=None, references=None) -> np.ndarray:
    """Deg: "the entailment probability (averaged bidirectionally) is used as the
    similarity between two responses, which is then used as the diagonal element in
    the degree matrix" (Appendix A.1). The confidence of a target is its degree
    divided by the number of references, i.e. its mean similarity to the references
    (itself included, as in the original code), in [0, 1]."""
    m = nli_probs.shape[0]
    targets = np.arange(m) if targets is None else np.asarray(targets)
    references = np.arange(m) if references is None else np.asarray(references)
    similarity = symmetrize(nli_probs)[..., ENTAILMENT]
    return similarity[np.ix_(targets, references)].mean(axis=1)


# Prompt of the original code, after Kadavath et al. (2022).
P_TRUE_TEMPLATE = (
    "Question: {question} \n Here are some ideas that were brainstormed:{ideas}\n"
    " Possible answer:{answer}\n Is the possible answer:\n (A) True\n (B) False\n"
    " The possible answer is:"
)


def p_true_prompt(question: str, ideas: list[str], answer: str) -> str:
    """P(True) question about one possible answer. The confidence is the probability
    of the continuation " True" after this prompt (and the few-shot block)."""
    return P_TRUE_TEMPLATE.format(
        question=question,
        ideas="\n".join(" " + idea for idea in ideas),
        answer=" " + answer,
    )


def p_true_few_shot(examples: list[tuple[str, list[str], str, bool]]) -> str:
    """Few-shot block from (question, ideas, answer, is_correct) examples, each
    followed by its true label " True" or " False"."""
    return "".join(
        p_true_prompt(question, ideas, answer) + (" True" if correct else " False") + "\n"
        for question, ideas, answer, correct in examples
    )
