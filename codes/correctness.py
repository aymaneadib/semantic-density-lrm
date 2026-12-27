"""Correctness labels of the responses (Section 4.1 and Appendix A.1).

Following Kuhn et al. (2023), a response is correct if its ROUGE-L with one of the
gold answers is larger than 0.3. ROUGE-L is the F-measure of the rouge-score
package with its default tokenization (lowercase, alphanumeric tokens, no
stemming), as with the `evaluate` "rouge" metric of the original code.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rouge_score import rouge_scorer

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def rouge_l(response: str, answers: list[str]) -> float:
    """Best ROUGE-L F-measure between a response and the gold answers."""
    return _best_rouge_l(response, tuple(answers))


@lru_cache(maxsize=None)
def _best_rouge_l(response: str, answers: tuple[str, ...]) -> float:
    # Cached: the sensitivity studies rebuild the score table many times.
    return max((_scorer.score(answer, response)["rougeL"].fmeasure for answer in answers), default=0.0)


def correct_labels(rouge: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """1 if correct, 0 otherwise: ROUGE-L > threshold.

    ROUGE-L never exceeds 1, so a threshold of 1 (last point of Figure A1) is read
    as ROUGE-L == 1, i.e. an exact match after tokenization.
    """
    rouge = np.asarray(rouge, dtype=float)
    hits = rouge >= 1.0 if threshold >= 1.0 else rouge > threshold
    return hits.astype(int)
