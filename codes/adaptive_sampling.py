"""(C) Adaptive number of reference responses (Part 2, our proposal).

Each LRM response costs thousands of tokens, so sampling N = 10 of them for every
question is expensive. SD is a weighted mean of kernel values in [0, 1]: once the
references agree, more of them barely move it. The references are therefore drawn
one at a time, and sampling stops as soon as the SD of the target has been stable
for `patience` consecutive steps:

    stop at the first m >= min_refs with |SD_k - SD_{k-1}| < tol for k = m-patience+1..m.

Easy questions (every draw gives the same answer) stop after a few draws; the
budget goes to the questions whose answers disagree, where it is needed.

The study is simulated on the cached responses, taken in sampling order. The
target is the answer of the first response (the one a user would receive).
"""

from __future__ import annotations

import numpy as np

from answer_density import answer_semantic_density


def sd_trajectory(kernel: np.ndarray, answer_of_sample: np.ndarray, log_w: np.ndarray,
                  target: int) -> np.ndarray:
    """SD_A of answer `target` with the first m samples as references, m = 1..N."""
    n = len(answer_of_sample)
    return np.array([
        answer_semantic_density(kernel, answer_of_sample, log_w, references=np.arange(m))[target]
        for m in range(1, n + 1)
    ])


def stopping_point(trajectory: np.ndarray, tol: float, patience: int = 2, min_refs: int = 2) -> int:
    """Number of references used by the stopping rule (N if it never fires)."""
    stable = 0
    for m in range(2, len(trajectory) + 1):
        stable = stable + 1 if abs(trajectory[m - 1] - trajectory[m - 2]) < tol else 0
        if m >= min_refs and stable >= patience:
            return m
    return len(trajectory)


def adaptive_density(kernel: np.ndarray, answer_of_sample: np.ndarray, log_w: np.ndarray,
                     target: int, tol: float, patience: int = 2, min_refs: int = 2) -> tuple[float, int]:
    """(SD_A of the target when sampling stops, number of references used)."""
    trajectory = sd_trajectory(kernel, answer_of_sample, log_w, target)
    m = stopping_point(trajectory, tol, patience, min_refs)
    return float(trajectory[m - 1]), m
