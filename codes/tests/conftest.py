"""Shared helpers of the tests (run them with `python -m pytest codes/tests`)."""

import sys
from pathlib import Path

import numpy as np

# The modules of codes/ import each other by their file names (from config import ...).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def one_hot_nli(label: int, shape: tuple = ()) -> np.ndarray:
    """NLI probabilities putting all the mass on one class."""
    probs = np.zeros(shape + (3,))
    probs[..., label] = 1.0
    return probs


def random_nli(m: int, rng: np.random.Generator) -> np.ndarray:
    """(m, m, 3) random NLI probabilities (each entry sums to 1)."""
    return rng.dirichlet(np.ones(3), size=(m, m))
