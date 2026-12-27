"""(B) Semantic Density with an explicit embedding space (Part 2, variant).

The paper never builds its semantic space: it only estimates distances with an NLI
model. Here the space is explicit: unit-norm sentence embeddings e_i of x + a_i
(mean-pooled all-mpnet-base-v2). The paper's space puts every response at norm 1/2,
so that equivalent / unrelated / contradictory responses are at squared distance
0 / 1/2 / 1. Rescaling the embeddings to norm 1/2 gives the same geometry:

    ||e*/2 - e_i/2||^2 = (1 - cos(e*, e_i)) / 2   in [0, 1],

cos = 1 -> 0 (same meaning), cos = 0 -> 1/2 (unrelated), cos = -1 -> 1. The same
Epanechnikov kernel is used, with a bandwidth h because embeddings of short
answers to the same question are rarely far apart:

    K(e*, e_i) = max(0, 1 - d^2 / h^2).

It costs U embeddings instead of U^2 NLI calls. Its known limit: embeddings measure
topical similarity, not contradiction ("12 apples" and "13 apples" are close).
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

_loaded: dict = {}


@torch.no_grad()
def embed_texts(texts: list[str], model_name: str, device: str = "cpu", batch_size: int = 64) -> np.ndarray:
    """(n, dim) unit-norm embeddings: mean of the token states, as sentence-transformers
    does for all-mpnet-base-v2 (done here with transformers alone)."""
    if model_name not in _loaded:
        _loaded.clear()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        _loaded[model_name] = (tokenizer, AutoModel.from_pretrained(model_name).to(device).eval())
    tokenizer, model = _loaded[model_name]

    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=384, return_tensors="pt").to(device)
        states = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean = (states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        chunks.append(torch.nn.functional.normalize(mean, dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def embedding_sq_distances(embeddings: np.ndarray) -> np.ndarray:
    """(n, n) squared distances (1 - cos) / 2 between unit-norm embeddings."""
    cosine = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    return (1.0 - cosine) / 2.0


def embedding_kernel(embeddings: np.ndarray, bandwidth: float = 1.0) -> np.ndarray:
    """(n, n) Epanechnikov kernel max(0, 1 - d^2 / h^2) between the embeddings."""
    scaled = embedding_sq_distances(embeddings) / bandwidth ** 2
    return np.where(scaled <= 1.0, 1.0 - scaled, 0.0)
