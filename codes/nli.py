"""NLI model comparing two responses to the same question (Section 3.5).

For a premise y_a and a hypothesis y_b the model returns the probabilities of
contradiction, neutral and entailment. Each response is prefixed by its question,
so that the relation is judged "given context x":

    premise = x + " " + y_a,    hypothesis = x + " " + y_b.

The paper uses microsoft/deberta-large-mnli. Other NLI models order their labels
differently, so the columns are always reordered to (contradiction, neutral, entailment).

The input format matters (see encode_pairs): as in the original code, the two texts
are joined into "premise [SEP] hypothesis". For deberta-large-mnli this differs from
the pair template of transformers >= 5 ("[SEP] [SEP]" between the texts), and the
two formats disagree on about 4% of the predicted labels.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Column order of every NLI array of the project.
CONTRADICTION, NEUTRAL, ENTAILMENT = 0, 1, 2

# One NLI model in memory at a time.
_loaded: dict = {}


def load_nli(model_name: str, device: str = "cuda", batch_size: int = 64) -> "NLIModel":
    """Return an NLIModel, loading it only if another model is in memory."""
    key = (model_name, device)
    if key not in _loaded:
        _loaded.clear()
        _loaded[key] = NLIModel(model_name, device, batch_size)
    _loaded[key].batch_size = batch_size
    return _loaded[key]


class NLIModel:
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 64):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.columns = _label_columns(self.model.config.id2label)

    @torch.no_grad()
    def predict(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """(N, 3) float32 array of (p_contradiction, p_neutral, p_entailment)."""
        probs = []
        for start in range(0, len(premises), self.batch_size):
            end = start + self.batch_size
            batch = encode_pairs(self.tokenizer, premises[start:end], hypotheses[start:end]).to(self.device)
            logits = self.model(**batch).logits.float()
            probs.append(torch.softmax(logits, dim=-1)[:, self.columns].cpu().numpy())
        return np.concatenate(probs).astype(np.float32)


def encode_pairs(tokenizer, premises: list[str], hypotheses: list[str]):
    """Tokenize (premise, hypothesis) pairs for an NLI model.

    Tokenizers whose separator is [SEP] (BERT, DeBERTa) get the format of the
    original code, inherited from Kuhn et al.: one text "premise [SEP] hypothesis".
    For DeBERTa-v3 this is exactly the pair encoding; for DeBERTa-v1, the model of
    the paper, it is what the published numbers were computed with. Other
    tokenizers (RoBERTa: "</s></s>" between the texts) get the pair format they
    were trained with.
    """
    if tokenizer.sep_token == "[SEP]":
        texts = [f"{premise} [SEP] {hypothesis}" for premise, hypothesis in zip(premises, hypotheses)]
        return tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return tokenizer(premises, hypotheses, padding=True, truncation=True, return_tensors="pt")


def nli_matrix(nli: NLIModel, question: str, responses: list[str]) -> np.ndarray:
    """(M, M, 3) array whose entry [i, j] is the prediction for premise = response i,
    hypothesis = response j.

    Every ordered pair is computed, including i == j: Algorithm 1 runs the NLI model
    on each (target, reference) pair, and the target is one of the references.
    """
    texts = [f"{question} {response}" for response in responses]
    m = len(texts)
    premises = [texts[i] for i in range(m) for _ in range(m)]
    hypotheses = [texts[j] for _ in range(m) for j in range(m)]
    return nli.predict(premises, hypotheses).reshape(m, m, 3)


def symmetrize(nli_probs: np.ndarray) -> np.ndarray:
    """Average both NLI directions: [i, j] becomes (NLI(i -> j) + NLI(j -> i)) / 2,
    as done for Semantic Density, SE and Deg in the paper (Appendix A.1)."""
    return 0.5 * (nli_probs + nli_probs.transpose(1, 0, 2))


def _label_columns(id2label: dict) -> list[int]:
    """Output indices of the contradiction, neutral and entailment classes."""
    names = {int(i): str(label).lower() for i, label in id2label.items()}
    columns = []
    for key in ("contradict", "neutral", "entail"):
        matches = [i for i, name in names.items() if key in name]
        if len(matches) != 1:
            raise ValueError(f"Expected a 3-class NLI model, got labels {id2label}")
        columns.append(matches[0])
    return columns
