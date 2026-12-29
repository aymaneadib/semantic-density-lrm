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
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from config import resolve_path, short_model_name

# Column order of every NLI array of the project.
CONTRADICTION, NEUTRAL, ENTAILMENT = 0, 1, 2

# Repositories that only have weights in the old (non zip) torch format, which recent
# versions of torch refuse to load with weights_only=True.
OLD_FORMAT_MODELS = ("microsoft/deberta-large-mnli", "microsoft/deberta-base-mnli")

# Input size of the NLI models. The deberta-*-mnli tokenizers set no limit of their own.
MAX_LENGTH = 512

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
        self.model = AutoModelForSequenceClassification.from_pretrained(_checkpoint(model_name)).to(device).eval()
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


def _checkpoint(model_name: str) -> str:
    """Where to load the NLI weights from: the Hub name, or, for OLD_FORMAT_MODELS,
    a local copy saved once in the current torch format (cache/models/).

    The original file has to be unpickled (weights_only=False), hence the explicit
    list of trusted repositories.
    """
    if model_name not in OLD_FORMAT_MODELS:
        return model_name
    folder = resolve_path("cache") / "models" / short_model_name(model_name)
    weights = folder / "pytorch_model.bin"
    if not weights.exists():
        folder.mkdir(parents=True, exist_ok=True)
        state = torch.load(hf_hub_download(model_name, "pytorch_model.bin"),
                           map_location="cpu", weights_only=False)
        state.pop("config", None)  # not a weight
        AutoConfig.from_pretrained(model_name).save_pretrained(folder)
        partial = weights.with_suffix(".part")
        torch.save(state, partial)
        partial.replace(weights)
    return str(folder)


def encode_pairs(tokenizer, premises: list[str], hypotheses: list[str]):
    """Tokenize (premise, hypothesis) pairs for an NLI model.

    Tokenizers whose separator is [SEP] (BERT, DeBERTa) get the format of the
    original code, inherited from Kuhn et al.: one text "premise [SEP] hypothesis".
    For DeBERTa-v3 this is exactly the pair encoding; for DeBERTa-v1, the model of
    the paper, it is what the published numbers were computed with. Other
    tokenizers (RoBERTa: "</s></s>" between the texts) get the pair format they
    were trained with.

    Long texts (whole outputs of a reasoning model) are cut to their beginning, each
    one to half of the input: cutting the joined text would drop the hypothesis.
    To compare their ends instead, cut them beforehand (nli_matrix, keep="end").
    """
    if tokenizer.sep_token == "[SEP]":
        half = MAX_LENGTH // 2 - 2  # room for the special tokens
        texts = [f"{_clip(tokenizer, premise, half)} [SEP] {_clip(tokenizer, hypothesis, half)}"
                 for premise, hypothesis in zip(premises, hypotheses)]
        return tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    return tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=MAX_LENGTH,
                     return_tensors="pt")


def _clip(tokenizer, text: str, n_tokens: int) -> str:
    """`text` itself if it has at most n_tokens tokens, else its first n_tokens tokens."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return text if len(ids) <= n_tokens else tokenizer.decode(ids[:n_tokens])


def _question_and_end(tokenizer, question: str, response: str, n_tokens: int = MAX_LENGTH // 2 - 2) -> str:
    """"question response", cutting the beginning of the response if the whole does
    not fit in n_tokens tokens: the question is kept, and so is the final answer."""
    ids = tokenizer(response, add_special_tokens=False).input_ids
    text, n_kept = f"{question} {response}", len(ids)
    # Decoding and tokenizing again may add a token, hence the loop.
    while n_kept > 0 and (excess := len(tokenizer(text, add_special_tokens=False).input_ids) - n_tokens) > 0:
        n_kept = max(n_kept - excess, 0)
        text = f"{question} {tokenizer.decode(ids[len(ids) - n_kept:])}"
    return text


def nli_matrix(nli: NLIModel, question: str, responses: list[str], keep: str = "start") -> np.ndarray:
    """(M, M, 3) array whose entry [i, j] is the prediction for premise = response i,
    hypothesis = response j.

    Every ordered pair is computed, including i == j: Algorithm 1 runs the NLI model
    on each (target, reference) pair, and the target is one of the references.

    keep: which part of a response too long for the model is read, its "start"
    (encode_pairs) or its "end".
    """
    if keep == "end":
        texts = [_question_and_end(nli.tokenizer, question, response) for response in responses]
    elif keep == "start":
        texts = [f"{question} {response}" for response in responses]
    else:
        raise ValueError(f"Unknown part to keep {keep!r}")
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
