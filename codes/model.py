"""The LLM side of the pipeline (step 1 of Algorithm 1).

* Generation of the M reference responses with diverse beam search: one beam per
  group, num_beams = num_beam_groups = M, diversity_penalty = 1.0 (Appendix A.1).
* Trimming of the continuation the model writes after its answer.
* Log-likelihood of a response, log p(y|x) = sum_j log p(y_j | y_<j, x), with
  temperature-scaled token probabilities softmax(z_j / T), where z_j are the logits.
  The paper applies "a fixed temperature of 0.1 to rescale the value of each token
  probability during postprocessing" for the weights of Semantic Density (the
  original code divides the logits by T inside the cross-entropy), and uses the
  model's own probabilities (T = 1) for the baselines.

As in the original code (inherited from Kuhn et al., 2023), the period token ends
a response, and the first tokens of "Question:" / "Answer:" are banned so that the
model cannot skip the answer and start the next few-shot example.
"""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.generation.utils import GenerationMixin

# Strings whose first token cannot be generated (list of the original code).
QUESTION_FRAMING = ["Question:", " Question:", "\n", "Answer:", " Answer:", "Q:"]

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# One LLM in memory at a time: generation and P(True) reuse the same model.
_loaded: dict = {}


def load_llm(model_name: str, dtype: str = "float16", device: str = "cuda", load_in_8bit: bool = False):
    """Return (model, tokenizer), loading them only if another model is in memory.

    load_in_8bit quantizes the weights with bitsandbytes (GPU only), so that a 7B
    model fits on a 16 GB GPU; dtype then applies to the other tensors.
    """
    key = (model_name, dtype, device, load_in_8bit)
    if key not in _loaded:
        unload_llm()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if load_in_8bit:  # bitsandbytes places the weights itself, they cannot be moved afterwards
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=DTYPES[dtype], quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                device_map="auto" if device == "auto" else {"": device})
        elif device == "auto":  # split a large model over several GPUs (needs accelerate)
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=DTYPES[dtype], device_map="auto")
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=DTYPES[dtype]).to(device)
        _loaded[key] = (model.eval(), tokenizer)
    return _loaded[key]


def unload_llm() -> None:
    """Free the memory of the LLM currently loaded (e.g. before loading the NLI model)."""
    _loaded.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def generate_responses(model, tokenizer, prompt: str, cfg: dict) -> list[str]:
    """Generate cfg["n_references"] continuations of `prompt` and return them decoded.

    With diverse beam search each group returns one hypothesis, and generate() sorts
    them by beam score (length-normalized, diversity penalties included): output i
    is the i-th best beam, not the beam of group i (the plain greedy response of the
    first group can be anywhere). The original code keeps this order.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n = cfg["n_references"]
    kwargs = dict(
        max_new_tokens=cfg["max_new_tokens"],
        num_return_sequences=n,
        eos_token_id=[token_after_word(tokenizer, ".")] + _eos_token_ids(model, tokenizer),
        bad_words_ids=[[token_after_word(tokenizer, text)] for text in QUESTION_FRAMING],
        pad_token_id=tokenizer.pad_token_id,
    )
    if cfg["sampling_method"] == "diverse_beam":
        # "a default temperature of 1.0" (Appendix A.1); it has no effect without sampling.
        kwargs.update(do_sample=False, num_beams=n, num_beam_groups=n, temperature=1.0, top_p=1.0,
                      diversity_penalty=cfg["diversity_penalty"], **_group_beam_search_backend())
    elif cfg["sampling_method"] == "sampling":
        # Plain temperature sampling: top_k = 0 disables the default top-50 filter.
        kwargs.update(do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=0)
    else:
        raise ValueError(f"Unknown sampling_method {cfg['sampling_method']!r}")

    output = model.generate(**inputs, **kwargs)
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def clean_answer(text: str, stop_strings: list[str]) -> str:
    """Trim the redundant continuation after the answer: cut the text at the first
    occurrence of each stop string, in order (as in the original code)."""
    for stop in stop_strings:
        if stop in text:
            text = text.split(stop)[0].rstrip()
    return text.strip()


def response_logprobs(model, tokenizer, prompt: str, responses: list[str],
                      temperatures: list[float]) -> list[dict]:
    """Log-likelihoods of cleaned responses to the same prompt.

    The likelihood is recomputed on the cleaned text (not taken from the beam
    scores), and the response follows the prompt "... Answer:" after a space.
    """
    return continuation_logprobs(model, tokenizer, [prompt] * len(responses),
                                 [" " + r for r in responses], temperatures)


@torch.no_grad()
def continuation_logprobs(model, tokenizer, prompts: list[str], continuations: list[str],
                          temperatures: list[float]) -> list[dict]:
    """Log-likelihood of each continuation given its prompt, in one forward pass.

    Returns one dict per continuation:
        {"n_tokens": L, "logprob": {temperature_key(T): sum_j log softmax(z_j / T)[y_j]}}
    T = 1 gives the model's own probabilities, T < 1 sharpens them.
    """
    sequences, lengths = [], []
    prompt_ids = {}
    for prompt, continuation in zip(prompts, continuations):
        if prompt not in prompt_ids:
            prompt_ids[prompt] = tokenizer(prompt).input_ids
        continuation_ids = _continuation_ids(tokenizer, prompt, prompt_ids[prompt], continuation)
        sequences.append(prompt_ids[prompt] + continuation_ids)
        lengths.append(len(continuation_ids))

    # Left padding: every continuation ends at the last position, so only the last
    # max(L) + 1 logits are needed (the vocabulary of Llama 3 has 128k tokens).
    width = max(len(s) for s in sequences)
    input_ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(s)) + s for s in sequences])
    attention_mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in sequences])
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    input_ids, attention_mask, position_ids = (t.to(model.device) for t in (input_ids, attention_mask, position_ids))

    n_last = max(lengths)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                   logits_to_keep=n_last + 1).logits
    logits = logits[:, :-1].float()               # predictions of the last n_last tokens
    targets = input_ids[:, -n_last:].unsqueeze(-1)
    first = n_last - torch.tensor(lengths, device=model.device)
    in_continuation = torch.arange(n_last, device=model.device)[None, :] >= first[:, None]

    results = [{"n_tokens": length, "logprob": {}} for length in lengths]
    for temperature in temperatures:
        token_logprobs = torch.log_softmax(logits / temperature, dim=-1).gather(-1, targets).squeeze(-1)
        totals = torch.where(in_continuation, token_logprobs, 0.0).sum(-1).tolist()
        for result, total in zip(results, totals):
            result["logprob"][temperature_key(temperature)] = total
    return results


def temperature_key(temperature: float) -> str:
    """Key of a temperature in the "logprob" dicts (JSON keys are strings): 0.1 -> "0.1", 1 -> "1"."""
    return f"{float(temperature):g}"


def token_after_word(tokenizer, text: str) -> int:
    """Id of the first token of `text` when it directly follows a word.

    Tokens depend on their context (SentencePiece adds a space marker at the start
    of a text, BPE merges), so `text` is encoded after a dummy word.
    """
    prefix = tokenizer.encode("Paris", add_special_tokens=False)
    ids = tokenizer.encode("Paris" + text, add_special_tokens=False)
    if ids[: len(prefix)] != prefix or len(ids) == len(prefix):
        raise ValueError(f"Cannot isolate the first token of {text!r} with {tokenizer.name_or_path}")
    return ids[len(prefix)]


def _continuation_ids(tokenizer, prompt: str, prompt_ids: list[int], continuation: str) -> list[int]:
    """Token ids of `continuation` as they appear in the tokenization of prompt + continuation."""
    full_ids = tokenizer(prompt + continuation).input_ids
    if full_ids[: len(prompt_ids)] == prompt_ids and len(full_ids) > len(prompt_ids):
        return full_ids[len(prompt_ids):]
    # Rare: a token is merged across the boundary. Tokenize the continuation alone.
    return tokenizer(continuation, add_special_tokens=False).input_ids


def _eos_token_ids(model, tokenizer) -> list[int]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    return [eos] if isinstance(eos, int) else list(eos)


def _group_beam_search_backend() -> dict:
    """Diverse (group) beam search left the core of transformers (v4.56+): it now
    lives in a Hub repository that generate() downloads. Older versions run it natively."""
    if hasattr(GenerationMixin, "_group_beam_search"):
        return {}
    return {"custom_generate": "transformers-community/group-beam-search", "trust_remote_code": True}
