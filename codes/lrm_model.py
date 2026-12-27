"""Generation with a reasoning model and token log-probabilities (Part 2).

Diverse beam search is not an option with traces of thousands of tokens (and
DeepSeek advises against greedy-like decoding for R1, which tends to loop), so the
N responses are sampled with the recommended settings (T = 0.6, top-p = 0.95).

Re-scoring the full outputs afterwards, as Part 1 does, would cost a second pass
over N x thousands of tokens. Instead, the log-probability of every sampled token
is recorded during generation by a logits processor that sees the *raw* logits
(it runs before the temperature / top-p warpers of generate()). The probabilities
are temperature-scaled afterwards, softmax(z / T), exactly as in Part 1 (T = 1 for
the baselines, T = 0.1 for the weights of Semantic Density).
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from model import _eos_token_ids, temperature_key


class TokenLogprobRecorder(LogitsProcessor):
    """Records log softmax(z / T)[token] of each sampled token, for several T.

    generate() calls the processors with the logits z_t of step t; the token drawn
    from them only appears in input_ids at step t + 1, so the logits of the
    previous step are kept until then (finish() handles the last token).
    """

    def __init__(self, temperatures: list[float]):
        self.temperatures = list(temperatures)
        self.previous = None
        self.steps: list[torch.Tensor] = []  # one (batch, n_temperatures) tensor per token

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.previous is not None:
            self._record(input_ids[:, -1])
        self.previous = scores.detach().float().clone()
        return scores  # the processor only observes

    def finish(self, last_tokens: torch.LongTensor) -> torch.Tensor:
        """(batch, n_generated, n_temperatures) log-probabilities of the generated tokens."""
        if self.previous is not None:
            self._record(last_tokens)
            self.previous = None
        return torch.stack(self.steps, dim=1).cpu()

    def _record(self, tokens: torch.LongTensor) -> None:
        index = tokens.to(self.previous.device)[:, None]
        values = [torch.log_softmax(self.previous / t, dim=-1).gather(-1, index)[:, 0] for t in self.temperatures]
        self.steps.append(torch.stack(values, dim=-1))


@torch.no_grad()
def sample_with_logprobs(model, tokenizer, prompt: str, cfg: dict, temperatures: list[float]) -> list[dict]:
    """Sample cfg["n_references"] outputs of the LRM for one prompt.

    Returns one dict per output:
        token_ids   generated tokens, the final end-of-sequence token excluded
        token_logprobs  {temperature_key(T): per-token log-probabilities (list)}
        finished    False if the output was cut by max_new_tokens
    Outputs are sampled in batches of cfg["generation_batch_size"] (memory).
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    eos = set(_eos_token_ids(model, tokenizer))
    n_total, batch = cfg["n_references"], cfg.get("generation_batch_size") or cfg["n_references"]

    outputs = []
    for start in range(0, n_total, batch):
        n = min(batch, n_total - start)
        recorder = TokenLogprobRecorder(temperatures)
        sequences = model.generate(
            **inputs,
            do_sample=True,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=0,
            num_return_sequences=n,
            max_new_tokens=cfg["max_new_tokens"],
            logits_processor=LogitsProcessorList([recorder]),
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = sequences[:, inputs["input_ids"].shape[1]:].cpu()
        logprobs = recorder.finish(sequences[:, -1])
        for row, row_logprobs in zip(new_tokens.tolist(), logprobs):
            length = next((k for k, token in enumerate(row) if token in eos), None)
            finished = length is not None
            length = len(row) if length is None else length
            outputs.append({
                "token_ids": row[:length],
                "token_logprobs": {temperature_key(t): row_logprobs[:length, k].tolist()
                                   for k, t in enumerate(temperatures)},
                "finished": finished,
            })
    return outputs


def token_index_at(tokenizer, token_ids: list[int], char_offset: int) -> int:
    """Number of leading tokens whose decoded text ends at or before `char_offset`,
    i.e. the index of the token that contains this character.

    Binary search on the length of the decoded prefix, which grows with the number
    of tokens (a few decodes instead of one per token)."""
    low, high = 0, len(token_ids)
    while low < high:
        middle = (low + high + 1) // 2
        if len(tokenizer.decode(token_ids[:middle])) <= char_offset:
            low = middle
        else:
            high = middle - 1
    return low


def token_span(tokenizer, token_ids: list[int], start: int, end: int) -> tuple[int, int]:
    """(first, last + 1) indices of the tokens covering the characters [start, end)
    of tokenizer.decode(token_ids); at least one token when start < end."""
    first = token_index_at(tokenizer, token_ids, start)
    last = token_index_at(tokenizer, token_ids, max(end - 1, start))
    return first, min(max(last + 1, first + 1), len(token_ids))
