"""Outputs of a Large Reasoning Model (LRM): reasoning trace and final answer (Part 2).

An LRM such as DeepSeek-R1-Distill writes

    <think> reasoning trace </think> visible answer, with the result in \\boxed{...}

The trace is long (hundreds to thousands of tokens), so it does not fit the NLI
model (512 tokens for DeBERTa), and the per-token normalization p^{1/L} of the
weights is dominated by it. This module splits an output into its parts and
extracts the short final answer whose confidence we want to estimate.

All positions are character offsets in the decoded output, so that model.py-like
code can map them back to tokens (lrm_model.token_span).
"""

from __future__ import annotations

import re
import string

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

# A number as written in math answers: optional sign, digits with thousands
# separators, optional decimals (e.g. "-1,234.5").
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
# Datasets whose answers are numbers.
NUMERIC_DATASETS = ("gsm8k", "math5")
# The last number of "\\frac{3}{4}" or "2\\sqrt{3}" is not their value.
EXPRESSION = re.compile(r"\\[dt]?frac|\\sqrt|\\pi")

ARTICLES = {"a", "an", "the"}


def split_reasoning(text: str) -> tuple[str, str, bool]:
    """(trace, visible answer, valid) of one output.

    The chat template of R1-Distill already ends with "<think>\\n", so the output
    usually starts inside the trace; an explicit opening tag is skipped too. A
    missing "</think>" means the generation was cut by max_new_tokens: the answer
    is then empty and the output is flagged as invalid.
    """
    if THINK_CLOSE not in text:
        return text.replace(THINK_OPEN, "", 1).strip(), "", False
    trace, answer = text.split(THINK_CLOSE, 1)
    return trace.replace(THINK_OPEN, "", 1).strip(), answer.strip(), True


def answer_offset(text: str) -> int:
    """Character offset where the visible answer starts (just after "</think>"),
    or len(text) for a truncated output."""
    position = text.find(THINK_CLOSE)
    return len(text) if position < 0 else position + len(THINK_CLOSE)


def find_boxed(text: str) -> tuple[int, int] | None:
    """(start, end) of the content of the last \\boxed{...} in `text`, braces
    balanced (answers such as \\boxed{\\frac{1}{2}} contain braces)."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    start += len("\\boxed{")
    depth = 1
    for end in range(start, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return start, end
    return None  # unbalanced: the output was cut inside the box


def extract_final_answer(text: str, dataset: str) -> tuple[str, tuple[int, int] | None]:
    """Final answer of a full output and its (start, end) offsets in `text`.

    Only the part after "</think>" is searched. The answer is the content of the
    last \\boxed{...}; without a box, the numeric datasets fall back to the last number and the
    QA datasets to the first line of the visible answer. ("", None) if nothing is
    found (truncated output, empty answer).
    """
    offset = answer_offset(text)
    visible = text[offset:]
    span = find_boxed(visible)
    if span is None:
        span = _last_number(visible) if dataset in NUMERIC_DATASETS else _first_line(visible)
    if span is None:
        return "", None
    start, end = span
    answer = _strip_latex(visible[start:end])
    if not answer:
        return "", None
    return answer, (offset + start, offset + end)


def answer_key(answer: str, dataset: str) -> str:
    """Normalized form of an answer: two answers with the same key are the same
    answer (deduplication and the majority-vote baseline).

    Numeric datasets: the number in canonical form ("1,200.0" -> "1200"); other datasets:
    lowercase, without punctuation, articles and extra spaces (SQuAD normalization).
    """
    if dataset in NUMERIC_DATASETS:
        number = parse_number(answer)
        if number is not None:
            return f"{number:g}" if abs(number) < 1e15 else str(number)
    text = "".join(ch for ch in answer.lower() if ch not in string.punctuation)
    return " ".join(word for word in text.split() if word not in ARTICLES)


def parse_number(text: str) -> float | None:
    """Last number of a text as a float ("$1,234.50" -> 1234.5), None if there is none.
    A simple fraction "a/b" is evaluated, LaTeX expressions are not numbers."""
    text = text.replace("\\!", "").replace("{,}", ",")
    if EXPRESSION.search(text):
        return None
    fraction = re.search(r"(-?\d+)\s*/\s*(\d+)\s*$", text)
    if fraction and int(fraction.group(2)) != 0:
        return int(fraction.group(1)) / int(fraction.group(2))
    matches = NUMBER.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k_correct(answer: str, gold: str) -> bool:
    """Exact numeric match with the gold answer of GSM8K or MATH."""
    predicted, expected = parse_number(answer), parse_number(gold)
    return predicted is not None and expected is not None and abs(predicted - expected) < 1e-6


def reasoning_stats(trace: str) -> dict:
    """A few descriptors of a trace, for the analysis: length and hesitations."""
    lowered = trace.lower()
    return {
        "trace_chars": len(trace),
        "n_wait": len(re.findall(r"\bwait\b", lowered)),
        "n_hmm": len(re.findall(r"\bhmm+\b", lowered)),
    }


def _last_number(text: str) -> tuple[int, int] | None:
    matches = list(NUMBER.finditer(text))
    return (matches[-1].start(), matches[-1].end()) if matches else None


def _first_line(text: str) -> tuple[int, int] | None:
    stripped = text.lstrip()
    if not stripped:
        return None
    start = len(text) - len(stripped)
    end = text.find("\n", start)
    return start, len(text) if end < 0 else end


def _strip_latex(answer: str) -> str:
    """Remove the LaTeX wrapping of a boxed answer: \\text{...}, $, trailing period."""
    answer = re.sub(r"\\(?:text|textbf|mathrm)\{([^{}]*)\}", r"\1", answer)
    answer = answer.replace("$", "").replace("\\%", "%").replace("\\,", "")
    return answer.strip().rstrip(".").strip()
