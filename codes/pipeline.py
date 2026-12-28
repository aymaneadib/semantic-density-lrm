"""Experiment pipeline of Part 1, with on-disk caching.

    get_generations  LLM: M = 10 diverse-beam responses per question, trimmed, and
                     the log-likelihoods of the unique ones  -> cache/<run>__generations.jsonl
    get_p_true       LLM: P(True) of every unique response   -> cache/<run>__p_true.json
    get_nli          NLI model: pairwise probabilities       -> cache/<run>__nli-<model>.pkl
    compute_scores   SD and the baselines for every response (fast, not cached)
    evaluate         AUROC / AUPR of every method

Calling a cached step again reloads its file, and an interrupted generation
resumes where it stopped.

Generation record (one per question, one line of the jsonl file):
    id, dataset, model, question, answers   the question and its gold answers (data.py)
    generations  raw decoded outputs, in the order returned by generate()
    cleaned      the same outputs once trimmed (may contain duplicates, or "")
    responses    unique non-empty cleaned outputs, by first appearance, each one
                 {"text", "n_tokens", "logprob": {"0.1": ..., "1": ...}}
The unique responses are the M references of the paper, and each of them is also
a target whose confidence is evaluated (Section 4.1).

Scores table (compute_scores): one row per (question, generation index):
    question_id, dataset, model, gen_idx, response_idx, is_first, text, rouge_l,
    correct, then one confidence column per method (higher = more confident).
is_first marks the first generation of each unique response: keeping these rows
gives one row per unique response, the evaluation protocol of the paper.
"""

from __future__ import annotations

import json
import math
import pickle
from typing import Callable

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from baselines import (degree, length_normalized_likelihood, p_true_few_shot, p_true_prompt,
                        predictive_entropy, semantic_clusters, semantic_entropy)
from config import cache_path, load_config, run_name, set_seed, short_model_name
from correctness import correct_labels, rouge_l
from data import build_prompt, load_qa_dataset
from metrics import evaluation_table
from model import (clean_answer, continuation_logprobs, generate_responses, load_llm,
                    response_logprobs, temperature_key)
from nli import load_nli, nli_matrix
from semantic_density import log_weights, semantic_density

# Same order as Table 1 of the paper.
METHODS = ["sd", "se", "p_true", "deg", "nl", "ne", "pe"]
PROMPT_WISE = ["se", "pe", "ne"]  # one score per question


def get_generations(cfg: dict, dataset: str, overwrite: bool = False) -> list[dict]:
    """Generation records of the questions of `dataset` (see the module docstring)."""
    path = cache_path(cfg, dataset, "generations", "jsonl")
    settings_path = path.with_suffix(".settings.json")
    questions, few_shot = load_qa_dataset(dataset, cfg)
    settings = _generation_settings(cfg)

    if overwrite or not path.exists():
        path.unlink(missing_ok=True)
        settings_path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
        records = []
    else:
        stored = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else settings
        if stored != settings:
            raise ValueError(f"{path.name} was generated with other settings ({stored}). "
                             "Use overwrite=True, or another short_name in the config.")
        records = _read_jsonl(path)

    expected = [q["id"] for q in questions]
    cached = [r["id"] for r in records]
    if cached[: len(expected)] != expected[: len(cached)]:
        raise ValueError(f"{path.name} holds other questions than the current config: "
                         "use overwrite=True to regenerate it.")

    temperatures = _likelihood_temperatures(cfg)
    todo = questions[len(records):]
    if todo:
        model, tokenizer = load_llm(cfg["model_name"], cfg["dtype"], cfg["device"], cfg["load_in_8bit"])
        with open(path, "a", encoding="utf-8") as f:
            for question in tqdm(todo, desc=f"generate {run_name(cfg, dataset)}"):
                record = _generate_record(model, tokenizer, question, few_shot, cfg, dataset, temperatures)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()  # keep what is done if the run is interrupted
                records.append(record)

    if _missing_temperatures(records, temperatures):
        # New likelihood temperatures in the config: rescore the cached responses.
        _rescore_likelihoods(records, few_shot, cfg, temperatures)
        _write_jsonl(path, records)
    return records[: len(questions)]


def _generate_record(model, tokenizer, question: dict, few_shot: list[dict], cfg: dict,
                     dataset: str, temperatures: list[float]) -> dict:
    prompt = build_prompt(question["question"], few_shot)
    generations = generate_responses(model, tokenizer, prompt, cfg)
    cleaned = [clean_answer(text, cfg["stop_strings"]) for text in generations]
    # Duplicates are removed by exact match on the trimmed text, as in the original code.
    unique = list(dict.fromkeys(text for text in cleaned if text))
    scored = response_logprobs(model, tokenizer, prompt, unique, temperatures) if unique else []
    return {
        "id": question["id"],
        "dataset": dataset,
        "model": cfg["short_name"],
        "question": question["question"],
        "answers": question["answers"],
        "generations": generations,
        "cleaned": cleaned,
        "responses": [{"text": text, **score} for text, score in zip(unique, scored)],
    }


def _rescore_likelihoods(records: list[dict], few_shot: list[dict], cfg: dict,
                         temperatures: list[float]) -> None:
    model, tokenizer = load_llm(cfg["model_name"], cfg["dtype"], cfg["device"], cfg["load_in_8bit"])
    for record in tqdm(records, desc="rescore likelihoods"):
        if record["responses"]:
            prompt = build_prompt(record["question"], few_shot)
            texts = [r["text"] for r in record["responses"]]
            scored = response_logprobs(model, tokenizer, prompt, texts, temperatures)
            record["responses"] = [{"text": text, **score} for text, score in zip(texts, scored)]


def _generation_settings(cfg: dict) -> dict:
    """Settings that change the generations: stored next to the cache and checked on reload."""
    keys = ["model_name", "dtype", "dataset_source", "data_seed", "n_few_shot",
            "sampling_method", "n_references", "max_new_tokens", "stop_strings"]
    keys += ["diversity_penalty"] if cfg["sampling_method"] == "diverse_beam" else ["temperature", "top_p"]
    keys += ["load_in_8bit"] if cfg["load_in_8bit"] else []  # absent in 16-bit, older caches stay valid
    return {key: cfg[key] for key in keys}


def _likelihood_temperatures(cfg: dict) -> list[float]:
    # T = 1 is needed by the baselines, weight_temperature by Semantic Density.
    return sorted(set(cfg["likelihood_temperatures"]) | {1.0, cfg["weight_temperature"]})


def _missing_temperatures(records: list[dict], temperatures: list[float]) -> bool:
    keys = {temperature_key(t) for t in temperatures}
    return any(not keys <= r["logprob"].keys() for record in records for r in record["responses"])


# --------------------------------------------------------------------------- #
# P(True) baseline
# --------------------------------------------------------------------------- #

def get_p_true(cfg: dict, dataset: str, records: list[dict], overwrite: bool = False) -> dict[str, list[float]]:
    """P(True) of every unique response: {question id: one value per response}.

    As in the original code, the few-shot examples are the last questions of the
    run, shown with their first response and its true label (from ROUGE-L), and the
    "brainstormed ideas" are the first responses of the question.
    """
    path = cache_path(cfg, dataset, "p_true", "json")
    shots = [r for r in records[-cfg["p_true_n_few_shot"]:] if r["responses"]]
    shot_ids = [r["id"] for r in shots]
    cache = {"few_shot_ids": shot_ids, "values": {}}
    if path.exists() and not overwrite:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["few_shot_ids"] == shot_ids:
            cache = stored

    def is_done(record: dict) -> bool:
        return cache["values"].get(record["id"], {}).get("texts") == _texts(record)

    todo = [r for r in records if r["responses"] and not is_done(r)]
    if todo:
        model, tokenizer = load_llm(cfg["model_name"], cfg["dtype"], cfg["device"], cfg["load_in_8bit"])
        few_shot = p_true_few_shot([_p_true_example(r, cfg) for r in shots])
        for k, record in enumerate(tqdm(todo, desc=f"P(True) {run_name(cfg, dataset)}")):
            ideas = _ideas(record, cfg)
            prompts = [few_shot + p_true_prompt(record["question"], ideas, text) for text in _texts(record)]
            scored = []
            for start in range(0, len(prompts), cfg["p_true_batch_size"]):  # long prompts (memory)
                batch = prompts[start:start + cfg["p_true_batch_size"]]
                scored += continuation_logprobs(model, tokenizer, batch, [" True"] * len(batch), [1.0])
            # The original code keeps the mean log-likelihood of " True"; exp() makes it a probability.
            values = [math.exp(s["logprob"]["1"] / s["n_tokens"]) for s in scored]
            cache["values"][record["id"]] = {"texts": _texts(record), "p_true": values}
            if (k + 1) % 200 == 0:
                path.write_text(json.dumps(cache), encoding="utf-8")
        path.write_text(json.dumps(cache), encoding="utf-8")
    return {r["id"]: cache["values"][r["id"]]["p_true"] for r in records if r["responses"]}


def _ideas(record: dict, cfg: dict) -> list[str]:
    return [text for text in record["cleaned"] if text][: cfg["p_true_n_ideas"]]


def _p_true_example(record: dict, cfg: dict) -> tuple[str, list[str], str, bool]:
    answer = record["responses"][0]["text"]
    correct = rouge_l(answer, record["answers"]) > cfg["rouge_threshold"]
    return record["question"], _ideas(record, cfg), answer, correct


# --------------------------------------------------------------------------- #
# Step 2: NLI between the unique responses
# --------------------------------------------------------------------------- #

def get_nli(cfg: dict, dataset: str, records: list[dict], nli_model: str | None = None,
            overwrite: bool = False) -> dict[str, np.ndarray]:
    """NLI probabilities between the unique responses of each question:
    {question id: (M, M, 3) array, see nli.nli_matrix}. Cached per NLI model."""
    nli_model = nli_model or cfg["nli_model"]
    path = cache_path(cfg, dataset, f"nli-{short_model_name(nli_model)}", "pkl")
    cache = {}
    if path.exists() and not overwrite:
        with open(path, "rb") as f:
            cache = pickle.load(f)

    todo = [r for r in records if r["responses"] and cache.get(r["id"], {}).get("texts") != _texts(r)]
    if todo:
        device = "cuda" if cfg["device"] == "auto" else cfg["device"]
        nli = load_nli(nli_model, device, cfg["nli_batch_size"])
        for record in tqdm(todo, desc=f"NLI {short_model_name(nli_model)}"):
            probs = nli_matrix(nli, record["question"], _texts(record))
            cache[record["id"]] = {"texts": _texts(record), "probs": probs}
        with open(path, "wb") as f:
            pickle.dump(cache, f)
    return {r["id"]: cache[r["id"]]["probs"] for r in records if r["responses"]}


def _texts(record: dict) -> list[str]:
    return [r["text"] for r in record["responses"]]


# --------------------------------------------------------------------------- #
# Steps 3-4: confidence scores and evaluation
# --------------------------------------------------------------------------- #

def score_question(record: dict, nli_probs: np.ndarray, cfg: dict, references=None,
                   weight_temperature: float | None = None,
                   se_clustering: str | None = None) -> dict[str, np.ndarray]:
    """Confidence of every unique response of one question, for each method.

    references: indices of the responses used as references (default: all of them).
        SD and Deg compare each target to them, SE / PE / NE are computed on them.
    weight_temperature, se_clustering: default to the values of the config.
    """
    responses = record["responses"]
    n = len(responses)
    references = np.arange(n) if references is None else np.asarray(references)
    temperature = cfg["weight_temperature"] if weight_temperature is None else weight_temperature
    lengths = np.array([r["n_tokens"] for r in responses], dtype=float)
    logprob = np.array([r["logprob"]["1"] for r in responses])
    logprob_scaled = np.array([r["logprob"][temperature_key(temperature)] for r in responses])

    nl = length_normalized_likelihood(logprob, lengths)
    clusters = semantic_clusters(nli_probs[np.ix_(references, references)], se_clustering or cfg["se_clustering"])
    ones = np.ones(n)
    return {
        "sd": semantic_density(nli_probs, log_weights(logprob_scaled, lengths), references=references),
        "deg": degree(nli_probs, references=references),
        "nl": nl,
        # prompt-wise entropies, negated into confidences
        "se": -semantic_entropy(nl[references], clusters) * ones,
        "pe": -predictive_entropy(logprob[references]) * ones,
        "ne": -predictive_entropy(nl[references]) * ones,
    }


def compute_scores(cfg: dict, records: list[dict], nli: dict[str, np.ndarray],
                   p_true: dict[str, list[float]] | None = None,
                   references: Callable[[dict], np.ndarray | None] | None = None,
                   **score_options) -> pd.DataFrame:
    """Scores table (see the module docstring).

    references: optional function record -> indices of the reference responses
        (None = all of them); questions for which it returns an empty array are skipped.
    score_options: passed to score_question (weight_temperature, se_clustering).
    """
    rows = []
    for record in records:
        if not record["responses"]:  # every output was empty once trimmed
            continue
        refs = references(record) if references is not None else None
        if refs is not None and len(refs) == 0:
            continue
        scores = score_question(record, nli[record["id"]], cfg, references=refs, **score_options)
        if p_true is not None:
            scores["p_true"] = np.asarray(p_true[record["id"]])

        index = {r["text"]: k for k, r in enumerate(record["responses"])}
        seen = set()
        for gen_idx, text in enumerate(record["cleaned"]):
            k = index.get(text)
            if k is None:  # empty output
                continue
            rows.append({
                "question_id": record["id"],
                "dataset": record["dataset"],
                "model": record["model"],
                "gen_idx": gen_idx,
                "response_idx": k,
                "is_first": k not in seen,
                "text": text,
                "rouge_l": rouge_l(text, record["answers"]),
                **{method: float(values[k]) for method, values in scores.items()},
            })
            seen.add(k)

    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("rouge_l") + 1, "correct",
                 correct_labels(table["rouge_l"], cfg["rouge_threshold"]))
    return table


def select_targets(scores: pd.DataFrame, targets="unique") -> pd.DataFrame:
    """Rows used as targets in the evaluation.

    "unique": each unique response of each question once (protocol of the paper),
    "all":    every generation, duplicates counted (analysis code of the authors),
    g (int):  only the response of generation g, e.g. beam group g (Figure 2).
    """
    if targets == "unique":
        return scores[scores["is_first"]]
    if targets == "all":
        return scores
    return scores[scores["gen_idx"] == int(targets)]


def evaluate(scores: pd.DataFrame, methods: list[str] = METHODS, targets="unique",
             threshold: float | None = None, n_boot: int = 0, seed: int = 0) -> pd.DataFrame:
    """AUROC / AUPR of each method (columns of metrics.evaluation_table).

    threshold: ROUGE-L threshold of the correctness labels (default: labels of the table).
    The model and dataset columns are added when the table holds a single run.
    """
    selected = select_targets(scores, targets)
    if threshold is not None:
        selected = selected.assign(correct=correct_labels(selected["rouge_l"], threshold))
    table = evaluation_table(selected, methods, n_boot=n_boot, seed=seed)
    for column in ("dataset", "model"):
        if selected[column].nunique() == 1:
            table.insert(0, column, selected[column].iloc[0])
    return table


def run_dataset(cfg: dict, dataset: str, nli_model: str | None = None) -> pd.DataFrame:
    """The whole pipeline on one dataset: returns its scores table."""
    set_seed(cfg["seed"])
    records = get_generations(cfg, dataset)
    p_true = get_p_true(cfg, dataset, records) if cfg["p_true"] else None
    nli = get_nli(cfg, dataset, records, nli_model)
    return compute_scores(cfg, records, nli, p_true)


def run_experiment(config_path: str, dataset: str, **overrides) -> pd.DataFrame:
    """load_config + run_dataset, e.g. run_experiment(path, "sciq", n_questions=50)."""
    return run_dataset(load_config(config_path, **overrides), dataset)


# --------------------------------------------------------------------------- #
# JSON lines helpers
# --------------------------------------------------------------------------- #

def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
