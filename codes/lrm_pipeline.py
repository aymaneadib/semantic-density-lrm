"""Experiment pipeline of Part 2: Semantic Density on a reasoning model (LRM).

    get_lrm_generations  LRM: N sampled outputs per question, split into trace and
                         final answer, with their log-likelihoods  -> <run>__lrm_generations.jsonl
    get_lrm_nli          NLI between the unique final answers ("answers") or
                         between the whole outputs, read from their start ("outputs")
                         or their end ("outputs_end")             -> <run>__nli-<level>-<model>.pkl
    get_answer_embeddings  sentence embeddings of the unique answers -> <run>__embeddings-<model>.pkl
    compute_lrm_scores   every confidence score, one row per unique answer
    evaluate_lrm         AUROC / AUPR (metrics.evaluation_table)

Generation record (one per question):
    id, dataset, model, question, answers
    samples   the N outputs in sampling order, each one
        text            decoded output (trace and visible answer)
        n_tokens        number of generated tokens (end-of-sequence excluded)
        finished        False if cut by max_new_tokens
        valid           finished, "</think>" present and a final answer found
        answer, key     extracted final answer and its normalized form (reasoning.py)
        logprob         {T: log p(r, a | x)} over the whole output
        answer_logprob  {T: log p(a | r, x)} over the tokens of the final answer
        answer_n_tokens, trace_n_tokens, n_wait

Scores table: one row per (question, unique final answer), the answers being
deduplicated on their key:
    question_id, dataset, model, answer_idx, answer, n_votes, is_first, rouge_l,
    correct, then one confidence column per method (higher = more confident).
is_first marks the answer of the first valid sample (the response a user gets).
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from answer_density import answer_kernel, answer_semantic_density, sample_weights, vote_share
from baselines import predictive_entropy, semantic_clusters
from config import cache_path, run_name, short_model_name
from correctness import correct_labels, rouge_l
from embedding_density import embed_texts, embedding_kernel
from lrm_data import build_chat_prompt, load_lrm_dataset
from lrm_model import sample_with_logprobs, token_index_at, token_span
from metrics import evaluation_table
from model import load_llm, temperature_key
from nli import ENTAILMENT, load_nli, nli_matrix, symmetrize
from pipeline import _likelihood_temperatures, _read_jsonl
from reasoning import (NUMERIC_DATASETS, THINK_CLOSE, answer_key, extract_final_answer, gsm8k_correct, reasoning_stats,
                       split_reasoning)
from semantic_density import kernel_matrix, log_weights, semantic_density

# Our proposal first, then the paper applied as is (and the same reading the end of the
# outputs), the other SD variants, the baselines.
LRM_METHODS = ["sd_answer", "sd_output", "sd_output_end", "sd_answer_fullw", "sd_uniform", "sd_embedding",
               "vote", "se", "deg", "nl_answer", "nl", "ne", "pe"]
PROMPT_WISE = ["se", "pe", "ne"]


# --------------------------------------------------------------------------- #
# Step 1: sampled outputs, final answers and likelihoods
# --------------------------------------------------------------------------- #

def get_lrm_generations(cfg: dict, dataset: str, overwrite: bool = False) -> list[dict]:
    """Generation records of `dataset` (module docstring), resumed from the cache."""
    path = cache_path(cfg, dataset, "lrm_generations", "jsonl")
    settings_path = path.with_suffix(".settings.json")
    settings = {key: cfg[key] for key in ("model_name", "dtype", "data_seed", "n_references",
                                          "temperature", "top_p", "max_new_tokens")}
    if cfg["load_in_8bit"]:
        settings["load_in_8bit"] = True
    questions = load_lrm_dataset(dataset, cfg)

    records = []
    if path.exists() and not overwrite:
        stored = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else settings
        if stored != settings:
            raise ValueError(f"{path.name} was generated with other settings ({stored}): "
                             "use overwrite=True, or another short_name.")
        records = _read_jsonl(path)
    else:
        path.unlink(missing_ok=True)
        settings_path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    if [r["id"] for r in records] != [q["id"] for q in questions[: len(records)]]:
        raise ValueError(f"{path.name} holds other questions than the config: use overwrite=True.")

    todo = questions[len(records):]
    if todo:
        model, tokenizer = load_llm(cfg["model_name"], cfg["dtype"], cfg["device"], cfg["load_in_8bit"])
        temperatures = _likelihood_temperatures(cfg)  # T = 1, the SD temperature and the study values
        with open(path, "a", encoding="utf-8") as f:
            for question in tqdm(todo, desc=f"sample {run_name(cfg, dataset)}"):
                prompt = build_chat_prompt(tokenizer, question["question"], dataset)
                outputs = sample_with_logprobs(model, tokenizer, prompt, cfg, temperatures)
                record = {
                    "id": question["id"], "dataset": dataset, "model": cfg["short_name"],
                    "question": question["question"], "answers": question["answers"],
                    "samples": [describe_output(tokenizer, output, dataset) for output in outputs],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                records.append(record)
    return records[: len(questions)]


def describe_output(tokenizer, output: dict, dataset: str) -> dict:
    """Sample entry of a generation record from the raw output of sample_with_logprobs."""
    ids = output["token_ids"]
    text = tokenizer.decode(ids)
    trace, _, closed = split_reasoning(text)
    answer, span = extract_final_answer(text, dataset)
    valid = output["finished"] and closed and span is not None

    sample = {
        "text": text,
        "n_tokens": len(ids),
        "finished": output["finished"],
        "valid": valid,
        "answer": answer if valid else "",
        "key": answer_key(answer, dataset) if valid else "",
        "logprob": {t: float(np.sum(v)) for t, v in output["token_logprobs"].items()},
        "trace_n_tokens": token_index_at(tokenizer, ids, text.find(THINK_CLOSE)) if closed else len(ids),
        "n_wait": reasoning_stats(trace)["n_wait"],
    }
    if valid:
        first, last = token_span(tokenizer, ids, *span)
        sample["answer_n_tokens"] = last - first
        sample["answer_logprob"] = {t: float(np.sum(v[first:last])) for t, v in output["token_logprobs"].items()}
    return sample


def valid_samples(record: dict) -> list[dict]:
    return [s for s in record["samples"] if s["valid"]]


def unique_answers(record: dict) -> tuple[list[str], np.ndarray]:
    """(texts of the unique answers, index of the unique answer of each valid sample).
    Answers are deduplicated on their key; the text kept is the first one seen."""
    texts, index, of_sample = [], {}, []
    for sample in valid_samples(record):
        if sample["key"] not in index:
            index[sample["key"]] = len(texts)
            texts.append(sample["answer"])
        of_sample.append(index[sample["key"]])
    return texts, np.array(of_sample, dtype=int)


# --------------------------------------------------------------------------- #
# Step 2: NLI and embeddings
# --------------------------------------------------------------------------- #

def get_lrm_nli(cfg: dict, dataset: str, records: list[dict], level: str = "answers",
                nli_model: str | None = None, overwrite: bool = False) -> dict[str, np.ndarray]:
    """NLI probabilities {question id: (M, M, 3)} between, per question,
    level="answers": the unique final answers (x + a_i, x + a_j)       -> our proposal;
    level="outputs": the whole valid outputs, trace included (x + y_i)  -> the paper as is;
    level="outputs_end": the same, keeping the end of the outputs that are too long.
    Outputs longer than the NLI model's limit are cut (nli.nli_matrix)."""
    nli_model = nli_model or cfg["nli_model"]
    path = cache_path(cfg, dataset, f"nli-{level}-{short_model_name(nli_model)}", "pkl")
    cache = {}
    if path.exists() and not overwrite:
        with open(path, "rb") as f:
            cache = pickle.load(f)

    def texts_of(record):
        if level == "answers":
            return unique_answers(record)[0]
        if level in ("outputs", "outputs_end"):
            return [s["text"] for s in valid_samples(record)]
        raise ValueError(f"Unknown NLI level {level!r}")

    todo = [r for r in records if texts_of(r) and cache.get(r["id"], {}).get("texts") != texts_of(r)]
    if todo:
        device = "cuda" if cfg["device"] == "auto" else cfg["device"]
        batch = cfg["nli_batch_size"] if level == "answers" else cfg["nli_batch_size_outputs"]
        nli = load_nli(nli_model, device, batch)
        keep = "end" if level == "outputs_end" else "start"
        for k, record in enumerate(tqdm(todo, desc=f"NLI {level} {short_model_name(nli_model)}")):
            texts = texts_of(record)
            cache[record["id"]] = {"texts": texts, "probs": nli_matrix(nli, record["question"], texts, keep)}
            if level != "answers" and (k + 1) % 10 == 0:  # slow step: save as it goes
                _save_pickle(path, cache)
        _save_pickle(path, cache)
    return {r["id"]: cache[r["id"]]["probs"] for r in records if texts_of(r)}


def get_answer_embeddings(cfg: dict, dataset: str, records: list[dict],
                          overwrite: bool = False) -> dict[str, np.ndarray]:
    """Unit-norm embeddings of x + a for the unique answers of each question."""
    model_name = cfg["embedding_model"]
    path = cache_path(cfg, dataset, f"embeddings-{short_model_name(model_name)}", "pkl")
    cache = {}
    if path.exists() and not overwrite:
        with open(path, "rb") as f:
            cache = pickle.load(f)
    todo = [r for r in records if unique_answers(r)[0] and r["id"] not in cache]
    device = "cuda" if cfg["device"] == "auto" else cfg["device"]
    for record in tqdm(todo, desc=f"embed {short_model_name(model_name)}", disable=not todo):
        texts = [f"{record['question']} {a}" for a in unique_answers(record)[0]]
        cache[record["id"]] = embed_texts(texts, model_name, device)
    if todo:
        _save_pickle(path, cache)
    return {r["id"]: cache[r["id"]] for r in records if r["id"] in cache}


def _save_pickle(path, value) -> None:
    with open(path, "wb") as f:
        pickle.dump(value, f)


# --------------------------------------------------------------------------- #
# Steps 3-4: confidence scores and evaluation
# --------------------------------------------------------------------------- #

def score_lrm_question(record: dict, nli_answers: np.ndarray, cfg: dict,
                       nli_outputs: np.ndarray | None = None, embeddings: np.ndarray | None = None,
                       n_references: int | None = None, weight_temperature: float | None = None,
                       bandwidth: float | None = None,
                       nli_outputs_end: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Confidence of every unique answer of one question, for each method.

    n_references: only the first n valid samples are references (default: all).
    """
    samples = valid_samples(record)
    texts, of_sample = unique_answers(record)
    n_answers = len(texts)
    refs = np.arange(len(samples) if n_references is None else min(n_references, len(samples)))
    key = temperature_key(cfg["weight_temperature"] if weight_temperature is None else weight_temperature)
    first_sample = _first_sample_of_answer(of_sample, n_answers)
    kernel = answer_kernel(nli_answers)

    def sd_answer_level(weighting: str, kernel_values: np.ndarray = kernel) -> np.ndarray:
        return answer_semantic_density(kernel_values, of_sample, sample_weights(samples, weighting, key), refs)

    scores = {
        "sd_answer": sd_answer_level("answer"),
        "sd_answer_fullw": sd_answer_level("full"),
        "sd_uniform": sd_answer_level("uniform"),
        "vote": vote_share(of_sample, n_answers, refs),
        # Deg on the answers, the references being the samples (duplicates included)
        "deg": answer_degree(nli_answers, of_sample, refs),
        "nl_answer": np.array([samples[i]["answer_logprob"]["1"] / samples[i]["answer_n_tokens"] for i in first_sample]),
        "nl": np.array([samples[i]["logprob"]["1"] / samples[i]["n_tokens"] for i in first_sample]),
    }
    # The paper as is: references = the whole outputs (all distinct), weights
    # p(y|x)^{1/L} over the whole output; an answer gets the SD of its first output.
    # The two methods differ only in the part of the outputs that the NLI model read.
    for method, nli_whole in (("sd_output", nli_outputs), ("sd_output_end", nli_outputs_end)):
        if nli_whole is not None:
            log_w = log_weights([s["logprob"][key] for s in samples], [s["n_tokens"] for s in samples])
            scores[method] = semantic_density(nli_whole, log_w, references=refs)[first_sample]
    if embeddings is not None:
        scores["sd_embedding"] = sd_answer_level(
            "answer", embedding_kernel(embeddings, cfg["embedding_bandwidth"] if bandwidth is None else bandwidth))

    # Prompt-wise uncertainties, negated into confidences.
    ones = np.ones(n_answers)
    clusters = semantic_clusters(nli_answers, cfg["se_clustering"])[of_sample[refs]]
    shares = np.bincount(clusters) / len(clusters)
    shares = shares[shares > 0]
    full = np.array([s["logprob"]["1"] for s in samples])[refs]
    lengths = np.array([s["n_tokens"] for s in samples])[refs]
    scores["se"] = float(np.sum(shares * np.log(shares))) * ones  # discrete SE (Farquhar et al., 2024)
    scores["pe"] = -predictive_entropy(full) * ones
    scores["ne"] = -predictive_entropy(full / lengths) * ones
    return scores


def answer_degree(nli_answers: np.ndarray, of_sample: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Deg of each unique answer: mean bidirectional entailment probability with the
    answers of the reference samples (as baselines.degree, references = samples)."""
    similarity = symmetrize(nli_answers)[..., ENTAILMENT]
    return similarity[:, of_sample[refs]].mean(axis=1)


def _first_sample_of_answer(of_sample: np.ndarray, n_answers: int) -> list[int]:
    return [int(np.flatnonzero(of_sample == u)[0]) for u in range(n_answers)]


def compute_lrm_scores(cfg: dict, records: list[dict], nli_answers: dict[str, np.ndarray],
                       nli_outputs: dict[str, np.ndarray] | None = None,
                       embeddings: dict[str, np.ndarray] | None = None,
                       nli_outputs_end: dict[str, np.ndarray] | None = None, **options) -> pd.DataFrame:
    """Scores table (module docstring). options: passed to score_lrm_question."""
    rows = []
    for record in records:
        texts, of_sample = unique_answers(record)
        if not texts:  # no valid sample for this question
            continue
        scores = score_lrm_question(
            record, nli_answers[record["id"]], cfg,
            nli_outputs=None if nli_outputs is None else nli_outputs[record["id"]],
            embeddings=None if embeddings is None else embeddings[record["id"]],
            nli_outputs_end=None if nli_outputs_end is None else nli_outputs_end[record["id"]], **options)
        votes = np.bincount(of_sample, minlength=len(texts))
        for u, answer in enumerate(texts):
            rows.append({
                "question_id": record["id"],
                "dataset": record["dataset"],
                "model": record["model"],
                "answer_idx": u,
                "answer": answer,
                "n_votes": int(votes[u]),
                "is_first": u == of_sample[0],
                "rouge_l": rouge_l(answer, record["answers"]),
                "correct": _is_correct(answer, record, cfg),
                **{method: float(values[u]) for method, values in scores.items()},
            })
    return pd.DataFrame(rows)


def _is_correct(answer: str, record: dict, cfg: dict) -> int:
    if record["dataset"] in NUMERIC_DATASETS:
        return int(gsm8k_correct(answer, record["answers"][0]))
    return int(correct_labels([rouge_l(answer, record["answers"])], cfg["rouge_threshold"])[0])


def evaluate_lrm(scores: pd.DataFrame, methods: list[str] = LRM_METHODS, targets: str = "unique",
                 n_boot: int = 0, seed: int = 0) -> pd.DataFrame:
    """AUROC / AUPR of each method. targets: "unique" (every unique answer, as the
    paper's protocol) or "first" (the answer of the first sample of each question)."""
    selected = scores if targets == "unique" else scores[scores["is_first"]]
    table = evaluation_table(selected, methods, n_boot=n_boot, seed=seed)
    for column in ("dataset", "model"):
        if selected[column].nunique() == 1:
            table.insert(0, column, selected[column].iloc[0])
    return table
