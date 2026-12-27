"""Analyses of Part 2, built on the cached LRM generations (lrm_pipeline.py).

    generation_stats      lengths, truncations, accuracy, number of distinct answers
    weight_spread         how much the weights vary inside a question (whole output vs answer)
    number_of_samples     AUROC / AUPR with the first m samples as references
    adaptive_budget       (C) AUROC against the average number of samples drawn
    embedding_bandwidths  (B) AUROC of the embedding kernel for several bandwidths
    weight_temperatures   AUROC of the SD variants for several weight temperatures
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adaptive_sampling import adaptive_density, sd_trajectory
from answer_density import answer_kernel, sample_weights
from lrm_pipeline import (LRM_METHODS, _is_correct, compute_lrm_scores, evaluate_lrm,
                          unique_answers, valid_samples)
from metrics import aupr, auroc
from model import temperature_key

SD_VARIANTS = ["sd_answer", "sd_output", "sd_answer_fullw", "sd_uniform", "sd_embedding"]


def generation_stats(records: list[dict], cfg: dict) -> pd.DataFrame:
    """One row per dataset: what the LRM outputs look like."""
    rows = []
    for dataset in sorted({r["dataset"] for r in records}):
        subset = [r for r in records if r["dataset"] == dataset]
        samples = [s for r in subset for s in r["samples"]]
        valid = [s for s in samples if s["valid"]]
        first_correct = [_is_correct(valid_samples(r)[0]["answer"], r, cfg) for r in subset if valid_samples(r)]
        rows.append({
            "dataset": dataset,
            "questions": len(subset),
            "samples": len(samples),
            "truncated": np.mean([not s["finished"] for s in samples]),
            "invalid": np.mean([not s["valid"] for s in samples]),
            "tokens_mean": np.mean([s["n_tokens"] for s in samples]),
            "trace_tokens_mean": np.mean([s["trace_n_tokens"] for s in valid]) if valid else np.nan,
            "answer_tokens_mean": np.mean([s["answer_n_tokens"] for s in valid]) if valid else np.nan,
            "wait_per_trace": np.mean([s["n_wait"] for s in samples]),
            "unique_answers_mean": np.mean([len(unique_answers(r)[0]) for r in subset if valid_samples(r)]),
            "accuracy_first": np.mean(first_correct) if first_correct else np.nan,
            "accuracy_all": np.mean([_is_correct(s["answer"], r, cfg) for r in subset for s in valid_samples(r)]),
        })
    return pd.DataFrame(rows)


def weight_spread(records: list[dict], temperature: float = 0.1) -> pd.DataFrame:
    """Spread of the normalized weights w_i / max_j w_j inside each question, for the
    weight of the paper (whole output) and the answer-level weight.

    A spread close to 0 means that the weights are all equal: the weighting then
    does nothing. Returns one row per question with the standard deviation of the
    relative weights and the ratio min/max."""
    key = temperature_key(temperature)
    rows = []
    for record in records:
        samples = valid_samples(record)
        if len(samples) < 2:
            continue
        row = {"question_id": record["id"], "dataset": record["dataset"]}
        for weighting in ("full", "answer"):
            log_w = sample_weights(samples, weighting, key)
            w = np.exp(log_w - log_w.max())
            row[f"{weighting}_std"] = float(w.std())
            row[f"{weighting}_min_over_max"] = float(w.min())
        rows.append(row)
    return pd.DataFrame(rows)


def number_of_samples(cfg: dict, records: list[dict], nli_answers: dict, m_values,
                      nli_outputs: dict | None = None, embeddings: dict | None = None,
                      targets: str = "first", methods=LRM_METHODS) -> pd.DataFrame:
    """AUROC / AUPR when only the first m valid samples are references (the
    targets keep the same answers, so only the confidence estimate changes)."""
    tables = []
    for m in m_values:
        scores = compute_lrm_scores(cfg, records, nli_answers, nli_outputs, embeddings, n_references=m)
        tables.append(evaluate_lrm(scores, methods, targets=targets).assign(m=m))
    return _param_first(pd.concat(tables, ignore_index=True), "m")


def adaptive_budget(cfg: dict, records: list[dict], nli_answers: dict, tols, patience: int = 2,
                    min_refs: int = 2, weighting: str = "answer") -> pd.DataFrame:
    """(C) For each tolerance: AUROC / AUPR of the adaptive SD_A of the first answer
    and the average number of samples it needed. tol = 0 never stops early (the
    fixed budget of all N samples)."""
    key = temperature_key(cfg["weight_temperature"])
    per_question = []
    for record in records:
        texts, of_sample = unique_answers(record)
        if not texts:
            continue
        kernel = answer_kernel(nli_answers[record["id"]])
        log_w = sample_weights(valid_samples(record), weighting, key)
        per_question.append((kernel, of_sample, log_w, _is_correct(texts[of_sample[0]], record, cfg)))

    rows = []
    for tol in tols:
        values, used, correct = [], [], []
        for kernel, of_sample, log_w, is_correct in per_question:
            if tol > 0:
                value, m = adaptive_density(kernel, of_sample, log_w, of_sample[0], tol, patience, min_refs)
            else:
                value, m = float(sd_trajectory(kernel, of_sample, log_w, of_sample[0])[-1]), len(of_sample)
            values.append(value), used.append(m), correct.append(is_correct)
        rows.append({"tol": tol, "auroc": auroc(values, correct), "aupr": aupr(values, correct),
                     "mean_samples": float(np.mean(used)), "n": len(values)})
    return pd.DataFrame(rows)


def embedding_bandwidths(cfg: dict, records: list[dict], nli_answers: dict, embeddings: dict,
                         bandwidths, targets: str = "unique") -> pd.DataFrame:
    """(B) AUROC / AUPR of the embedding-kernel SD for several bandwidths h."""
    tables = []
    for h in bandwidths:
        scores = compute_lrm_scores(cfg, records, nli_answers, embeddings=embeddings, bandwidth=h)
        tables.append(evaluate_lrm(scores, ["sd_embedding"], targets=targets).assign(bandwidth=h))
    return _param_first(pd.concat(tables, ignore_index=True), "bandwidth")


def weight_temperatures(cfg: dict, records: list[dict], nli_answers: dict, nli_outputs: dict | None,
                        temperatures, targets: str = "unique") -> pd.DataFrame:
    """AUROC / AUPR of the weighted SD variants for each stored weight temperature."""
    methods = ["sd_answer", "sd_answer_fullw", "sd_output"]
    tables = []
    for t in temperatures:
        scores = compute_lrm_scores(cfg, records, nli_answers, nli_outputs, weight_temperature=t)
        tables.append(evaluate_lrm(scores, methods, targets=targets).assign(weight_temperature=t))
    return _param_first(pd.concat(tables, ignore_index=True), "weight_temperature")


def _param_first(table: pd.DataFrame, param: str) -> pd.DataFrame:
    return table[[param] + [c for c in table.columns if c != param]]
