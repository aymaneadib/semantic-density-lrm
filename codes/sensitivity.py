"""Sensitivity and robustness studies.

From the paper (Section 4.2 and Appendix A.3):
    number_of_references   Figure 1: references limited to the first m = 1..10 generations
    generation_groups      Figure 2: AUROC when the targets are the i-th generations
    rouge_thresholds       Figure A1: AUROC for several correctness thresholds
Questions of the project:
    nli_models             influence of the NLI model (reuses the cached generations)
    sampling_temperatures  multinomial sampling at several temperatures instead of
                           diverse beam search (new generations)
    weight_temperatures    influence of the temperature scaling of the token
                           probabilities behind the SD weights (T = 0.1 in the paper)

Each study returns a long DataFrame with one row per (parameter value, method)
and the columns <parameter>, method, auroc, aupr (plus auroc_std / aupr_std when
the references are drawn at random several times).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import set_seed, short_model_name
from model import unload_llm
from pipeline import METHODS, compute_scores, evaluate, get_generations, get_nli


def references_among(record: dict, gen_indices) -> np.ndarray:
    """Indices of the unique responses produced by the given generations (indices
    past the last generation are ignored, empty outputs give no response)."""
    index = {r["text"]: k for k, r in enumerate(record["responses"])}
    cleaned = record["cleaned"]
    found = {index[cleaned[g]] for g in gen_indices if g < len(cleaned) and cleaned[g] in index}
    return np.array(sorted(found), dtype=int)


def number_of_references(cfg: dict, records: list[dict], nli: dict, m_values=range(1, 11),
                         methods=("sd", "se", "deg", "ne", "pe"), strategy: str = "first",
                         n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """AUROC / AUPR when only m generations serve as references (Figure 1).

    strategy="first":  the references come from the first m generations, i.e. the
                       m best beams of diverse beam search (deterministic);
    strategy="random": m generations drawn at random, n_repeats times (mean and std).
    The targets stay all the unique responses, so that the numbers are comparable
    across m (a question is only left out when its m generations are all empty).
    No new generation or NLI call is needed.
    """
    rng = np.random.default_rng(seed)

    def draw(record: dict, m: int) -> np.ndarray:
        n = len(record["cleaned"])
        return references_among(record, rng.choice(n, min(m, n), replace=False))

    rows = []
    for m in m_values:
        if strategy == "first":
            choices = [lambda record: references_among(record, range(m))]
        elif strategy == "random":
            choices = [lambda record: draw(record, m)] * n_repeats
        else:
            raise ValueError(f"Unknown strategy {strategy!r}")
        tables = [evaluate(compute_scores(cfg, records, nli, references=pick), list(methods))
                  for pick in choices]
        rows.append(_mean_over_repeats(tables).assign(m=m))
    return _with_param_first(pd.concat(rows, ignore_index=True), "m")


def generation_groups(scores: pd.DataFrame, methods=METHODS) -> pd.DataFrame:
    """AUROC / AUPR when the targets are the i-th generations only, i = 1..M (Figure 2).

    The paper calls i the "group index" of diverse beam search. Its code (like this
    one) takes the i-th output of generate(), which sorts the hypotheses of all
    groups by beam score: i is the rank of the beam, not its group (see
    model.generate_responses). Column "beam" holds i.
    """
    rows = []
    for gen_idx in sorted(scores["gen_idx"].unique()):
        table = evaluate(scores, list(methods), targets=int(gen_idx))
        rows.append(table[["method", "auroc", "aupr"]].assign(beam=int(gen_idx) + 1))
    return _with_param_first(pd.concat(rows, ignore_index=True), "beam")


def rouge_thresholds(scores: pd.DataFrame, thresholds=(0.1, 0.3, 0.5, 0.7, 0.9, 1.0),
                     methods=METHODS) -> pd.DataFrame:
    """AUROC / AUPR for several ROUGE-L thresholds of the correctness check (Figure A1)."""
    rows = []
    for threshold in thresholds:
        table = evaluate(scores, list(methods), threshold=threshold)
        rows.append(table[["method", "auroc", "aupr", "accuracy"]].assign(threshold=threshold))
    return _with_param_first(pd.concat(rows, ignore_index=True), "threshold")


def nli_models(cfg: dict, dataset: str, records: list[dict], models: list[str],
               p_true: dict | None = None, methods=METHODS) -> pd.DataFrame:
    """AUROC / AUPR with each NLI model. Only SD, SE and Deg use the NLI model; the
    other methods are repeated as references."""
    rows = []
    for model in models:
        nli = get_nli(cfg, dataset, records, nli_model=model)
        table = evaluate(compute_scores(cfg, records, nli, p_true), list(methods))
        rows.append(table[["method", "auroc", "aupr"]].assign(nli_model=short_model_name(model)))
    return _with_param_first(pd.concat(rows, ignore_index=True), "nli_model")


def weight_temperatures(cfg: dict, records: list[dict], nli: dict,
                        temperatures=None) -> pd.DataFrame:
    """AUROC / AUPR of SD when the token probabilities behind its weights are
    temperature-scaled with each T (default: every temperature stored in the
    generation records, see likelihood_temperatures in the config)."""
    temperatures = temperatures or cfg["likelihood_temperatures"]
    rows = []
    for temperature in temperatures:
        scores = compute_scores(cfg, records, nli, weight_temperature=temperature)
        table = evaluate(scores, ["sd"])
        rows.append(table[["method", "auroc", "aupr"]].assign(weight_temperature=temperature))
    return _with_param_first(pd.concat(rows, ignore_index=True), "weight_temperature")


def sampling_temperatures(cfg: dict, dataset: str, temperatures=(0.5, 1.0, 1.5),
                          methods=("sd", "se", "deg", "nl", "ne", "pe")) -> pd.DataFrame:
    """AUROC / AUPR when the M responses are sampled at temperature T instead of
    being produced by diverse beam search. Each temperature is a new (cached) run."""
    rows = []
    for temperature in temperatures:
        run_cfg = {**cfg, "sampling_method": "sampling", "temperature": temperature}
        set_seed(run_cfg["seed"])
        records = get_generations(run_cfg, dataset)
        unload_llm()
        nli = get_nli(run_cfg, dataset, records)
        table = evaluate(compute_scores(run_cfg, records, nli), list(methods))
        n_unique = np.mean([len(r["responses"]) for r in records])
        rows.append(table[["method", "auroc", "aupr"]].assign(temperature=temperature, mean_unique=n_unique))
    return _with_param_first(pd.concat(rows, ignore_index=True), "temperature")


def _mean_over_repeats(tables: list[pd.DataFrame]) -> pd.DataFrame:
    stacked = pd.concat(tables)
    summary = stacked.groupby("method", sort=False)[["auroc", "aupr"]].agg(["mean", "std"])
    summary.columns = ["auroc", "auroc_std", "aupr", "aupr_std"]
    return summary.fillna({"auroc_std": 0.0, "aupr_std": 0.0}).reset_index()


def _with_param_first(table: pd.DataFrame, param: str) -> pd.DataFrame:
    return table[[param] + [c for c in table.columns if c != param]]
