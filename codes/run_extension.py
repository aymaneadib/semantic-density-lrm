"""Part 2: Semantic Density on a reasoning model, and our extensions.

    python codes/run_extension.py --config configs/extension/r1_distill_qwen7b.yaml
    python codes/run_extension.py --config configs/extension/r1_distill_qwen1.5b_cpu.yaml \
                                  --datasets gsm8k --set n_questions=20

Steps (all cached in cache/): sampling of N outputs per question with the LRM,
NLI between the final answers, NLI between the whole outputs, read from their
start (the paper as is) and from their end (skip both with --no-output-nli, the
slowest steps), sentence embeddings.
Outputs, in results/tables/ and results/figs/:
    lrm_generation_stats.csv      lengths, truncations, accuracy
    lrm_weight_spread.csv         spread of the weights inside a question
    lrm_main_<targets>.csv        AUROC / AUPR of every method (targets: unique, first)
    lrm_samples_<dataset>.csv     number of samples used as references
    lrm_adaptive_<dataset>.csv    (C) adaptive number of samples
    lrm_bandwidth_<dataset>.csv   (B) bandwidth of the embedding kernel
    lrm_weight_temperature_<dataset>.csv
    lrm_threshold_<dataset>.csv   correctness threshold (ROUGE-L datasets only)
    lrm_paired_<targets>.csv      AUROC gap between sd_answer and every other method,
                                  and between sd_output_end and sd_output
"""

from __future__ import annotations

import argparse

import pandas as pd

from config import load_config, resolve_path, set_seed
from lrm_pipeline import (LRM_METHODS, compute_lrm_scores, evaluate_lrm, get_answer_embeddings,
                          get_lrm_generations, get_lrm_nli)
from model import unload_llm
from reasoning import NUMERIC_DATASETS
from plotting import LRM_COLORS, LRM_PLOT_METHODS, plot_budget_curve, plot_method_bars, plot_metric_vs_param, save_fig
from run_experiments import parse_overrides
import lrm_studies


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--datasets", nargs="+", help="default: the datasets of the config")
    parser.add_argument("--no-output-nli", action="store_true", help="skip the NLI on whole outputs (SD as is)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, **parse_overrides(args.set))
    set_seed(cfg["seed"])
    datasets = args.datasets or cfg["datasets"]
    tables_dir = resolve_path(cfg["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    records = {d: get_lrm_generations(cfg, d) for d in datasets}
    unload_llm()
    nli_answers = {d: get_lrm_nli(cfg, d, records[d], "answers") for d in datasets}
    nli_outputs = {d: None if args.no_output_nli else get_lrm_nli(cfg, d, records[d], "outputs") for d in datasets}
    nli_ends = {d: None if args.no_output_nli else get_lrm_nli(cfg, d, records[d], "outputs_end") for d in datasets}
    embeddings = {d: get_answer_embeddings(cfg, d, records[d]) for d in datasets}

    def save(table: pd.DataFrame, name: str) -> None:
        table.to_csv(tables_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")

    all_records = [r for d in datasets for r in records[d]]
    save(lrm_studies.generation_stats(all_records, cfg), "lrm_generation_stats")
    spread = lrm_studies.weight_spread(all_records, cfg["weight_temperature"])
    save(spread.groupby("dataset").mean(numeric_only=True).reset_index(), "lrm_weight_spread")

    scores = {d: compute_lrm_scores(cfg, records[d], nli_answers[d], nli_outputs[d], embeddings[d], nli_ends[d])
              for d in datasets}
    for d in datasets:
        scores[d].to_csv(resolve_path(cfg["cache_dir"]) / f"{cfg['short_name']}_{d}__lrm_scores.csv", index=False)
    for targets in ("unique", "first"):
        table = pd.concat([evaluate_lrm(scores[d], LRM_METHODS, targets, cfg["n_bootstrap"], cfg["seed"])
                           for d in datasets], ignore_index=True)
        save(table, f"lrm_main_{targets}")
        # Every method against ours, then the two ways of cutting the whole outputs.
        comparisons = [{}] if args.no_output_nli else [{}, {"reference": "sd_output_end", "methods": ["sd_output"]}]
        paired = pd.concat([lrm_studies.paired_differences(scores[d], targets=targets, n_boot=cfg["n_bootstrap"],
                                                           seed=cfg["seed"], **comparison).assign(dataset=d)
                            for comparison in comparisons for d in datasets], ignore_index=True)
        save(paired, f"lrm_paired_{targets}")
        for metric in ("auroc", "aupr"):
            save_fig(plot_method_bars(table, metric=metric, methods=LRM_PLOT_METHODS, highlight="sd_answer",
                                      colors=LRM_COLORS), f"lrm_main_{targets}_{metric}", cfg["figs_dir"])

    for d in datasets:
        fixed = lrm_studies.number_of_samples(cfg, records[d], nli_answers[d], range(1, cfg["n_references"] + 1),
                                              nli_outputs[d], embeddings[d], targets="first",
                                              nli_outputs_end=nli_ends[d])
        save(fixed, f"lrm_samples_{d}")
        save_fig(plot_metric_vs_param(fixed, "m", xlabel="number of sampled responses used as references",
                                      methods=LRM_PLOT_METHODS, colors=LRM_COLORS), f"lrm_samples_{d}", cfg["figs_dir"])

        adaptive = lrm_studies.adaptive_budget(cfg, records[d], nli_answers[d], cfg["adaptive_tols"],
                                               cfg["adaptive_patience"], cfg["adaptive_min_refs"])
        save(adaptive, f"lrm_adaptive_{d}")
        save_fig(plot_budget_curve(fixed, adaptive), f"lrm_adaptive_{d}", cfg["figs_dir"])

        bandwidth = lrm_studies.embedding_bandwidths(cfg, records[d], nli_answers[d], embeddings[d],
                                                     cfg["embedding_bandwidths"])
        save(bandwidth, f"lrm_bandwidth_{d}")

        temperature = lrm_studies.weight_temperatures(cfg, records[d], nli_answers[d], nli_outputs[d],
                                                      cfg["likelihood_temperatures"], nli_outputs_end=nli_ends[d])
        save(temperature, f"lrm_weight_temperature_{d}")
        save_fig(plot_metric_vs_param(temperature, "weight_temperature", xlabel="temperature of the weights",
                                      log_x=True, methods=LRM_PLOT_METHODS + ["sd_answer_fullw"],
                                      colors={**LRM_COLORS, "sd_answer_fullw": LRM_COLORS["sd_uniform"]}),
                 f"lrm_weight_temperature_{d}", cfg["figs_dir"])

        if d not in NUMERIC_DATASETS:
            threshold = lrm_studies.rouge_thresholds(scores[d])
            save(threshold, f"lrm_threshold_{d}")
            save_fig(plot_metric_vs_param(threshold, "threshold", xlabel="ROUGE-L threshold of a correct answer",
                                          methods=LRM_PLOT_METHODS, colors=LRM_COLORS),
                     f"lrm_threshold_{d}", cfg["figs_dir"])


if __name__ == "__main__":
    main()
