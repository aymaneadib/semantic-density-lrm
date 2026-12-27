"""Sensitivity studies of Part 1 on one (model, dataset) run.

    python codes/run_sensitivity.py --config configs/reimplementation/llama3_8b.yaml --dataset trivia_qa
    python codes/run_sensitivity.py --config ... --dataset sciq --studies references groups

Studies (see sensitivity.py):
    references          number of reference responses, m = 1..M (Figure 1)
    groups              targets = the i-th output of diverse beam search, i = 1..M (Figure 2)
    thresholds          ROUGE-L threshold of the correctness check (Figure A1)
    weight_temperature  temperature of the token probabilities behind the SD weights
    nli                 NLI model (--nli-models)
    sampling            sampling at several temperatures (--temperatures, new generations)
Each study writes results/tables/sensitivity_<study>_<run>.csv and a figure in results/figs/.
"""

from __future__ import annotations

import argparse

from config import load_config, resolve_path, run_name, set_seed
from model import unload_llm
from pipeline import compute_scores, get_generations, get_nli, get_p_true
from plotting import plot_method_bars, plot_metric_vs_param, save_fig
from run_experiments import parse_overrides
import sensitivity

ALL_STUDIES = ["references", "groups", "thresholds", "weight_temperature", "nli", "sampling"]
DEFAULT_NLI_MODELS = [
    "microsoft/deberta-large-mnli",       # the paper
    "microsoft/deberta-base-mnli",        # same family, 3x smaller
    "FacebookAI/roberta-large-mnli",      # other architecture, same training data
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",  # stronger, more NLI data
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--studies", nargs="+", default=ALL_STUDIES, choices=ALL_STUDIES)
    parser.add_argument("--nli-models", nargs="+", default=DEFAULT_NLI_MODELS)
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, **parse_overrides(args.set))
    set_seed(cfg["seed"])
    dataset, name = args.dataset, run_name(cfg, args.dataset)
    records = get_generations(cfg, dataset)
    p_true = get_p_true(cfg, dataset, records) if cfg["p_true"] else None
    unload_llm()
    nli = get_nli(cfg, dataset, records)
    scores = compute_scores(cfg, records, nli, p_true)

    tables_dir = resolve_path(cfg["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    def save(table, study, figure):
        table.to_csv(tables_dir / f"sensitivity_{study}_{name}.csv", index=False)
        save_fig(figure, f"sensitivity_{study}_{name}", cfg["figs_dir"])
        print(f"\n{study}\n{table.round(3).to_string(index=False)}")

    if "references" in args.studies:
        table = sensitivity.number_of_references(cfg, records, nli, range(1, cfg["n_references"] + 1))
        save(table, "references", plot_metric_vs_param(table, "m", xlabel="number of reference responses"))
    if "groups" in args.studies:
        table = sensitivity.generation_groups(scores)
        save(table, "groups", plot_metric_vs_param(table, "beam", xlabel="rank of the target beam (paper: group index)"))
    if "thresholds" in args.studies:
        table = sensitivity.rouge_thresholds(scores)
        save(table, "thresholds", plot_metric_vs_param(table, "threshold", xlabel="ROUGE-L threshold"))
    if "weight_temperature" in args.studies:
        table = sensitivity.weight_temperatures(cfg, records, nli)
        save(table, "weight_temperature", plot_metric_vs_param(
            table, "weight_temperature", xlabel="temperature of the SD weights", log_x=True))
    if "nli" in args.studies:
        table = sensitivity.nli_models(cfg, dataset, records, args.nli_models, p_true)
        save(table, "nli", plot_method_bars(table, x="nli_model", facet=None))
    if "sampling" in args.studies:
        table = sensitivity.sampling_temperatures(cfg, dataset, args.temperatures)
        save(table, "sampling", plot_metric_vs_param(table, "temperature", xlabel="sampling temperature"))


if __name__ == "__main__":
    main()
