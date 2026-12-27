"""Main results of Part 1: Semantic Density against the baselines (Table 1 of the paper).

    python codes/run_experiments.py --config configs/reimplementation/llama3_8b.yaml \
                                             configs/reimplementation/mistral_7b.yaml
    python codes/run_experiments.py --config configs/reimplementation/debug_tiny.yaml \
                                    --datasets sciq --set n_questions=5

For each config, the LLM first produces the generations (and P(True)) of every
dataset, then it is unloaded and the NLI model runs; every step is cached in
cache/. Outputs:
    results/tables/main_results.csv            one row per (model, dataset, method)
    results/tables/main_auroc.tex/.csv         AUROC in the layout of Table 1 (same for AUPR)
    results/tables/paper_comparison_auroc.csv  our AUROC next to the paper's (same for AUPR)
    results/tables/t_tests.csv                 paired t-tests of SD against each method (Appendix A.2)
    results/figs/main_auroc.pdf/.png           figure of the AUROC (same for AUPR)
"""

from __future__ import annotations

import argparse

import pandas as pd
import yaml

from config import cache_path, load_config, resolve_path, set_seed, short_model_name
from metrics import paired_t_test
from model import unload_llm
from paper_results import compare_with_paper
from pipeline import METHODS, compute_scores, evaluate, get_generations, get_nli, get_p_true
from plotting import plot_method_bars, save_fig
from tables import to_latex, wide_table


def parse_overrides(pairs: list[str]) -> dict:
    """["n_questions=50", "p_true=false"] -> {"n_questions": 50, "p_true": False}."""
    overrides = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


def run_config(cfg: dict, datasets: list[str], targets: str = "unique") -> list[pd.DataFrame]:
    """Evaluation tables of one model on several datasets."""
    set_seed(cfg["seed"])
    records = {d: get_generations(cfg, d) for d in datasets}
    p_true = {d: get_p_true(cfg, d, records[d]) for d in datasets} if cfg["p_true"] else {}
    unload_llm()  # the LLM and the NLI model never need to share the GPU
    nli = {d: get_nli(cfg, d, records[d]) for d in datasets}

    tables = []
    for d in datasets:
        scores = compute_scores(cfg, records[d], nli[d], p_true.get(d))
        scores.to_csv(cache_path(cfg, d, f"scores-{short_model_name(cfg['nli_model'])}", "csv"), index=False)
        tables.append(evaluate(scores, METHODS, targets=targets, n_boot=cfg["n_bootstrap"], seed=cfg["seed"]))
    return tables


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", required=True, help="model config(s)")
    parser.add_argument("--datasets", nargs="+", help="default: the datasets of the config")
    parser.add_argument("--targets", default="unique",
                        help='"unique" (each unique response once, as in the paper) or "all"')
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. --set n_questions=100 p_true=false")
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.set)

    tables = []
    for path in args.config:
        cfg = load_config(path, **overrides)
        tables += run_config(cfg, args.datasets or cfg["datasets"], args.targets)
    table = pd.concat(tables, ignore_index=True)

    tables_dir = resolve_path(cfg["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / "main_results.csv", index=False)
    for metric in ("auroc", "aupr"):
        wide = wide_table(table, metric)
        wide.to_csv(tables_dir / f"main_{metric}.csv")
        (tables_dir / f"main_{metric}.tex").write_text(
            to_latex(wide, caption=f"{metric.upper()} of each method.", label=f"tab:main_{metric}"),
            encoding="utf-8")
        save_fig(plot_method_bars(table, metric=metric), f"main_{metric}", cfg["figs_dir"])
        compare_with_paper(table, metric).to_csv(tables_dir / f"paper_comparison_{metric}.csv", index=False)
        print(f"\n{metric.upper()}\n{wide.round(3).to_string()}")

    if table.groupby(["model", "dataset"]).ngroups >= 2:
        t_tests = paired_t_test(table)
        t_tests.to_csv(tables_dir / "t_tests.csv", index=False)
        print(f"\nPaired t-tests (SD vs. each method)\n{t_tests.round(4).to_string(index=False)}")
    return table


if __name__ == "__main__":
    main()
