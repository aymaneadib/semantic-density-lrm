# semantic-density-lrm

Reimplementation of **Semantic Density** (Qiu & Miikkulainen, 2024, [arXiv:2405.13845](https://arxiv.org/abs/2405.13845)) for LLM uncertainty quantification, and its extension to *Large Reasoning Models* (LRMs).
MVA *Foundations of Deep Learning* project.

This is an independent reimplementation: the authors' code is not used.

## Goals
1. **Part 1, reimplementation:**
   - Understand and reimplement Semantic Density (SD).
   - Reproduce part of the experiments on 2 LLMs (Llama-3.1-8B-Instruct, Mistral-7B-Instruct) and 3 QA datasets (TriviaQA, SciQ, NQ-open).
   - Compare SD to semantic entropy and other baselines (PE, NE, NL, Deg).
   - Study sensitivity to the NLI model, the number of generations and the temperature.
2. **Part 2, extension:** apply SD to an LRM (DeepSeek-R1-Distill) and propose an improvement.

## Installation
```bash
pip install -r requirements.txt
```

## Project structure
```
configs/
  base.yaml                 shared defaults (seed, M, NLI model, paths...)
  reimplementation/         Part 1 model configs (llama3_8b, mistral_7b)
  extension/                Part 2 model config (r1_distill_qwen7b)
src/
  common/                   shared building blocks
    utils.py                  seeds, configs, caching
    data.py                   datasets and prompts
    generation.py             generation + log-probabilities
    nli.py                    NLI model, pairwise matrices
    correctness.py            ROUGE-L / numeric match
    metrics.py                AUROC, AUPR, bootstrap
    plotting.py               figure helpers
  reimplementation/         PART 1: the paper
    semantic_density.py       Semantic Density
    baselines.py              semantic entropy, PE, NE, NL, Deg
    experiments.py            pipeline + ablation functions used by notebooks 01/02
  extension/                PART 2: our contribution
    reasoning.py              trace / final answer split
    answer_density.py         (A) answer-level density
    embedding_density.py      (B) embedding-kernel density
    adaptive_sampling.py      (C) adaptive number of references
    experiments.py            functions used by notebook 03
results/                    report-style notebooks (the results live here)
  01_reimplementation.ipynb   main results on 2 LLMs
  02_sensitivity.ipynb        number of generations, NLI model, temperature
  03_extension_lrm.ipynb      SD on an LRM + extension
  figs/                       figures saved by the notebooks (used by the report)
report/                     LaTeX report (main.tex, sections/, references.bib)
cache/                      generations and NLI matrices (created at run time, not versioned)
```
Dependencies go one way only: `extension` → `reimplementation` → `common`.

## How it works
The notebooks in `results/` contain no logic. They call the functions in `src/*/experiments.py` and display the tables and figures those functions return.

Generations and NLI matrices are expensive, so they are cached in `cache/`. Re-running a cell reloads them from there instead of recomputing.

## Reproducibility
All seeds and hyperparameters are in `configs/`. Notebooks can override values at call time, e.g. `load_config(path, temperature=0.5)`.
