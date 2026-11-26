# =============================================================================
# src/ — Code of the project, split in three sub-packages
# -----------------------------------------------------------------------------
#   common/            building blocks shared by both parts (data, generation, NLI,
#                      correctness labels, metrics, plotting). Not specific to SD.
#   reimplementation/  PART 1: Semantic Density as in Qiu & Miikkulainen (2024),
#                      the baselines it is compared to, and the experiment
#                      functions called by results/01 and results/02 notebooks.
#   extension/         PART 2: our extension of SD to Large Reasoning Models,
#                      and the experiment functions called by results/03 notebook.
#
# Dependency rule: extension -> reimplementation -> common (never the other way).
#
# DATA CONTRACTS (fixed, do not change without telling the other person):
#   QAExample         defined in common/data.py
#   Response          defined in common/generation.py
#   GenerationRecord  defined in reimplementation/experiments.py
#   NLI matrix        defined in common/nli.py
#   NLIRecord         defined in reimplementation/experiments.py
#   Scores DataFrame  defined in reimplementation/experiments.py
#   Eval / ablation DataFrames  defined in reimplementation/experiments.py
#   Cache file names  defined in common/utils.py
# Global conventions:
#   - all log-probabilities are natural logs (base e)
#   - every score column / function output called "confidence" is
#     "higher = more confident"; entropies are only negated when stored
#   - labels are int in {0, 1}, 1 = correct
# This file can stay empty.
# =============================================================================
