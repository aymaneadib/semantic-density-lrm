# =============================================================================
# src/extension/ — PART 2: extension of Semantic Density to Large Reasoning Models
# -----------------------------------------------------------------------------
# Our contribution, NOT in the original paper.
#   reasoning.py          split LRM outputs into reasoning trace / final answer
#   answer_density.py     (A) density at the final-answer level      [density estimation]
#   embedding_density.py  (B) kernel on sentence embeddings           [representations]
#   adaptive_sampling.py  (C) adaptive number of references           [sampling]
#   experiments.py        high-level functions called from results/03 notebook
# Keep 1 or 2 of (A)/(B)/(C) in the end and justify them in the report.
# Depends on src/common/ and src/reimplementation/ (reuses the SD kernel and weights).
# This file can stay empty.
# =============================================================================
