# =============================================================================
# experiments.py — Experiment functions for PART 1 (called from the notebooks)
# -----------------------------------------------------------------------------
# Role: glue between the building blocks and the notebooks
# results/01_reimplementation.ipynb and results/02_sensitivity.ipynb.
# Each function does one step of the pipeline and RETURNS its result (lists,
# arrays, DataFrames) so the notebook can display it. Expensive steps
# (generation, NLI) are cached (file names: see common/utils.py): calling them
# again loads from disk unless overwrite=True.
#
# Pipeline:  generations -> NLI matrices -> scores + labels -> evaluation table
#
# DATA CONTRACT
#   GenerationRecord (dict, one per question, saved as one jsonl line):
#     "id", "question", "context", "answers"   copied from QAExample (common/data.py)
#     "dataset":    str                        e.g. "trivia_qa"
#     "model":      str                        cfg["short_name"]
#     "prompt":     str                        output of build_prompt
#     "target":     Response                   greedy (common/generation.py)
#     "references": list[Response]             generation order, len <= n_references,
#                                              may contain duplicates
#
#   NLIRecord (dict, one per question, list saved with pickle):
#     "id":        str
#     "texts":     list[str]        M unique responses = deduplicate([target] + references);
#                                   texts[0] is ALWAYS the greedy target
#     "logprobs":  np.ndarray float64 (M,)   Response["logprob"] of each unique text
#     "lengths":   np.ndarray int64   (M,)   Response["n_tokens"]
#     "counts":    np.ndarray int64   (M,)   occurrences in [target] + references
#     "nli":       np.ndarray float32 (M, M, 3)   NLI matrix (common/nli.py)
#     "nli_model": str
#   NLI records are in the same order as the GenerationRecords (same ids).
#
#   Scores DataFrame (one row per (question, unique response)):
#     question_id  str    | dataset str | model str
#     response_idx int    index in NLIRecord["texts"]
#     is_greedy    bool   response_idx == 0
#     text         str
#     correct      int    {0, 1}  (common/correctness.py)
#     sd           float  semantic density                      (response-level)
#     deg          float  degree                                (response-level)
#     nl           float  normalized likelihood                 (response-level)
#     se, pe, ne   float  -entropy, same value for all rows of a question (question-level)
#   Every score column: higher = more confident. METHODS = ["sd", "se", "pe", "ne", "nl", "deg"]
#   (module constant).
#
#   Evaluation DataFrame: common/metrics.results_table columns
#     (method, auroc, aupr, auroc_low, auroc_high, n, accuracy)
#     + "model", "dataset" columns when several runs are concatenated.
#
#   Ablation DataFrame (long format, one row per (param value, method)):
#     <param>     the varied parameter: "m", "nli_model" or "temperature"
#     method      str
#     auroc_mean, auroc_std, aupr_mean, aupr_std   float (std = 0 if one repeat)
#
# To implement:
#   - get_generations(cfg: dict, dataset: str, overwrite: bool = False)
#         -> list[GenerationRecord]
#       Loads questions (common/data.py), loads the LLM, generates target +
#       references for each question (common/generation.py). Cached as jsonl.
#
#   - get_nli_matrices(cfg: dict, dataset: str, generations: list[GenerationRecord],
#                      nli_model: str | None = None, overwrite: bool = False)
#         -> list[NLIRecord]
#       For each question: deduplicate([target] + references), then pairwise_probs
#       (common/nli.py). nli_model defaults to cfg["nli_model"]. Cached per NLI model.
#
#   - compute_scores(cfg: dict, generations: list[GenerationRecord],
#                    nli_records: list[NLIRecord]) -> pd.DataFrame
#       Scores DataFrame. Uses semantic_density.py, baselines.py, common/correctness.py.
#
#   - evaluate(scores: pd.DataFrame, methods: list[str] = METHODS,
#              greedy_only: bool = False, n_boot: int = 1000) -> pd.DataFrame
#       Evaluation DataFrame. greedy_only=False: all unique responses are targets
#       (as in the paper); True: only is_greedy rows.
#
#   - run_experiment(config_path: str, dataset: str, **overrides) -> pd.DataFrame
#       Convenience: load_config + the 3 steps above, returns the Scores DataFrame.
#
#   Sensitivity studies (results/02_sensitivity.ipynb), all return Ablation DataFrames:
#   - ablation_num_refs(generations, nli_records, m_values: list[int],
#                       n_repeats: int = 5, seed: int = 0) -> pd.DataFrame
#       No new generation / NLI: for each question keep index 0 (greedy) + (m-1)
#       random other unique responses, take the NLI sub-matrix, recompute SD and SE,
#       evaluate on the kept responses. param column = "m".
#   - ablation_nli_model(cfg: dict, dataset: str, nli_models: list[str]) -> pd.DataFrame
#       Reuses cached generations, recomputes NLI with each model. param = "nli_model".
#   - ablation_temperature(cfg: dict, dataset: str, temperatures: list[float]) -> pd.DataFrame
#       Re-generates with sampling at each temperature (new cache entries via run_name).
#       param = "temperature".
#
#   - high_density_errors(scores: pd.DataFrame, generations: list[GenerationRecord],
#                         threshold: float = 0.9) -> pd.DataFrame
#       Rows with correct == 0 and sd > threshold. Columns:
#       question_id, question, answers, text, sd ("does high density guarantee correctness?").
# =============================================================================
