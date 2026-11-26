# =============================================================================
# utils.py — Shared utilities (reproducibility, configs, caching)
# -----------------------------------------------------------------------------
# Role: everything that is not specific to the method but is used everywhere.
# Expensive outputs (generations, NLI matrices) are cached on disk in
# cfg["cache_dir"] (gitignored), so that re-running a notebook cell is cheap.
#
# DATA CONTRACT
#   cfg (dict): exactly the keys of configs/base.yaml + the keys of the model
#       config (short_name, chat_template, ...). No other key names are invented
#       elsewhere: if a new parameter is needed, add it to base.yaml first.
#
#   run_name format (string, used in every cache file name):
#       "{short_name}_{dataset}_{sampling_method}"                  if diverse_beam
#       "{short_name}_{dataset}_{sampling_method}_T{temperature}"   if sampling
#       e.g. "llama3-8b_trivia_qa_diverse_beam", "llama3-8b_sciq_sampling_T0.5"
#
#   cache files: "{cache_dir}/{run_name}__{kind}.{ext}" with
#       kind = "generations"         ext = "jsonl"  (list[GenerationRecord])
#       kind = "nli-{nli_short}"     ext = "pkl"    (list[NLIRecord], pickle)
#       kind = "scores-{nli_short}"  ext = "csv"    (Scores DataFrame, optional)
#       nli_short = model name after the last "/", e.g. "deberta-large-mnli"
#
# To implement:
#   - set_seed(seed: int) -> None
#       Seeds random, numpy and torch (CPU + CUDA) for reproducibility.
#
#   - load_config(path: str, base: str = "configs/base.yaml",
#                 **overrides) -> dict
#       Loads configs/base.yaml, then the file at `path`, and merges them (keys of
#       `path` override base, one-level merge), then applies keyword overrides
#       (e.g. load_config(..., temperature=0.5) from a notebook).
#       Raises KeyError on an override key that is not in the merged config.
#
#   - save_jsonl(records: list[dict], path: str) -> None
#   - load_jsonl(path: str) -> list[dict]
#       Read / write a JSON Lines file (one record per line, UTF-8).
#
#   - run_name(cfg: dict, dataset: str) -> str          (format above)
#
#   - nli_short_name(nli_model: str) -> str             (format above)
#
#   - cache_path(cfg: dict, dataset: str, kind: str, ext: str) -> str
#       Builds the path above and creates cache_dir if needed.
# =============================================================================
