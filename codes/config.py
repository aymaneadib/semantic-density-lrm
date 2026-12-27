"""Configuration files, random seeds and cache file names.

A configuration is a flat dict: the keys of configs/base.yaml, updated with the
keys of a model config (e.g. configs/reimplementation/llama3_8b.yaml).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def resolve_path(path: str | Path) -> Path:
    """Relative paths are taken from the repository root, wherever the code is run from
    (scripts at the root, notebooks in results/)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path, base: str | Path = BASE_CONFIG, **overrides) -> dict:
    """Load configs/base.yaml, update it with the config at `path`, then with `overrides`.

    Overrides must be existing keys, so that a typo raises an error instead of
    being silently ignored: load_config(path, n_questions=100).
    """
    cfg = _read_yaml(resolve_path(base))
    cfg.update(_read_yaml(resolve_path(path)))
    unknown = sorted(set(overrides) - set(cfg))
    if unknown:
        raise KeyError(f"Unknown config keys: {unknown}")
    cfg.update(overrides)
    return cfg


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_name(cfg: dict, dataset: str) -> str:
    """Name of a (model, dataset, generation setting) run, used in cache file names.

    e.g. "llama3-8b_trivia_qa_diverse_beam" or "llama3-8b_sciq_sampling_T0.5".
    """
    name = f"{cfg['short_name']}_{dataset}_{cfg['sampling_method']}"
    if cfg["sampling_method"] == "sampling":
        name += f"_T{cfg['temperature']}"
        if cfg["top_p"] != 1.0:
            name += f"_p{cfg['top_p']}"
    if cfg["n_references"] != 10:
        name += f"_M{cfg['n_references']}"
    return name


def cache_path(cfg: dict, dataset: str, kind: str, ext: str) -> Path:
    """{cache_dir}/{run_name}__{kind}.{ext}, creating the cache folder if needed."""
    folder = resolve_path(cfg["cache_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{run_name(cfg, dataset)}__{kind}.{ext}"


def short_model_name(model_name: str) -> str:
    """'microsoft/deberta-large-mnli' -> 'deberta-large-mnli' (used in file names)."""
    return model_name.rstrip("/").split("/")[-1]
