"""Project paths and experiment-config loading.

Every CLI in ``src/ingest`` takes ``--config configs/<name>.yaml``; this module
turns that file into a plain dict and resolves the on-disk layout around it so
the scripts never hard-code paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class Config:
    """A loaded experiment config plus the directories derived from it."""

    path: Path
    raw: dict[str, Any]

    @property
    def domain(self) -> str:
        return self.raw["domain"]

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name) or {}

    # --- per-domain directories -------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return RAW_DIR / self.domain

    @property
    def interim_dir(self) -> Path:
        return INTERIM_DIR / self.domain

    @property
    def processed_dir(self) -> Path:
        return PROCESSED_DIR / self.domain

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.interim_dir, self.processed_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike[str]) -> Config:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open() as fh:
        raw = yaml.safe_load(fh)
    if not raw or "domain" not in raw:
        raise ValueError(f"{p} is missing a top-level 'domain' key")
    cfg = Config(path=p, raw=raw)
    cfg.ensure_dirs()
    return cfg
