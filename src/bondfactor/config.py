"""Project configuration and filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
# Samples live in the repository (not the installed package): they are for
# offline tests and demos, not for redistribution with the wheel.
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def cache_dir() -> Path:
    """Return the cache directory.

    Override with ``BONDFACTOR_CACHE``. Defaults to ``~/.cache/bondfactor`` so
    that installed packages do not write into the repository.
    """

    env = os.environ.get("BONDFACTOR_CACHE")
    path = Path(env).expanduser() if env else Path.home() / ".cache" / "bondfactor"
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_data_dir() -> Path:
    """Default working data directory inside the repository (gitignored)."""

    path = REPO_ROOT / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config file, or return an empty dict."""

    if path is None:
        return {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
