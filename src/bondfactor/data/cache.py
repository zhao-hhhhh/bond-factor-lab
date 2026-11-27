"""Local parquet cache for market data.

Every cached frame is keyed by a namespace plus a hash of its parameters, so
re-running a notebook does not re-hit ChinaMoney / ChinaBond / CFFEX endpoints.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from bondfactor.config import cache_dir

__all__ = ["cache_dir", "cache_file", "cached_frame", "clear_cache"]


def _key_digest(key: str | dict[str, Any]) -> str:
    payload = key if isinstance(key, str) else json.dumps(key, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def cache_file(namespace: str, key: str | dict[str, Any], suffix: str = ".parquet") -> Path:
    """Return the cache path for a namespace/key pair, creating the directory."""

    directory = cache_dir() / namespace
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{_key_digest(key)}{suffix}"


def cached_frame(
    namespace: str,
    key: str | dict[str, Any],
    loader: Callable[[], pd.DataFrame],
    *,
    force: bool = False,
    ttl_days: float | None = None,
) -> pd.DataFrame:
    """Load a frame from cache or compute it with ``loader`` and persist it.

    Parameters
    ----------
    namespace:
        Logical dataset name, e.g. ``"cffex_daily"``.
    key:
        Parameters that uniquely identify the request.
    loader:
        Callable returning a pandas DataFrame with a flat schema.
    force:
        Bypass an existing cache entry.
    ttl_days:
        Optional freshness window. ``None`` means never expire.
    """

    path = cache_file(namespace, key)
    if path.exists() and not force:
        fresh = ttl_days is None or (time.time() - path.stat().st_mtime) < ttl_days * 86400
        if fresh:
            return pd.read_parquet(path)

    frame = loader()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"loader for {namespace!r} must return a DataFrame")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def clear_cache(namespace: str | None = None) -> None:
    """Remove one namespace (or the entire cache) from disk."""

    target = cache_dir() / namespace if namespace else cache_dir()
    if target.exists():
        shutil.rmtree(target)
