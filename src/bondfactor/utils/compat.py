"""Compatibility helpers for upstream API renames."""

from __future__ import annotations

from types import ModuleType
from typing import Any

__all__ = ["resolve_attr"]


def resolve_attr(module: ModuleType | Any, *names: str) -> Any:
    """Return the first attribute that exists, supporting akshare renames.

    akshare raises a descriptive ``AttributeError`` from ``__getattr__`` for
    retired names, so ``getattr(..., default)`` is the right probe.
    """

    for name in names:
        value = getattr(module, name, None)
        if value is not None:
            return value
    raise AttributeError(f"none of {names!r} found on {getattr(module, '__name__', module)!r}")
