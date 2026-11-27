"""Compatibility helpers for upstream APIs."""

from __future__ import annotations

import time
from collections.abc import Callable
from types import ModuleType
from typing import Any

__all__ = ["resolve_attr", "with_retries"]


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


def with_retries[T](
    func: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Call ``func`` with exponential backoff.

    ChinaBond and ChinaMoney endpoints intermittently drop TLS connections;
    retrying the same month is safe because every request is idempotent.
    """

    last_error: BaseException | None = None
    for attempt in range(attempts):
        try:
            return func()
        except exceptions as error:  # noqa: PERF203 - retry loop is deliberate
            last_error = error
            if attempt == attempts - 1:
                break
            time.sleep(base_delay * (2**attempt))
    assert last_error is not None
    raise last_error
