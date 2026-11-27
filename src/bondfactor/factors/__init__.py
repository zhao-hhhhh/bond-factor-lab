"""Bond factor library and registry."""

from __future__ import annotations

# Importing the modules registers their FactorSpec entries.
from . import curve, futures_ts, liquidity, macro, momentum, panel, relative_value  # noqa: E402,F401
from .context import FactorContext
from .registry import FactorSpec, get_factor, list_factors, register

__all__ = [
    "FactorContext",
    "FactorSpec",
    "register",
    "get_factor",
    "list_factors",
]
