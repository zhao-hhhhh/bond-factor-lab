"""Factor registry.

Every factor is described by a ``FactorSpec`` and registered by name. The
registry is the single source of truth for metadata used by notebooks,
evaluation, and documentation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

__all__ = ["FactorSpec", "FACTOR_REGISTRY", "register", "get_factor", "list_factors"]


@dataclass(frozen=True)
class FactorSpec:
    name: str
    category: str
    description: str
    direction: int
    priority: str = "P0"
    frequency: str = "D"
    required_fields: tuple[str, ...] = field(default_factory=tuple)
    compute: Callable[..., pd.DataFrame] | None = None

    def __post_init__(self) -> None:
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")
        if self.priority not in ("P0", "P1", "P2"):
            raise ValueError("priority must be P0, P1 or P2")


FACTOR_REGISTRY: dict[str, FactorSpec] = {}


def register(
    spec: FactorSpec | None = None,
    **kwargs: Any,
) -> Callable[[Callable[..., pd.DataFrame]], Callable[..., pd.DataFrame]] | FactorSpec:
    """Register a factor.

    Usable directly::

        register(FactorSpec(name="carry", ...))

    or as a decorator::

        @register(name="carry", category="curve", description="...", direction=1)
        def compute(ctx): ...
    """

    if spec is not None:
        FACTOR_REGISTRY[spec.name] = spec
        return spec

    def decorator(func: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        factor_spec = FactorSpec(compute=func, **kwargs)
        FACTOR_REGISTRY[factor_spec.name] = factor_spec
        return func

    return decorator


def get_factor(name: str) -> FactorSpec:
    try:
        return FACTOR_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown factor {name!r}; registered: {sorted(FACTOR_REGISTRY)}") from exc


def list_factors(*, category: str | None = None, priority: str | None = None) -> pd.DataFrame:
    """Return a metadata table of registered factors."""

    rows = []
    for spec in FACTOR_REGISTRY.values():
        if category is not None and spec.category != category:
            continue
        if priority is not None and spec.priority != priority:
            continue
        rows.append(
            {
                "name": spec.name,
                "category": spec.category,
                "direction": spec.direction,
                "priority": spec.priority,
                "frequency": spec.frequency,
                "required_fields": ", ".join(spec.required_fields),
                "description": spec.description,
            }
        )
    return pd.DataFrame(rows).sort_values(["priority", "category", "name"]).reset_index(drop=True)
