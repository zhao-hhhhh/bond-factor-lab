"""Cheapest-to-deliver (CTD) analytics for treasury futures."""

from __future__ import annotations

import pandas as pd

from bondfactor.instruments.conversion import basis, carry, irr, net_basis

__all__ = ["bond_futures_metrics", "select_ctd"]


def bond_futures_metrics(
    deliverables: pd.DataFrame,
    futures_price: float,
    *,
    repo_rate: float,
) -> pd.DataFrame:
    """Compute basis, carry, net basis and IRR for each deliverable bond.

    Required columns: ``bond_code, clean_price, dirty_price,
    accrued_interest_start, accrued_interest_delivery, conversion_factor,
    days_to_delivery``.
    """

    required = {
        "bond_code",
        "clean_price",
        "dirty_price",
        "accrued_interest_start",
        "accrued_interest_delivery",
        "conversion_factor",
        "days_to_delivery",
    }
    missing = required - set(deliverables.columns)
    if missing:
        raise ValueError(f"deliverables missing columns: {sorted(missing)}")

    df = deliverables.copy()
    df["gross_basis"] = [
        basis(clean, futures_price, cf)
        for clean, cf in zip(df["clean_price"], df["conversion_factor"], strict=True)
    ]
    df["carry"] = [
        carry(ai_start, ai_end, dirty, repo_rate, days)
        for ai_start, ai_end, dirty, days in zip(
            df["accrued_interest_start"],
            df["accrued_interest_delivery"],
            df["dirty_price"],
            df["days_to_delivery"],
            strict=True,
        )
    ]
    df["net_basis"] = [net_basis(gross, carry_value) for gross, carry_value in zip(df["gross_basis"], df["carry"], strict=True)]
    df["irr"] = [
        irr(futures_price, cf, ai_end, dirty, days)
        for cf, ai_end, dirty, days in zip(
            df["conversion_factor"],
            df["accrued_interest_delivery"],
            df["dirty_price"],
            df["days_to_delivery"],
            strict=True,
        )
    ]
    return df.sort_values("net_basis").reset_index(drop=True)


def select_ctd(
    deliverables: pd.DataFrame,
    futures_price: float,
    *,
    repo_rate: float,
) -> pd.Series:
    """Return the cheapest-to-deliver bond (minimum net basis)."""

    metrics = bond_futures_metrics(deliverables, futures_price, repo_rate=repo_rate)
    if metrics.empty:
        raise ValueError("no deliverable bonds supplied")
    return metrics.iloc[0]
