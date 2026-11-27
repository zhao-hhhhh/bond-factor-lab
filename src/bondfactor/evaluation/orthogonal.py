"""Incremental information after orthogonalization.

A dozen growth factors built from PMI, social financing and M1 are close to
collinear; their individual ICs overstate how much *new* information each one
carries. This module residualizes factors sequentially (Gram-Schmidt) and reports
the IC that survives, so a factor is only credited for its marginal signal.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bondfactor.processing.orthogonalize import gram_schmidt

__all__ = ["incremental_ic", "vif_table"]


def _zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=0)
    std = frame.std(axis=0, ddof=0).replace(0.0, np.nan)
    return (frame - mean) / std


def incremental_ic(
    factors: pd.DataFrame,
    forward_returns: pd.Series,
    *,
    order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Raw vs orthogonalized IC for each factor.

    Parameters
    ----------
    factors:
        ``date × factor`` matrix; rows with any missing value are dropped.
    forward_returns:
        Forward return aligned to ``factors.index``.
    order:
        Orthogonalization order. Defaults to descending absolute raw IC, i.e.
        the strongest factor keeps its full signal and the rest are credited
        only with what they add.
    """

    frame = factors.replace([np.inf, -np.inf], np.nan).dropna()
    forward = pd.to_numeric(forward_returns, errors="coerce").reindex(frame.index).dropna()
    frame = frame.loc[forward.index]
    if frame.empty or frame.shape[1] == 0:
        return pd.DataFrame(columns=["factor", "ic_raw", "ic_orth", "retention"])

    standardized = _zscore(frame)
    raw = {
        column: float(spearmanr(standardized[column], forward).statistic)
        for column in standardized.columns
    }

    if order is None:
        order = sorted(raw, key=lambda name: (-abs(raw[name]), name))
    index_order = [list(standardized.columns).index(name) for name in order]
    # Keep residual scale: row-normalising a degenerate residual would turn
    # floating-point dust into a unit-variance series with a spurious IC.
    orthogonal = gram_schmidt(standardized, order=index_order, normalize=False)

    rows = []
    for column in standardized.columns:
        residual = orthogonal[column]
        orth_ic = (
            0.0
            if float(residual.std()) < 1e-10
            else float(spearmanr(residual, forward).statistic)
        )
        rows.append(
            {
                "factor": column,
                "ic_raw": raw[column],
                "ic_orth": orth_ic,
                "retention": orth_ic / raw[column] if raw[column] not in (0.0, np.nan) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("ic_raw", key=lambda series: series.abs(), ascending=False).reset_index(drop=True)


def vif_table(factors: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factors with a human-readable severity label."""

    frame = factors.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty or frame.shape[1] < 2:
        return pd.DataFrame(columns=["factor", "vif", "severity"])

    values = _zscore(frame).to_numpy(dtype=float)
    rows = []
    for position, column in enumerate(frame.columns):
        y = values[:, position]
        others = np.delete(values, position, axis=1)
        design = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ beta
        ss_res = float(residual @ residual)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2)
        severity = "high" if vif >= 10 else ("moderate" if vif >= 5 else "low")
        rows.append({"factor": column, "vif": vif, "severity": severity})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
