"""Bond-market regimes and regime-conditional factor statistics.

Sell-side China rates research evaluates signals separately in 债牛 / 震荡 / 债熊
because almost every macro factor is state-dependent. We classify each trading
day by the 60-day change in the 10Y CGB yield: yields falling sharply are a bull
regime for bonds, rising sharply a bear regime, otherwise range-bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = ["bond_regime", "REGIME_ORDER", "ic_by_regime", "regime_summary"]

REGIME_ORDER = ("bull", "range", "bear")


def bond_regime(
    y10: pd.Series,
    *,
    window: int = 60,
    threshold_bp: float = 10.0,
) -> pd.Series:
    """Label each date ``bull`` / ``range`` / ``bear``.

    ``y10`` is the 10Y government yield in **percent**. A bull regime means the
    yield fell by more than ``threshold_bp`` over ``window`` trading days, which
    is when long duration pays.
    """

    change_bp = (y10.astype(float) - y10.astype(float).shift(window)) * 100.0
    labels = pd.Series("range", index=y10.index, dtype="object")
    labels[change_bp <= -abs(threshold_bp)] = "bull"
    labels[change_bp >= abs(threshold_bp)] = "bear"
    labels[change_bp.isna()] = np.nan
    return labels.rename("regime")


def _align(signal: pd.Series, forward: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    frame = pd.concat(
        [
            pd.to_numeric(signal, errors="coerce").rename("signal"),
            pd.to_numeric(forward, errors="coerce").rename("forward"),
            regimes.rename("regime"),
        ],
        axis=1,
    )
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def ic_by_regime(
    signal: pd.Series,
    forward_returns: pd.Series,
    regimes: pd.Series,
    *,
    min_obs: int = 30,
) -> pd.DataFrame:
    """IC and hit rate inside each regime, plus the sample share."""

    frame = _align(signal, forward_returns, regimes)
    if frame.empty:
        return pd.DataFrame(columns=["regime", "ic", "hit_rate", "n_obs", "share"])

    rows = []
    for regime in REGIME_ORDER:
        group = frame[frame["regime"].eq(regime)]
        if len(group) < min_obs:
            rows.append({"regime": regime, "ic": np.nan, "hit_rate": np.nan,
                         "n_obs": len(group), "share": len(group) / len(frame)})
            continue
        ic = spearmanr(group["signal"], group["forward"]).statistic
        hit = float((np.sign(group["signal"]) == np.sign(group["forward"])).mean())
        rows.append(
            {
                "regime": regime,
                "ic": float(ic),
                "hit_rate": hit,
                "n_obs": len(group),
                "share": len(group) / len(frame),
            }
        )
    return pd.DataFrame(rows)


def regime_summary(regimes: pd.Series) -> pd.DataFrame:
    """Counts and date ranges per regime."""

    frame = pd.DataFrame({"regime": regimes.dropna()})
    if frame.empty:
        return pd.DataFrame(columns=["regime", "days", "share", "first", "last"])
    frame["date"] = frame.index
    grouped = frame.groupby("regime")
    summary = grouped.agg(days=("date", "size"), first=("date", "min"), last=("date", "max"))
    summary["share"] = summary["days"] / len(frame)
    return summary.reindex([regime for regime in REGIME_ORDER if regime in summary.index]).reset_index()
