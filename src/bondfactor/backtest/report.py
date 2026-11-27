"""Performance metrics for return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["performance_summary", "max_drawdown"]


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of a compounded NAV (negative number)."""

    if returns.empty:
        return float("nan")
    nav = (1.0 + returns.fillna(0.0)).cumprod()
    peak = nav.cummax()
    drawdown = nav / peak - 1.0
    return float(drawdown.min())


def performance_summary(returns: pd.Series, *, periods_per_year: int = 252) -> dict[str, float]:
    """Annualized return/vol, Sharpe, Sortino, drawdown and hit rate."""

    series = pd.to_numeric(returns, errors="coerce").dropna()
    n = len(series)
    if n == 0:
        return {
            "annualized_return": float("nan"),
            "annualized_vol": float("nan"),
            "sharpe": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "hit_rate": float("nan"),
            "n_periods": 0,
        }

    total_return = float((1.0 + series).prod() - 1.0)
    annualized_return = float((1.0 + total_return) ** (periods_per_year / n) - 1.0)
    annualized_vol = float(series.std(ddof=0) * np.sqrt(periods_per_year))
    sharpe = float(series.mean() / series.std(ddof=0) * np.sqrt(periods_per_year)) if series.std(ddof=0) > 0 else float("nan")
    downside = series[series < 0]
    downside_vol = float(downside.std(ddof=0) * np.sqrt(periods_per_year)) if len(downside) else float("nan")
    sortino = float(series.mean() * periods_per_year / downside_vol) if downside_vol and downside_vol > 0 else float("nan")
    drawdown = max_drawdown(series)
    calmar = float(annualized_return / abs(drawdown)) if drawdown < 0 else float("nan")

    return {
        "annualized_return": annualized_return,
        "annualized_vol": annualized_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": drawdown,
        "calmar": calmar,
        "hit_rate": float((series > 0).mean()),
        "n_periods": n,
    }
