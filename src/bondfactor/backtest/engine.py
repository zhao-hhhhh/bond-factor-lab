"""A small, explicit vectorized backtest engine.

The engine is deliberately generic: it consumes an asset-return matrix and a
weight matrix. It does **not** model margin, contract multipliers, settlement
or liquidity; strategy modules are responsible for converting bonds/futures
into notional weights and for applying universe filters.

Timing rule: a weight decided at the close of day ``t`` earns the return of
``t + execution_lag``. The default ``execution_lag=1`` means T+1 execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from bondfactor.backtest.costs import transaction_cost
from bondfactor.backtest.report import performance_summary

__all__ = ["BacktestConfig", "BacktestResult", "run_weight_backtest"]


@dataclass
class BacktestConfig:
    cost_bp: float = 10.0
    execution_lag: int = 1
    periods_per_year: int = 252
    risk_free_rate: float = 0.0


@dataclass
class BacktestResult:
    returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    nav: pd.Series
    stats: dict[str, float] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "gross_return": self.gross_returns,
                "net_return": self.returns,
                "turnover": self.turnover,
                "nav": self.nav,
            }
        )


def run_weight_backtest(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a weight-based backtest on a wide return matrix."""

    config = config or BacktestConfig()
    if config.execution_lag < 0:
        raise ValueError("execution_lag must be non-negative")

    assets = returns.columns.intersection(weights.columns)
    if len(assets) == 0:
        raise ValueError("returns and weights have no overlapping assets")

    ret = returns[assets].fillna(0.0).sort_index()
    w = weights[assets].reindex(ret.index).fillna(0.0)

    executable = w.shift(config.execution_lag).fillna(0.0)
    gross = (executable * ret).sum(axis=1)

    turnover = executable.diff().abs().sum(axis=1)
    if len(turnover):
        turnover.iloc[0] = executable.iloc[0].abs().sum()

    cost = transaction_cost(turnover, cost_bp=config.cost_bp)
    net = gross - cost
    nav = (1.0 + net).cumprod()

    stats = performance_summary(net, periods_per_year=config.periods_per_year)
    stats["average_turnover"] = float(turnover.mean()) if len(turnover) else 0.0
    stats["total_cost"] = float(cost.sum())

    return BacktestResult(
        returns=net,
        gross_returns=gross,
        turnover=turnover,
        nav=nav,
        stats=stats,
    )
