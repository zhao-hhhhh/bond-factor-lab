"""Vectorized backtesting."""

from __future__ import annotations

from .engine import BacktestConfig, BacktestResult, run_weight_backtest
from .report import performance_summary

__all__ = ["BacktestConfig", "BacktestResult", "run_weight_backtest", "performance_summary"]
