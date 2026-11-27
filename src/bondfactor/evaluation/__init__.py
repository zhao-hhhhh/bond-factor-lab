"""Factor evaluation: cross-sectional, time-series, stability, multiple testing."""

from __future__ import annotations

from .cross_section import build_price_panel, evaluate_cross_section
from .multiple_testing import benjamini_hochberg, benjamini_hochberg_qvalues, deflated_sharpe
from .time_series import newey_west_tstat, summarize_time_series, ts_ic

__all__ = [
    "build_price_panel",
    "benjamini_hochberg",
    "benjamini_hochberg_qvalues",
    "deflated_sharpe",
    "evaluate_cross_section",
    "ts_ic",
    "newey_west_tstat",
    "summarize_time_series",
]
