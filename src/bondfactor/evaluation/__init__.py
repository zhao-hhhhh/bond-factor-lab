"""Factor evaluation: cross-sectional, time-series, stability, multiple testing."""

from __future__ import annotations

from .cross_section import build_price_panel, evaluate_cross_section
from .multiple_testing import benjamini_hochberg, benjamini_hochberg_qvalues, deflated_sharpe
from .orthogonal import incremental_ic, vif_table
from .regimes import bond_regime, ic_by_regime
from .stability import information_half_life, period_ic, signal_decay, walk_forward_timing
from .time_series import newey_west_tstat, summarize_time_series, ts_ic

__all__ = [
    "build_price_panel",
    "bond_regime",
    "ic_by_regime",
    "incremental_ic",
    "vif_table",
    "period_ic",
    "signal_decay",
    "walk_forward_timing",
    "information_half_life",
    "benjamini_hochberg",
    "benjamini_hochberg_qvalues",
    "deflated_sharpe",
    "evaluate_cross_section",
    "ts_ic",
    "newey_west_tstat",
    "summarize_time_series",
]
