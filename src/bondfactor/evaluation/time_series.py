"""Time-series signal diagnostics for curve, funding and futures-timing factors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = ["ts_ic", "newey_west_tstat", "hit_rate", "rolling_ic", "TimeSeriesSummary", "summarize_time_series"]


def _align(signal: pd.Series, forward_returns: pd.Series) -> pd.DataFrame:
    frame = pd.concat(
        [pd.to_numeric(signal, errors="coerce").rename("signal"),
         pd.to_numeric(forward_returns, errors="coerce").rename("forward_return")],
        axis=1,
    )
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def ts_ic(signal: pd.Series, forward_returns: pd.Series) -> float:
    """Spearman rank correlation between a signal and forward returns."""

    frame = _align(signal, forward_returns)
    if len(frame) < 3:
        return float("nan")
    return float(spearmanr(frame["signal"], frame["forward_return"]).statistic)


def newey_west_tstat(values: pd.Series | np.ndarray, *, lags: int | None = None) -> float:
    """Newey-West (HAC) t-statistic for the mean of a series."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    n = len(array)
    if n < 3:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    centered = array - array.mean()
    gamma0 = float(centered @ centered) / n
    variance = gamma0
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = float(centered[lag:] @ centered[:-lag]) / n
        variance += 2.0 * weight * gamma
    if variance <= 0:
        return float("nan")
    return float(array.mean() / np.sqrt(variance / n))


def hit_rate(signal: pd.Series, forward_returns: pd.Series) -> float:
    """Share of periods where the signal's sign matches the forward return."""

    frame = _align(signal, forward_returns)
    directional = frame[frame["signal"].ne(0) & frame["forward_return"].ne(0)]
    if directional.empty:
        return float("nan")
    return float((np.sign(directional["signal"]) == np.sign(directional["forward_return"])).mean())


def rolling_ic(signal: pd.Series, forward_returns: pd.Series, *, window: int = 60) -> pd.Series:
    """Rolling Spearman IC, useful for stability checks and HAC inference."""

    frame = _align(signal, forward_returns)
    if frame.empty:
        return pd.Series(dtype=float)

    values = frame.to_numpy(dtype=float)
    output = np.full(len(values), np.nan)
    for index in range(window - 1, len(values)):
        chunk = values[index - window + 1 : index + 1]
        if len(chunk) < 5:
            continue
        output[index] = spearmanr(chunk[:, 0], chunk[:, 1]).statistic
    return pd.Series(output, index=frame.index)


@dataclass
class TimeSeriesSummary:
    ic: float
    ic_tstat: float
    hit_rate: float
    n_obs: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "ic": self.ic,
            "ic_tstat": self.ic_tstat,
            "hit_rate": self.hit_rate,
            "n_obs": self.n_obs,
        }


def summarize_time_series(
    signal: pd.Series,
    forward_returns: pd.Series,
    *,
    window: int = 60,
    lags: int | None = None,
) -> TimeSeriesSummary:
    frame = _align(signal, forward_returns)
    overall_ic = ts_ic(frame["signal"], frame["forward_return"])
    ric = rolling_ic(frame["signal"], frame["forward_return"], window=window)
    return TimeSeriesSummary(
        ic=overall_ic,
        ic_tstat=newey_west_tstat(ric.dropna(), lags=lags),
        hit_rate=hit_rate(frame["signal"], frame["forward_return"]),
        n_obs=len(frame),
    )
