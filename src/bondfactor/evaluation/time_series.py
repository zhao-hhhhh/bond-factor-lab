"""Time-series signal diagnostics for curve, funding and futures-timing factors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

__all__ = [
    "ts_ic",
    "newey_west_tstat",
    "hit_rate",
    "rolling_ic",
    "TimeSeriesSummary",
    "summarize_time_series",
    "forward_return_panel",
    "timing_stats",
    "evaluate_factor_long",
]

TRADING_DAYS = 252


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


def forward_return_panel(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward ``horizon``-day simple returns for a ``date × asset`` price panel."""

    return prices.shift(-horizon) / prices - 1.0


def timing_stats(
    signal: pd.Series,
    forward_returns: pd.Series,
    *,
    horizon: int,
    direction: int = 1,
) -> dict[str, float]:
    """IC, hit rate and HAC t-stat for a time-series timing signal.

    ``direction`` flips the signal so that a positive value always means a
    bullish view. The t-statistic is computed on ``sign(signal) × forward
    return`` with Newey-West lags equal to the horizon, which accounts for the
    overlap in multi-day forward returns.
    """

    raw = _align(signal, forward_returns)
    if len(raw) < 10:
        return {"ic": float("nan"), "hit_rate": float("nan"), "timing_tstat": float("nan"),
                "ann_return": float("nan"), "sharpe": float("nan"), "n_obs": float(len(raw))}

    # ``ic`` keeps the factor's natural sign; a sign flip under direction=-1 is
    # the evidence that the registered direction is right. Every other metric is
    # direction-adjusted so that positive always means "works as registered".
    timed = np.sign(direction) * raw["signal"]
    timed = np.sign(timed) * raw["forward_return"]
    scale = TRADING_DAYS / max(horizon, 1)
    ann_return = float(timed.mean() * scale)
    vol = float(timed.std(ddof=1) * np.sqrt(scale))
    return {
        "ic": ts_ic(raw["signal"], raw["forward_return"]),
        "hit_rate": hit_rate(np.sign(direction) * raw["signal"], raw["forward_return"]),
        "timing_tstat": newey_west_tstat(timed, lags=max(horizon, 1)),
        "ann_return": ann_return,
        "sharpe": ann_return / vol if vol > 0 else float("nan"),
        "n_obs": float(len(raw)),
    }


def evaluate_factor_long(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 5, 20),
    use_registry_direction: bool = True,
) -> pd.DataFrame:
    """Evaluate every ``(factor, asset, horizon)`` in a canonical long factor frame.

    ``prices`` is a ``date × asset`` panel of roll-adjusted futures prices.
    Returns one row per combination, sorted by the absolute timing t-statistic.
    """

    from bondfactor.factors.registry import FACTOR_REGISTRY

    columns = ["factor", "asset", "horizon", "n_obs", "ic", "hit_rate", "timing_tstat", "ann_return", "sharpe"]
    if long is None or long.empty or prices is None or prices.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    for factor_name, group in long.groupby("factor", sort=True):
        wide = group.pivot_table(index="date", columns="asset", values="value", aggfunc="last").sort_index()
        spec = FACTOR_REGISTRY.get(factor_name)
        direction = spec.direction if (use_registry_direction and spec is not None) else 1
        if direction == 0:
            direction = 1
        for asset in wide.columns:
            if asset not in prices.columns:
                continue
            asset_prices = prices[asset].astype(float)
            for horizon in horizons:
                forward = asset_prices.shift(-horizon) / asset_prices - 1.0
                stats = timing_stats(wide[asset], forward, horizon=horizon, direction=direction)
                rows.append({"factor": factor_name, "asset": asset, "horizon": horizon, **stats})

    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        return result
    result["abs_t"] = result["timing_tstat"].abs()
    return result.sort_values(["abs_t", "factor"], ascending=False).drop(columns="abs_t").reset_index(drop=True)
