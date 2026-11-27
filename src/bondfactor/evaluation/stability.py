"""Factor stability diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["subperiod_ic", "factor_correlation", "variance_inflation_factors"]


def subperiod_ic(ic_series: pd.Series, *, freq: str = "YE") -> pd.DataFrame:
    """Mean IC by calendar subperiod (default year)."""

    series = pd.to_numeric(ic_series, errors="coerce").dropna()
    if series.empty:
        return pd.DataFrame(columns=["period", "mean_ic", "n_obs"])
    grouped = series.groupby(series.index.to_period(freq))
    return pd.DataFrame(
        {
            "period": [str(period) for period in grouped.mean().index],
            "mean_ic": grouped.mean().to_numpy(),
            "n_obs": grouped.count().to_numpy(),
        }
    )


def factor_correlation(factors: pd.DataFrame, *, method: str = "spearman") -> pd.DataFrame:
    """Correlation matrix of factor columns (pairwise complete observations)."""

    return factors.corr(method=method)


def variance_inflation_factors(factors: pd.DataFrame) -> pd.Series:
    """Variance inflation factor for each factor column."""

    frame = factors.replace([np.inf, -np.inf], np.nan).dropna()
    output: dict[str, float] = {}
    for column in frame.columns:
        y = frame[column].to_numpy(dtype=float)
        others = frame.drop(columns=[column]).to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ beta
        ss_res = float(residual @ residual)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        output[column] = float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(output, name="vif")


def period_ic(
    signal: pd.Series,
    forward_returns: pd.Series,
    *,
    freq: str = "Y",
) -> pd.DataFrame:
    """Spearman IC computed separately in each calendar period.

    Pooled IC hides regime dependence: a factor that is +0.3 in three years and
    -0.4 in the next can still print a healthy full-sample t-statistic.
    """

    from scipy.stats import spearmanr

    frame = pd.concat(
        [pd.to_numeric(signal, errors="coerce").rename("signal"),
         pd.to_numeric(forward_returns, errors="coerce").rename("forward")],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return pd.DataFrame(columns=["period", "ic", "n_obs"])

    rows = []
    for period, group in frame.groupby(frame.index.to_period(freq)):
        if len(group) < 10:
            continue
        rows.append(
            {
                "period": str(period),
                "ic": float(spearmanr(group["signal"], group["forward"]).statistic),
                "n_obs": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def walk_forward_timing(
    signal: pd.Series,
    forward_returns: pd.Series,
    *,
    train: int = 504,
    step: int = 63,
) -> dict[str, float]:
    """Out-of-sample timing test with the direction estimated on past data only.

    At every re-estimation point the sign of the signal is taken from the
    in-sample Spearman IC of the previous ``train`` observations, then applied to
    the next ``step`` observations. Returns the OOS timing mean, t-statistic and
    the share of blocks whose direction matched the full-sample direction.
    """

    from bondfactor.evaluation.time_series import newey_west_tstat

    frame = pd.concat(
        [pd.to_numeric(signal, errors="coerce").rename("signal"),
         pd.to_numeric(forward_returns, errors="coerce").rename("forward")],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < train + step:
        return {"oos_mean": float("nan"), "oos_tstat": float("nan"), "blocks": 0,
                "direction_agreement": float("nan")}

    from scipy.stats import spearmanr

    timed: list[float] = []
    directions: list[float] = []
    values = frame.to_numpy(dtype=float)
    for start in range(train, len(values) - step + 1, step):
        history = values[start - train : start]
        current = values[start : start + step]
        ic = spearmanr(history[:, 0], history[:, 1]).statistic
        if not np.isfinite(ic) or ic == 0:
            continue
        direction = float(np.sign(ic))
        directions.append(direction)
        timed.extend((np.sign(current[:, 0]) * direction * current[:, 1]).tolist())

    if not timed:
        return {"oos_mean": float("nan"), "oos_tstat": float("nan"), "blocks": 0,
                "direction_agreement": float("nan")}

    timed_array = np.asarray(timed, dtype=float)
    full_ic = spearmanr(values[:, 0], values[:, 1]).statistic
    agreement = float(np.mean([np.sign(direction) == np.sign(full_ic) for direction in directions]))
    return {
        "oos_mean": float(timed_array.mean()),
        "oos_tstat": float(newey_west_tstat(timed_array, lags=step)),
        "blocks": len(directions),
        "direction_agreement": agreement,
    }


def signal_decay(
    signal: pd.Series,
    prices: pd.Series,
    *,
    horizons: tuple[int, ...] = (1, 5, 10, 20, 60, 120),
) -> pd.DataFrame:
    """IC by forward horizon — how fast a signal's information decays."""

    from scipy.stats import spearmanr

    rows = []
    for horizon in horizons:
        forward = prices.shift(-horizon) / prices - 1.0
        frame = pd.concat([signal.rename("signal"), forward.rename("forward")], axis=1).dropna()
        if len(frame) < 20:
            continue
        rows.append(
            {
                "horizon": horizon,
                "ic": float(spearmanr(frame["signal"], frame["forward"]).statistic),
                "n_obs": int(len(frame)),
            }
        )
    return pd.DataFrame(rows)


def information_half_life(decay: pd.DataFrame, *, column: str = "ic") -> float:
    """First horizon *after the peak* at which ``|IC|`` falls to half its peak.

    Returns ``inf`` when the signal does not decay inside the tested horizons and
    NaN when the decay table is empty. Using the post-peak segment matters:
    a noise-level IC at 1 day would otherwise be mis-read as an instant decay.
    """

    if decay is None or decay.empty or column not in decay.columns:
        return float("nan")
    values = decay[["horizon", column]].dropna().sort_values("horizon")
    if values.empty:
        return float("nan")
    absolute = values[column].abs()
    peak = float(absolute.max())
    if peak == 0:
        return float("nan")
    peak_horizon = float(values.loc[absolute.idxmax(), "horizon"])
    after = values[values["horizon"] > peak_horizon]
    below = after[after[column].abs() <= peak / 2.0]
    return float(below["horizon"].iloc[0]) if not below.empty else float("inf")


def peak_decay_horizon(decay: pd.DataFrame, *, column: str = "ic") -> float:
    """Horizon with the largest absolute IC."""

    if decay is None or decay.empty or column not in decay.columns:
        return float("nan")
    values = decay[["horizon", column]].dropna()
    if values.empty:
        return float("nan")
    return float(values.loc[values[column].abs().idxmax(), "horizon"])
