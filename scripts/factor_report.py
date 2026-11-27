"""Build a factor evaluation report from cached data.

Example
-------
    python scripts/factor_report.py --horizon 20 --out reports/factors_20d.md

Sections
--------
1. outright factors vs futures price returns (T as the primary test asset);
2. relative-value factors vs spread returns (calendar and cross-product);
3. regime-conditional IC (bull / range / bear, classified on the 10Y yield);
4. signal decay and half-life;
5. orthogonalized incremental IC within the macro and futures blocks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from bondfactor.config import REPO_ROOT
from bondfactor.data.curves import pivot_curve
from bondfactor.data.macro import macro_wide
from bondfactor.evaluation.multiple_testing import benjamini_hochberg_qvalues
from bondfactor.evaluation.orthogonal import incremental_ic, vif_table
from bondfactor.evaluation.regimes import bond_regime, ic_by_regime, regime_summary
from bondfactor.evaluation.stability import (
    information_half_life,
    peak_decay_horizon,
    period_ic,
    signal_decay,
    walk_forward_timing,
)
from bondfactor.evaluation.time_series import evaluate_factor_long
from bondfactor.factors import futures_ts as ft
from bondfactor.factors import get_factor
from bondfactor.factors import macro as mf
from bondfactor.factors import relative_value as rv
from bondfactor.factors.context import FactorContext


def build_context(cache: Path) -> FactorContext:
    futures = pd.read_parquet(cache / "futures_daily.parquet")
    curves_path = cache / "curves_daily.parquet"
    funding_path = cache / "funding_daily.parquet"
    curves = pd.read_parquet(curves_path) if curves_path.exists() else None
    funding = pd.read_parquet(funding_path) if funding_path.exists() else None

    calendar = pd.DatetimeIndex(sorted(futures["date"].unique()))
    macro = macro_wide(pd.read_parquet(cache / "macro_panel.parquet"), calendar)
    return FactorContext(
        futures_daily=futures,
        curves=curves,
        funding=funding,
        macro=macro,
        params={"products": ("TS", "TF", "T", "TL"), "curve_name": "国债"},
    )


OUTRIGHT_FUNCTIONS = [
    # macro: classic levels
    mf.pmi_level,
    mf.pmi_momentum,
    mf.credit_impulse,
    mf.growth_composite,
    mf.inflation_surprise,
    mf.ppi_cpi_scissors,
    mf.m1_m2_gap,
    mf.real_yield_10y,
    mf.real_policy_rate,
    mf.funding_stress,
    # macro: state scores (research-anchored three pillars)
    mf.credit_state,
    mf.cpi_state,
    mf.funding_state,
    mf.three_pillar,
    # futures time series
    ft.momentum_20,
    ft.momentum_60,
    ft.reversal_5,
    ft.trend_strength,
    ft.low_volatility,
    ft.roll_yield,
    ft.roll_yield_momentum,
    ft.open_interest_momentum,
    ft.volume_ratio,
    ft.amihud_illiquidity,
]

RELATIVE_FUNCTIONS = [
    rv.calendar_carry,
    rv.calendar_mean_reversion,
    rv.pair_mean_reversion,
]

MACRO_BLOCK = [
    "macro_growth_composite",
    "macro_credit_impulse",
    "macro_m1_m2_gap",
    "macro_real_yield_10y",
    "macro_credit_state",
    "macro_cpi_state",
    "macro_funding_state",
    # macro_three_pillar is a linear combination of the three state scores, so
    # including it would make the block rank-deficient (VIF = inf).
]

FUTURES_BLOCK = [
    "fut_mom_20",
    "fut_mom_60",
    "fut_trend_strength",
    "fut_low_vol_20",
    "fut_roll_yield",
    "fut_roll_mom_5",
    "fut_oi_momentum_20",
    "fut_volume_ratio",
    "fut_amihud_20",
]


def compute(functions: list, ctx: FactorContext) -> pd.DataFrame:
    frames = []
    for function in functions:
        try:
            frames.append(function(ctx))
        except (ValueError, KeyError) as error:
            print(f"skip {function.__name__}: {error}")
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()


def stability_columns(long: pd.DataFrame, prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows = []
    for factor_name, group in long.groupby("factor", sort=True):
        wide = group.pivot_table(index="date", columns="asset", values="value", aggfunc="last")
        spec = get_factor(factor_name)
        direction = spec.direction if spec.direction != 0 else 1
        for asset in wide.columns:
            if asset not in prices.columns:
                continue
            signal = wide[asset].dropna()
            forward = (prices[asset].shift(-horizon) / prices[asset] - 1.0).dropna()
            by_period = period_ic(signal, forward, freq="Y")
            matching = by_period["ic"] * direction > 0 if not by_period.empty else pd.Series(dtype=bool)
            walk = walk_forward_timing(signal, forward)
            rows.append(
                {
                    "factor": factor_name,
                    "asset": asset,
                    "periods": len(by_period),
                    "consistency": float(matching.mean()) if len(matching) else float("nan"),
                    "worst_period_ic": float(by_period["ic"].min()) if len(by_period) else float("nan"),
                    "wf_tstat": walk["oos_tstat"],
                    "wf_agreement": walk["direction_agreement"],
                }
            )
    return pd.DataFrame(rows)


def evaluated_table(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    horizon: int,
    alpha: float,
    primary_asset: str | None,
) -> pd.DataFrame:
    table = evaluate_factor_long(long, prices, horizons=(horizon,))
    if table.empty:
        return table
    table["p_value"] = 2 * (1 - stats.norm.cdf(table["timing_tstat"].abs()))
    # ``None`` means every spread is its own independent market (relative value);
    # otherwise only the primary outright contract is tested and the others are
    # descriptive, because the four products are 0.62-0.91 correlated.
    primary = table if primary_asset is None else table[table["asset"].eq(primary_asset)]
    table["q_value"] = benjamini_hochberg_qvalues(primary["p_value"], alpha=alpha).reindex(primary.index)
    table["is_primary"] = table.index.isin(primary.index)
    stability = stability_columns(long, prices, horizon)
    return table.merge(stability, on=["factor", "asset"], how="left")


def regime_table(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    regimes: pd.Series,
    *,
    asset: str,
    horizon: int,
) -> pd.DataFrame:
    forward = (prices[asset].shift(-horizon) / prices[asset] - 1.0).dropna()
    rows = []
    for factor_name, group in long.groupby("factor", sort=True):
        wide = group.pivot_table(index="date", columns="asset", values="value", aggfunc="last")
        if asset not in wide.columns:
            continue
        result = ic_by_regime(wide[asset], forward, regimes)
        if result.empty:
            continue
        lookup = result.set_index("regime")
        rows.append(
            {
                "factor": factor_name,
                "bull_ic": lookup["ic"].get("bull", float("nan")),
                "range_ic": lookup["ic"].get("range", float("nan")),
                "bear_ic": lookup["ic"].get("bear", float("nan")),
                "n_bull": int(lookup["n_obs"].get("bull", 0)),
                "n_range": int(lookup["n_obs"].get("range", 0)),
                "n_bear": int(lookup["n_obs"].get("bear", 0)),
            }
        )
    return pd.DataFrame(rows)


def decay_table(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    asset: str,
    horizons: tuple[int, ...] = (1, 5, 10, 20, 60, 120),
) -> pd.DataFrame:
    rows = []
    for factor_name, group in long.groupby("factor", sort=True):
        wide = group.pivot_table(index="date", columns="asset", values="value", aggfunc="last")
        if asset not in wide.columns:
            continue
        decay = signal_decay(wide[asset], prices[asset], horizons=horizons)
        if decay.empty:
            continue
        lookup = decay.set_index("horizon")["ic"]
        rows.append(
            {
                "factor": factor_name,
                **{f"ic_{horizon}d": lookup.get(horizon, float("nan")) for horizon in horizons},
                "peak_horizon": peak_decay_horizon(decay),
                "half_life": information_half_life(decay),
            }
        )
    return pd.DataFrame(rows)


def orthogonal_block(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    names: list[str],
    *,
    asset: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    available = [name for name in names if name in set(long["factor"])]
    wide = long[long["factor"].isin(available)].pivot_table(
        index="date", columns=["factor", "asset"], values="value", aggfunc="last"
    )
    if wide.empty:
        return pd.DataFrame(), pd.DataFrame()
    matrix = pd.DataFrame({name: wide[(name, asset)] for name in available if (name, asset) in wide.columns})
    forward = prices[asset].shift(-horizon) / prices[asset] - 1.0
    return incremental_ic(matrix, forward), vif_table(matrix)


def _markdown(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 3) -> str:
    if frame is None or frame.empty:
        return "_无可用样本_\n"
    subset = frame[columns] if columns and set(columns) <= set(frame.columns) else frame
    return subset.round(digits).to_markdown(index=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--primary-asset", default="T")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "factors.md")
    args = parser.parse_args()

    ctx = build_context(args.cache)
    prices = ctx.continuous_panel("adj_price")

    long = compute(OUTRIGHT_FUNCTIONS, ctx)
    table = evaluated_table(
        long, prices, horizon=args.horizon, alpha=args.alpha, primary_asset=args.primary_asset
    )

    relative = compute(RELATIVE_FUNCTIONS, ctx)
    spreads = rv.spread_panel(ctx)
    relative_table = pd.concat(
        [
            evaluated_table(relative, spreads, horizon=horizon, alpha=args.alpha, primary_asset=None)
            for horizon in (5, 20)
        ],
        ignore_index=True,
    )

    regimes = pd.Series(dtype=object)
    if ctx.curves is not None and not ctx.curves.empty:
        wide = pivot_curve(ctx.curves, "国债")
        if 10.0 in wide.columns:
            regimes = bond_regime(wide[10.0].dropna())
    regimes_table = (
        regime_table(long, prices, regimes, asset=args.primary_asset, horizon=args.horizon)
        if not regimes.empty
        else pd.DataFrame()
    )
    decay = decay_table(long, prices, asset=args.primary_asset)
    relative_decay = decay_table(relative, spreads, asset=args.primary_asset)

    macro_orth, macro_vif = orthogonal_block(
        long, prices, MACRO_BLOCK, asset=args.primary_asset, horizon=args.horizon
    )
    futures_orth, futures_vif = orthogonal_block(
        long, prices, FUTURES_BLOCK, asset=args.primary_asset, horizon=args.horizon
    )

    primary = table[table["is_primary"]] if not table.empty else pd.DataFrame()
    survivors = primary[primary["q_value"] <= args.alpha] if not primary.empty else pd.DataFrame()
    stable = (
        survivors[(survivors["consistency"] >= 0.6) & (survivors["wf_tstat"].abs() >= 1.5)]
        if not survivors.empty
        else pd.DataFrame()
    )
    relative_primary = (
        relative_table[relative_table["is_primary"]] if not relative_table.empty else pd.DataFrame()
    )
    relative_survivors = (
        relative_primary[relative_primary["q_value"] <= args.alpha]
        if not relative_primary.empty
        else pd.DataFrame()
    )

    columns = [
        "factor", "asset", "horizon", "n_obs", "ic", "hit_rate", "timing_tstat",
        "ann_return", "sharpe", "p_value", "q_value", "consistency", "worst_period_ic",
        "wf_tstat", "wf_agreement",
    ]

    lines = [
        f"# 因子评估报告（{args.horizon} 日 horizon）\n",
        f"- 样本：{prices.index.min().date()} ~ {prices.index.max().date()}，{prices.shape[1]} 个品种",
        f"- 主检验标的 {args.primary_asset}：BH FDR (q ≤ {args.alpha}) 通过 {len(survivors)} / {len(primary)}",
        f"- 同时满足“分年度方向一致率 ≥ 60%”和“样本外 t ≥ 1.5”：{len(stable)}",
        f"- 相对价值因子（5/20 日 horizon）通过 FDR：{len(relative_survivors)} / {len(relative_primary)}",
        "",
        "## 1. 单边因子\n",
        _markdown(table, columns),
        "## 2. 相对价值因子（spread 收益）\n",
        _markdown(relative_table, columns),
        "## 3. 分 regime IC\n",
        "按 10Y 国债收益率 60 日变化划分：下跌超 10bp 为 `bull`，上涨超 10bp 为 `bear`，其余为 `range`。\n",
    ]
    if not regimes_table.empty:
        summary = regime_summary(regimes)
        lines.append(summary.round({"share": 3}).to_markdown(index=False) + "\n")
        lines.append(_markdown(regimes_table))
    else:
        lines.append("_无曲线数据，跳过 regime 分析_\n")
    lines += [
        "## 4. 信号衰减\n",
        "### 单边因子（T 合约）\n",
        _markdown(decay),
        "### 相对价值因子（T 日历价差）\n",
        _markdown(relative_decay),
        "## 5. 正交化后的增量信息\n",
        "按 |IC| 从强到弱做 Gram-Schmidt，`ic_orth` 是去除前面因子后剩下的 IC。\n",
        "### 宏观块\n",
        _markdown(macro_orth),
        _markdown(macro_vif),
        "### 期货块\n",
        _markdown(futures_orth),
        _markdown(futures_vif),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out} ({len(table)} outright rows, {len(relative_table)} relative rows)")
    print(primary.head(10)[columns[:9]].round(3).to_string(index=False))
    if not relative_primary.empty:
        print(relative_primary.head(10)[columns[:9]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
