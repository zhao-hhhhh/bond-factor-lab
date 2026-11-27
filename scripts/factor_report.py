"""Build a factor evaluation report from cached data.

Example
-------
    python scripts/factor_report.py --horizon 20 --out reports/factors_20d.md

The report contains every ``(factor, asset)`` pair at one horizon, with IC,
direction-adjusted timing t-stat, annualized timing return, and BH q-values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from bondfactor.config import REPO_ROOT
from bondfactor.data.macro import macro_wide
from bondfactor.evaluation.multiple_testing import benjamini_hochberg_qvalues
from bondfactor.evaluation.time_series import evaluate_factor_long
from bondfactor.factors import futures_ts as ft
from bondfactor.factors import macro as mf
from bondfactor.factors.context import FactorContext
from bondfactor.factors.panel import combine_factors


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


def compute_factors(ctx: FactorContext) -> pd.DataFrame:
    macro_factors = [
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
    ]
    futures_factors = [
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
    frames = []
    for function in [*macro_factors, *futures_factors]:
        try:
            frames.append(function(ctx))
        except (ValueError, KeyError) as error:
            print(f"skip {function.__name__}: {error}")
    return combine_factors(*frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "factors.md")
    args = parser.parse_args()

    ctx = build_context(args.cache)
    long = compute_factors(ctx)
    prices = ctx.continuous_panel("adj_price")
    table = evaluate_factor_long(long, prices, horizons=(args.horizon,))
    table["p_value"] = 2 * (1 - stats.norm.cdf(table["timing_tstat"].abs()))
    table["q_value"] = benjamini_hochberg_qvalues(table["p_value"], alpha=args.alpha)
    table = table.sort_values("timing_tstat", key=lambda series: series.abs(), ascending=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# 因子评估报告（{args.horizon} 日 horizon）\n\n"
        f"- 样本：{prices.index.min().date()} ~ {prices.index.max().date()}，"
        f"{prices.shape[1]} 个品种\n"
        f"- 通过 BH FDR (q ≤ {args.alpha})：{int((table['q_value'] <= args.alpha).sum())} / {len(table)}\n"
        "- `ic` 保留因子原始符号；`timing_tstat` 等已按注册方向调整。\n\n"
    )
    columns = ["factor", "asset", "horizon", "n_obs", "ic", "hit_rate", "timing_tstat", "ann_return", "sharpe", "p_value", "q_value"]
    body = table[columns].round(4).to_markdown(index=False)
    args.out.write_text(header + body + "\n")
    print(f"wrote {args.out} ({len(table)} rows)")
    print(table.head(15)[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
