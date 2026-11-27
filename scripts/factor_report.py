"""Build a factor evaluation report from cached data.

Example
-------
    python scripts/factor_report.py --horizon 20 --out reports/factors_20d.md

The report contains every ``(factor, asset)`` pair at one horizon with:

- ``ic``: raw Spearman IC (factor sign untouched);
- ``timing_tstat``: direction-adjusted Newey-West t-statistic;
- ``wf_tstat``: out-of-sample walk-forward t-statistic (direction re-estimated
  every quarter from the previous two years, never the full sample);
- ``consistency``: share of calendar years whose IC matches the registered
  direction — the number that separates a real signal from a pooled artefact;
- ``q_value``: Benjamini-Hochberg adjusted p-value.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from bondfactor.config import REPO_ROOT
from bondfactor.data.macro import macro_wide
from bondfactor.evaluation.multiple_testing import benjamini_hochberg_qvalues
from bondfactor.evaluation.stability import period_ic, walk_forward_timing
from bondfactor.evaluation.time_series import evaluate_factor_long
from bondfactor.factors import futures_ts as ft
from bondfactor.factors import get_factor
from bondfactor.factors import macro as mf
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


FACTOR_FUNCTIONS = [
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


def compute_factors(ctx: FactorContext) -> pd.DataFrame:
    frames = []
    for function in FACTOR_FUNCTIONS:
        try:
            frames.append(function(ctx))
        except (ValueError, KeyError) as error:
            print(f"skip {function.__name__}: {error}")
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()


def stability_columns(
    long: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Per (factor, asset) stability diagnostics."""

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
            matching = (
                by_period["ic"] * direction > 0
                if not by_period.empty
                else pd.Series(dtype=bool)
            )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument(
        "--primary-asset",
        default="T",
        help="asset used for multiple-testing correction; the four products are highly correlated",
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "factors.md")
    args = parser.parse_args()

    ctx = build_context(args.cache)
    long = compute_factors(ctx)
    prices = ctx.continuous_panel("adj_price")

    table = evaluate_factor_long(long, prices, horizons=(args.horizon,))
    table["p_value"] = 2 * (1 - stats.norm.cdf(table["timing_tstat"].abs()))
    # The four products share 0.62-0.91 daily correlation: treating them as
    # independent trials would roughly quadruple the effective test count.
    # Correct on the primary asset only and report the rest descriptively.
    primary = table[table["asset"].eq(args.primary_asset)]
    table["q_value"] = benjamini_hochberg_qvalues(primary["p_value"], alpha=args.alpha).reindex(
        primary.index
    )
    table["is_primary"] = table["asset"].eq(args.primary_asset)

    stability = stability_columns(long, prices, args.horizon)
    table = table.merge(stability, on=["factor", "asset"], how="left")
    table = table.sort_values("timing_tstat", key=lambda series: series.abs(), ascending=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    survivors = table[(table["is_primary"]) & (table["q_value"] <= args.alpha)]
    stable = survivors[(survivors["consistency"] >= 0.6) & (survivors["wf_tstat"].abs() >= 1.5)]
    header = (
        f"# 因子评估报告（{args.horizon} 日 horizon）\n\n"
        f"- 样本：{prices.index.min().date()} ~ {prices.index.max().date()}，"
        f"{prices.shape[1]} 个品种\n"
        f"- 主检验标的 {args.primary_asset}：BH FDR (q ≤ {args.alpha}) 通过 {len(survivors)} / {len(survivors) + (len(table[table.is_primary]) - len(survivors))}\n"
        f"- 同时满足“分年度方向一致率 ≥ 60%”和“样本外 t ≥ 1.5”：{len(stable)}\n"
        "- `ic` 保留因子原始符号；`timing_tstat` 等按注册方向调整。\n"
        "- `consistency` 是分年度 IC 与注册方向同号的比例；`wf_tstat` 是滚动重估方向的样本外 t 值。\n\n"
    )
    columns = [
        "factor", "asset", "horizon", "n_obs", "ic", "hit_rate", "timing_tstat",
        "ann_return", "sharpe", "p_value", "q_value", "is_primary", "consistency", "worst_period_ic",
        "wf_tstat", "wf_agreement",
    ]
    body = table[columns].round(4).to_markdown(index=False)
    args.out.write_text(header + body + "\n")
    print(f"wrote {args.out} ({len(table)} rows)")
    print(table.head(15)[columns[:10]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
