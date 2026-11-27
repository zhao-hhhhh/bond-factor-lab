"""Build deterministic synthetic samples for offline tests and demos.

The real cash-bond data is user-provided and never committed. These samples
exist so that ``pytest`` and the quickstart run without network access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bondfactor.instruments.bond import modified_duration, price_from_yield

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
SAMPLE.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261127)
DATES = pd.bdate_range("2025-11-17", periods=10)
TENORS = [0.25, 0.5, 1.0, 3.0, 5.0, 7.0, 10.0, 30.0]

CURVES = {
    "中债国债收益率曲线": 0.0,
    "中债中短期票据收益率曲线(AAA)": 0.35,
    "中债商业银行普通债收益率曲线(AAA)": 0.25,
}

BONDS = [
    # code, name, type, rating, coupon %, maturity, spread bp
    ("250001", "25附息国债01", "国债", "AAA", 2.1, "2028-03-15", 0.0),
    ("250002", "25附息国债02", "国债", "AAA", 2.4, "2030-06-20", 0.03),
    ("250003", "25附息国债03", "国债", "AAA", 2.7, "2035-09-10", 0.05),
    ("250101", "25国开01", "国开", "AAA", 2.3, "2029-05-12", 0.18),
    ("250102", "25国开02", "国开", "AAA", 2.8, "2032-08-08", 0.22),
    ("250201", "25地方债01", "地方债", "AAA", 2.5, "2031-04-18", 0.25),
    ("250301", "25中票AAA01", "信用债", "AAA", 2.9, "2028-11-20", 0.55),
    ("250302", "25公司债AA+", "信用债", "AA+", 3.4, "2030-02-25", 1.10),
]

FUTURES = {
    # product: (base price, near contract, far contract, base OI)
    "TS": (102.0, "TS2512", "TS2603", 60_000),
    "TF": (105.0, "TF2512", "TF2603", 80_000),
    "T": (108.0, "T2512", "T2603", 120_000),
    "TL": (115.0, "TL2512", "TL2603", 50_000),
}


def nelson_siegel(tenor: np.ndarray, level: float, slope: float, curvature: float, decay: float) -> np.ndarray:
    x = tenor / decay
    factor1 = np.where(x > 0, (1 - np.exp(-x)) / np.maximum(x, 1e-12), 1.0)
    factor2 = factor1 - np.exp(-x)
    return level + slope * factor1 + curvature * factor2


def build_curves() -> pd.DataFrame:
    rows = []
    for step, date in enumerate(DATES):
        shift = 0.015 * np.sin(step / 3.0) + RNG.normal(0, 0.004)
        base = nelson_siegel(np.array(TENORS), 2.05 + shift, -0.55, 0.35, 2.2)
        for curve_name, spread in CURVES.items():
            yields = base + spread + RNG.normal(0, 0.008, size=len(TENORS))
            for tenor, value in zip(TENORS, yields, strict=True):
                rows.append(
                    {
                        "date": date,
                        "curve_name": curve_name,
                        "tenor_years": tenor,
                        "yield_pct": round(float(value), 4),
                        "source": "synthetic",
                    }
                )
    return pd.DataFrame(rows)


def build_cash_bonds(curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    govt = curves[curves["curve_name"].eq("中债国债收益率曲线")]
    daily_rows = []
    static_rows = []

    for step, date in enumerate(DATES):
        curve_today = govt[govt["date"].eq(date)].set_index("tenor_years")["yield_pct"]
        for code, name, bond_type, rating, coupon, maturity, spread in BONDS:
            maturity_ts = pd.Timestamp(maturity)
            years = max((maturity_ts - date).days / 365.25, 0.05)
            base_yield = float(np.interp(years, curve_today.index, curve_today.to_numpy()))
            ytm = (base_yield + spread + RNG.normal(0, 0.01)) / 100.0
            coupon_decimal = coupon / 100.0
            dirty = price_from_yield(ytm, coupon_decimal, years, frequency=1)
            accrued = coupon_decimal * 100.0 * 0.35
            clean = dirty - accrued
            duration = modified_duration(ytm, coupon_decimal, years, frequency=1)
            volume = float(RNG.lognormal(mean=9.0, sigma=1.0))
            if step == 0 or bond_type == "信用债":
                volume = float(RNG.lognormal(mean=8.0, sigma=1.4))
            amount = volume * clean
            daily_rows.append(
                {
                    "date": date,
                    "bond_code": code,
                    "bond_name": name,
                    "bond_type": bond_type,
                    "rating": rating,
                    "ytm": round(ytm * 100, 4),
                    "clean_price": round(clean, 4),
                    "dirty_price": round(dirty, 4),
                    "accrued_interest": round(accrued, 4),
                    "mod_duration": round(duration, 4),
                    "convexity": round(duration**2 * 1.1, 4),
                    "volume": round(volume, 0),
                    "amount": round(amount, 2),
                }
            )

    for code, name, bond_type, rating, coupon, maturity, _ in BONDS:
        static_rows.append(
            {
                "bond_code": code,
                "bond_name": name,
                "bond_type": bond_type,
                "issuer": name.replace("25", "").replace("附息", ""),
                "rating": rating,
                "rating_agency": "中诚信" if rating == "AAA" else "联合资信",
                "coupon_rate": coupon,
                "coupon_frequency": 1,
                "issue_date": pd.Timestamp(maturity) - pd.DateOffset(years=5),
                "maturity_date": pd.Timestamp(maturity),
                "issue_amount": 100.0,
                "outstanding_amount": 100.0,
                "market": "银行间",
                "embedded_options": None,
                "tax_status": "免税" if bond_type == "国债" else "应税",
            }
        )

    return pd.DataFrame(daily_rows), pd.DataFrame(static_rows)


def build_futures() -> pd.DataFrame:
    rows = []
    for step, date in enumerate(DATES):
        trend = 0.02 * step / len(DATES) + 0.03 * np.sin(step / 2.0)
        for product, (base, near, far, base_oi) in FUTURES.items():
            for offset, contract in ((0.0, near), (0.18, far)):
                close = base + offset + trend + RNG.normal(0, 0.03)
                open_price = close + RNG.normal(0, 0.02)
                high = max(open_price, close) + abs(RNG.normal(0, 0.03))
                low = min(open_price, close) - abs(RNG.normal(0, 0.03))
                near_oi = max(1_000, int(base_oi * (1.0 - 0.12 * step)))
                far_oi = int(base_oi * (0.25 + 0.12 * step))
                open_interest = near_oi if contract == near else far_oi
                volume = int(open_interest * RNG.uniform(0.15, 0.35))
                settle = close + RNG.normal(0, 0.01)
                rows.append(
                    {
                        "date": date,
                        "product": product,
                        "contract": contract,
                        "open": round(open_price, 3),
                        "high": round(high, 3),
                        "low": round(low, 3),
                        "close": round(close, 3),
                        "volume": volume,
                        "open_interest": open_interest,
                        "turnover": round(volume * close * 10_000 / 100, 2),
                        "settle": round(settle, 3),
                        "pre_settle": round(close - RNG.normal(0, 0.02), 3),
                        "source": "synthetic",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    curves = build_curves()
    cash_daily, cash_static = build_cash_bonds(curves)
    futures = build_futures()

    curves.to_csv(SAMPLE / "curves_daily.csv", index=False)
    cash_daily.to_csv(SAMPLE / "cash_bond_daily.csv", index=False)
    cash_static.to_csv(SAMPLE / "cash_bond_static.csv", index=False)
    futures.to_csv(SAMPLE / "futures_daily.csv", index=False)

    print(f"curves: {curves.shape} -> {SAMPLE / 'curves_daily.csv'}")
    print(f"cash daily: {cash_daily.shape} -> {SAMPLE / 'cash_bond_daily.csv'}")
    print(f"cash static: {cash_static.shape} -> {SAMPLE / 'cash_bond_static.csv'}")
    print(f"futures: {futures.shape} -> {SAMPLE / 'futures_daily.csv'}")


if __name__ == "__main__":
    main()
