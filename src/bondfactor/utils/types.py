"""Common constants and type aliases."""

from __future__ import annotations

import pandas as pd

FUTURES_PRODUCTS: tuple[str, ...] = ("TS", "TF", "T", "TL")

FUTURES_PRODUCT_NAMES: dict[str, str] = {
    "TS": "2年期国债期货",
    "TF": "5年期国债期货",
    "T": "10年期国债期货",
    "TL": "30年期国债期货",
}

BOND_TYPES: tuple[str, ...] = (
    "国债",
    "国开",
    "农发",
    "进出口",
    "地方债",
    "信用债",
    "其他",
)

CREDIT_RATINGS: tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BB",
    "B",
    "CCC",
    "CC",
    "C",
    "D",
    "未知",
)

RATING_SCORE: dict[str, int] = {
    "AAA": 15,
    "AA+": 14,
    "AA": 13,
    "AA-": 12,
    "A+": 11,
    "A": 10,
    "A-": 9,
    "BBB+": 8,
    "BBB": 7,
    "BB+": 6,
    "BB": 5,
    "BB-": 4,
    "B+": 3,
    "B": 2,
    "B-": 1,
    "CCC": 0,
    "CC": -1,
    "C": -2,
    "D": -3,
    "未知": 0,
}

type Panel = pd.DataFrame
