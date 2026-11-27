from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    return SAMPLE


@pytest.fixture(scope="session")
def cash_daily() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "cash_bond_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="session")
def cash_static() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "cash_bond_static.csv", parse_dates=["issue_date", "maturity_date"])


@pytest.fixture(scope="session")
def futures_daily() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "futures_daily.csv", parse_dates=["date"])


@pytest.fixture(scope="session")
def curves_daily() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "curves_daily.csv", parse_dates=["date"])
