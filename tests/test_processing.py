from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bondfactor.processing.clean import winsorize_mad, zscore
from bondfactor.processing.combine import combine_equal, combine_weighted
from bondfactor.processing.neutralize import neutralize
from bondfactor.processing.orthogonalize import (
    gram_schmidt,
    orthogonality_report,
    symmetric_orthogonalize,
)


def test_winsorize_mad_clips_outlier() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    clipped = winsorize_mad(values, n=3.0)
    assert clipped.max() < 100.0
    assert clipped.iloc[:5].equals(values.iloc[:5])


def test_zscore_has_zero_mean_unit_std() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    standardized = zscore(values)
    assert standardized.mean() == pytest.approx(0.0, abs=1e-12)
    assert standardized.std(ddof=0) == pytest.approx(1.0, abs=1e-12)


def test_neutralize_removes_exposure() -> None:
    rng = np.random.default_rng(42)
    n = 500
    exposure = rng.normal(size=n)
    factor = 2.0 * exposure + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor": factor,
            "duration": exposure,
            "bond_type": rng.choice(["国债", "信用债"], size=n),
        }
    )
    residual = neutralize(df, "factor", ["duration"], group_cols=["bond_type"])
    assert np.corrcoef(residual, exposure)[0, 1] == pytest.approx(0.0, abs=1e-8)


def test_symmetric_orthogonalization_uncorrelates() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(1000, 3))
    X = pd.DataFrame(base @ np.array([[1.0, 0.8, 0.3], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]))
    orth = symmetric_orthogonalize(X)
    corr = orthogonality_report(orth).to_numpy()
    off_diagonal = corr - np.eye(corr.shape[0])
    assert np.abs(off_diagonal).max() < 1e-8


def test_gram_schmidt_uncorrelates_and_depends_on_order() -> None:
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(800, 3)))
    X[2] = X[0] + X[1] + rng.normal(scale=0.1, size=800)
    first = gram_schmidt(X, order=[0, 1, 2])
    second = gram_schmidt(X, order=[2, 1, 0])
    assert np.abs(orthogonality_report(first).to_numpy() - np.eye(3)).max() < 1e-8
    assert np.abs(orthogonality_report(second).to_numpy() - np.eye(3)).max() < 1e-8
    assert not np.allclose(first.to_numpy(), second.to_numpy())


def test_combine_equal_and_weighted() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert combine_equal(df, ["a", "b"]).tolist() == [2.0, 3.0]
    weighted = combine_weighted(df, {"a": 0.75, "b": 0.25})
    assert weighted.tolist() == [1.5, 2.5]
