"""Factor orthogonalization.

Two methods are provided:

1. **Symmetric (Löwdin)** — order-independent. Given a centered matrix ``X``
   with covariance ``S = XᵀX / T``, return ``X S^(-1/2)``. Output columns are
   pairwise uncorrelated. This is the default for factor combination.
2. **Gram-Schmidt** — sequential. Each factor is residualized on the factors
   before it. Order matters and is recorded explicitly; this is the right tool
   for asking "does Carry add information after Momentum?".
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "symmetric_orthogonalize",
    "gram_schmidt",
    "orthogonality_report",
    "condition_number",
]


def _as_centered_matrix(
    X: np.ndarray | pd.DataFrame,
) -> tuple[np.ndarray, list[str] | None, pd.Index | None]:
    columns = list(X.columns) if isinstance(X, pd.DataFrame) else None
    index = X.index if isinstance(X, pd.DataFrame) else None
    values = np.asarray(X, dtype=float)
    if values.ndim != 2:
        raise ValueError("X must be a 2-D array")
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN or infinite values; clean factors first")
    values = values - values.mean(axis=0)
    return values, columns, index


def symmetric_orthogonalize(X: np.ndarray | pd.DataFrame) -> pd.DataFrame:
    """Löwdin/symmetric orthogonalization; output columns are uncorrelated."""

    values, columns, index = _as_centered_matrix(X)
    n = len(values)
    covariance = values.T @ values / n
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 1e-12):
        raise ValueError("factor matrix is rank deficient; drop or combine redundant factors")
    inv_sqrt = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    orth = values @ inv_sqrt
    if columns is None:
        columns = [f"f{i}" for i in range(orth.shape[1])]
    return pd.DataFrame(orth, columns=columns, index=index)


def gram_schmidt(
    X: np.ndarray | pd.DataFrame,
    *,
    order: Sequence[int] | None = None,
    normalize: bool = True,
) -> pd.DataFrame:
    """Sequential orthogonalization.

    ``order`` gives column indices in the order they should be residualized.
    Output columns stay in the original column order.
    """

    values, columns, index = _as_centered_matrix(X)
    _, k = values.shape
    order = list(order) if order is not None else list(range(k))
    if sorted(order) != list(range(k)):
        raise ValueError("order must be a permutation of column indices")

    result = np.zeros_like(values)
    basis: list[np.ndarray] = []
    for column in order:
        vector = values[:, column].copy()
        for previous in basis:
            # Divide by the basis norm squared so the projection stays correct
            # whether or not earlier residuals were normalized.
            denominator = float(previous @ previous)
            if denominator > 0:
                vector -= (vector @ previous) / denominator * previous
        if normalize:
            norm = np.linalg.norm(vector)
            if norm > 1e-12:
                vector = vector / norm
        result[:, column] = vector
        basis.append(vector.copy())

    if columns is None:
        columns = [f"f{i}" for i in range(k)]
    return pd.DataFrame(result, columns=columns, index=index)


def orthogonality_report(X: np.ndarray | pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix of the supplied factor columns."""

    values = np.asarray(X, dtype=float)
    columns = list(X.columns) if isinstance(X, pd.DataFrame) else [f"f{i}" for i in range(values.shape[1])]
    return pd.DataFrame(np.corrcoef(values, rowvar=False), index=columns, columns=columns)


def condition_number(X: np.ndarray | pd.DataFrame) -> float:
    values = np.asarray(X, dtype=float)
    return float(np.linalg.cond(values))
