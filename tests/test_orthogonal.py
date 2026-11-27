from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.evaluation.orthogonal import incremental_ic, vif_table


def _factors() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2020-01-01", periods=500)
    first = rng.normal(size=len(index))
    second = rng.normal(size=len(index))
    return pd.DataFrame({"a": first, "b": second, "a_copy": first}, index=index)


def test_duplicate_factor_has_no_incremental_ic() -> None:
    factors = _factors()
    forward = pd.Series(factors["a"] * 0.1 + np.random.default_rng(2).normal(size=len(factors)), index=factors.index)

    table = incremental_ic(factors, forward, order=["a", "b", "a_copy"]).set_index("factor")
    assert abs(table.loc["a", "ic_raw"]) > 0.1
    assert abs(table.loc["a_copy", "ic_orth"]) < 1e-6
    # ``b`` is independent noise, so its residual IC should stay near zero.
    assert abs(table.loc["b", "ic_orth"]) < 0.05


def test_vif_flags_collinearity() -> None:
    factors = _factors()
    table = vif_table(factors).set_index("factor")
    assert table.loc["a", "severity"] == "high"
    assert table.loc["b", "vif"] < 5
