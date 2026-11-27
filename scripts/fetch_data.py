"""Fetch and normalize market data into ``data/cache``.

Examples
--------
    python scripts/fetch_data.py --all --start 2017-01-01 --start-year 2016
    python scripts/fetch_data.py --cash ~/data/cash_bond_daily.xlsx \
        --cash-map configs/cash_columns.yaml

Notes
-----
``--futures`` uses the Sina contract archive: one request per quarterly
contract, ~0.3 s each, which is far faster than the CFFEX daily endpoint for
multi-year windows. Pass ``--cffex`` to force the daily endpoint instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bondfactor.config import project_data_dir
from bondfactor.data.cashbond import load_cash_bond_daily
from bondfactor.data.curves import fetch_china_yield
from bondfactor.data.funding import build_funding_panel
from bondfactor.data.futures import fetch_futures_daily, fetch_futures_history
from bondfactor.data.macro import fetch_macro_panel
from bondfactor.data.validate import check_cash_bond_daily, check_curves, check_futures_daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--start-year", type=int, default=2016, help="Sina contract archive start year")
    parser.add_argument("--out", type=Path, default=project_data_dir() / "cache")
    parser.add_argument("--futures", action="store_true")
    parser.add_argument("--cffex", action="store_true", help="use the slow CFFEX daily endpoint")
    parser.add_argument("--curves", action="store_true")
    parser.add_argument("--funding", action="store_true")
    parser.add_argument("--macro", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--cash", type=Path, default=None, help="用户现券日度文件")
    parser.add_argument("--cash-map", type=Path, default=None, help="现券列映射 YAML")
    args = parser.parse_args()

    import socket

    import pandas as pd

    # akshare/requests sets no timeout; without this a single stalled socket
    # blocks the whole build indefinitely.
    socket.setdefaulttimeout(30)

    end = args.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.all or args.futures:
        if args.cffex:
            futures = fetch_futures_daily(args.start, end)
        else:
            futures = fetch_futures_history(start_year=args.start_year, end_year=int(end[:4]) + 1)
            futures = futures[futures["date"] >= pd.Timestamp(args.start)]
        futures.to_parquet(args.out / "futures_daily.parquet", index=False)
        print(check_futures_daily(futures).to_markdown())

    if args.all or args.curves:
        curves = fetch_china_yield(args.start, end)
        curves.to_parquet(args.out / "curves_daily.parquet", index=False)
        print(check_curves(curves).to_markdown())

    if args.all or args.funding:
        funding = build_funding_panel(args.start, end)
        funding.to_parquet(args.out / "funding_daily.parquet", index=False)
        print(f"funding: {funding.shape} -> {args.out / 'funding_daily.parquet'}")

    if args.all or args.macro:
        panel = fetch_macro_panel()
        panel.to_parquet(args.out / "macro_panel.parquet", index=False)
        summary = panel.groupby("indicator").agg(
            行数=("value", "size"),
            起始发布=("release_date", "min"),
            最新发布=("release_date", "max"),
        )
        print(summary.to_markdown())

    if args.cash is not None:
        cash = load_cash_bond_daily(args.cash, mapping_path=args.cash_map)
        cash.to_parquet(args.out / "cash_bond_daily.parquet", index=False)
        print(check_cash_bond_daily(cash).to_markdown())


if __name__ == "__main__":
    main()
