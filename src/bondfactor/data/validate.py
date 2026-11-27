"""Data-quality checks and human-readable reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

__all__ = [
    "DataQualityReport",
    "check_cash_bond_daily",
    "check_futures_daily",
    "check_curves",
    "count_yield_jumps",
]


@dataclass
class DataQualityReport:
    dataset: str
    n_rows: int
    n_assets: int
    start: str | None
    end: str | None
    missing: dict[str, float] = field(default_factory=dict)
    duplicates: int = 0
    notes: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"metric": "rows", "value": self.n_rows},
                {"metric": "assets", "value": self.n_assets},
                {"metric": "start", "value": self.start},
                {"metric": "end", "value": self.end},
                {"metric": "duplicates", "value": self.duplicates},
                *[
                    {"metric": f"missing:{column}", "value": round(rate, 4)}
                    for column, rate in self.missing.items()
                ],
                *[{"metric": "note", "value": note} for note in self.notes],
            ]
        )

    def to_markdown(self) -> str:
        lines = [
            f"# 数据质量报告：{self.dataset}",
            "",
            f"- 行数：{self.n_rows:,}",
            f"- 标的数：{self.n_assets:,}",
            f"- 日期范围：{self.start} → {self.end}",
            f"- 重复主键：{self.duplicates}",
            "",
            "## 字段缺失率",
            "",
            "| 字段 | 缺失率 |",
            "|---|---|",
        ]
        for column, rate in sorted(self.missing.items(), key=lambda item: -item[1]):
            lines.append(f"| {column} | {rate:.2%} |")
        if self.notes:
            lines += ["", "## 备注", ""]
            lines += [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")


def _missing_rates(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {}
    return {column: float(frame[column].isna().mean()) for column in frame.columns}


def _date_bounds(frame: pd.DataFrame, date_col: str = "date") -> tuple[str | None, str | None]:
    if frame.empty or date_col not in frame.columns:
        return None, None
    dates = pd.to_datetime(frame[date_col])
    return str(dates.min().date()), str(dates.max().date())


def check_cash_bond_daily(frame: pd.DataFrame, *, jump_bp: float = 50.0) -> DataQualityReport:
    """Quality report for the canonical cash-bond daily panel."""

    notes: list[str] = []
    duplicates = 0
    if not frame.empty and {"date", "bond_code"}.issubset(frame.columns):
        duplicates = int(frame.duplicated(["date", "bond_code"]).sum())

    start, end = _date_bounds(frame)
    n_assets = int(frame["bond_code"].nunique()) if "bond_code" in frame.columns else 0

    if "quality_flag" in frame.columns:
        flags = frame["quality_flag"].astype(str)
        if not frame.empty:
            notes.append(f"no_price 占比：{flags.str.contains('no_price').mean():.2%}")
            notes.append(f"no_trade 占比：{flags.str.contains('no_trade').mean():.2%}")

    if "ytm" in frame.columns and "bond_code" in frame.columns and not frame.empty:
        jumps = count_yield_jumps(frame, threshold_bp=jump_bp)
        if jumps:
            notes.append(f"单日收益率跳变超过 {jump_bp:.0f}bp 的记录：{jumps:,} 条")

    if "amount" in frame.columns and not frame.empty:
        zero_share = float(frame["amount"].fillna(0).le(0).mean())
        notes.append(f"零成交额占比：{zero_share:.2%}")

    return DataQualityReport(
        dataset="cash_bond_daily",
        n_rows=len(frame),
        n_assets=n_assets,
        start=start,
        end=end,
        missing=_missing_rates(frame),
        duplicates=duplicates,
        notes=notes,
    )


def count_yield_jumps(frame: pd.DataFrame, *, threshold_bp: float = 50.0) -> int:
    """Count day-over-day yield changes above ``threshold_bp`` within each bond."""

    required = {"date", "bond_code", "ytm"}
    if not required.issubset(frame.columns) or frame.empty:
        return 0
    df = frame.sort_values(["bond_code", "date"])
    change_bp = df.groupby("bond_code")["ytm"].diff().abs() * 100.0
    return int((change_bp > threshold_bp).sum())


def check_futures_daily(frame: pd.DataFrame) -> DataQualityReport:
    duplicates = 0
    if not frame.empty and {"date", "contract"}.issubset(frame.columns):
        duplicates = int(frame.duplicated(["date", "contract"]).sum())
    start, end = _date_bounds(frame)
    notes = []
    if "product" in frame.columns and not frame.empty:
        counts = frame.groupby("product")["date"].nunique().to_dict()
        notes.append("各品种交易日数：" + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return DataQualityReport(
        dataset="futures_daily",
        n_rows=len(frame),
        n_assets=int(frame["contract"].nunique()) if "contract" in frame.columns else 0,
        start=start,
        end=end,
        missing=_missing_rates(frame),
        duplicates=duplicates,
        notes=notes,
    )


def check_curves(frame: pd.DataFrame) -> DataQualityReport:
    duplicates = 0
    if not frame.empty and {"date", "curve_name", "tenor_years"}.issubset(frame.columns):
        duplicates = int(frame.duplicated(["date", "curve_name", "tenor_years"]).sum())
    start, end = _date_bounds(frame)
    notes = []
    if "curve_name" in frame.columns and not frame.empty:
        for name, group in frame.groupby("curve_name"):
            notes.append(f"{name}：{group['date'].nunique()} 个交易日，{group['tenor_years'].nunique()} 个期限")
    return DataQualityReport(
        dataset="curves_daily",
        n_rows=len(frame),
        n_assets=int(frame["curve_name"].nunique()) if "curve_name" in frame.columns else 0,
        start=start,
        end=end,
        missing=_missing_rates(frame),
        duplicates=duplicates,
        notes=notes,
    )
