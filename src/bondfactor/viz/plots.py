"""Small, consistent matplotlib helpers.

Palette follows the project's data-viz rules: fixed categorical order,
recessive grid, one y-axis, legend whenever two or more series are shown.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

__all__ = ["plot_yield_curves", "plot_series", "plot_nav"]

SERIES_COLORS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"


def _setup(ax) -> None:
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def plot_yield_curves(
    wide: pd.DataFrame,
    *,
    dates: Iterable[pd.Timestamp] | None = None,
    ax=None,
    title: str = "收益率曲线",
    ylabel: str = "收益率 (%)",
):
    """Plot one line per requested date; the x-axis is tenor in years."""

    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(9, 5))[1]
    _setup(ax)
    requested = dates if dates is not None else wide.index[-5:]
    selected = [pd.Timestamp(date) for date in requested]
    selected = [date for date in selected if date in wide.index]
    for index, date in enumerate(selected):
        row = wide.loc[date].dropna()
        ax.plot(
            row.index.astype(float),
            row.to_numpy(),
            color=SERIES_COLORS[index % len(SERIES_COLORS)],
            linewidth=2,
            marker="o",
            markersize=4,
            label=str(pd.Timestamp(date).date()),
        )
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel("期限（年）")
    ax.set_ylabel(ylabel)
    if len(selected) >= 2:
        ax.legend(frameon=False, labelcolor=MUTED)
    ax.figure.tight_layout()
    return ax


def plot_series(
    series: pd.Series,
    *,
    ax=None,
    title: str = "",
    ylabel: str = "",
    color: str = SERIES_COLORS[0],
):
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _setup(ax)
    ax.plot(series.index, series.to_numpy(), color=color, linewidth=2)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_ylabel(ylabel)
    ax.figure.tight_layout()
    return ax


def plot_nav(nav: pd.Series, *, ax=None, title: str = "净值", label: str = "策略"):
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _setup(ax)
    ax.plot(nav.index, nav.to_numpy(), color=SERIES_COLORS[0], linewidth=2, label=label)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_ylabel("净值")
    ax.figure.tight_layout()
    return ax
