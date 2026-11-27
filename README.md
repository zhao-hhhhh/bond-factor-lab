# bond-factor-lab

[![CI](https://github.com/zhao-hhhhh/bond-factor-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/zhao-hhhhh/bond-factor-lab/actions/workflows/ci.yml)

中国债券多因子研究平台：利率债、信用债与国债期货。

> 当前状态：**M0 数据层 + M1 债券/合约工具 + 宏观/期货因子** 已完成。
> 已接入曲线、carry/roll、动量、流动性、宏观基本面、期货展期/持仓、相对价值等 37 个因子；
> 现券截面因子（基差/IRR/CTD、估值偏离、信用利差）等现券数据到位后接入。
>
> 设计文档 [docs/DESIGN.md](docs/DESIGN.md) · 数据字段 [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md) · 因子清单 [docs/FACTORS.md](docs/FACTORS.md) · 复盘 [docs/REVIEW_2026-11.md](docs/REVIEW_2026-11.md)

## 定位

- **数据**：国债期货（Sina 合约档案 + CFFEX）、中债曲线、回购/Shibor、宏观基本面走 akshare；现券使用使用者提供的日度数据（不入库）。
- **评估内核**：[`ml4t-diagnostic`](https://github.com/ml4t/diagnostic)（MIT）负责 IC、分位收益、换手、HAC、DSR/PBO/CPCV。
- **自建薄层**：债券数据契约、合约/现券工具（转换因子、CTD、基差、IRR）、债券因子库、中性化/正交化、回测。
- **目标**：点时正确、可复现、有测试，而不是一次性 notebook。

## 分层

```
data/          期货、现券、曲线、资金面、宏观、日历、缓存
instruments/   债券定价、久期/凸性/DV01、转换因子、基差/IRR/CTD
factors/       因子注册表与因子实现（curve / macro / futures_ts / momentum / liquidity）
processing/    去极值、标准化、中性化、正交化、复合
evaluation/    ml4t-diagnostic 适配 + 时序评估 + 多重检验
backtest/      向量化回测 + 成本 + 换月 + 绩效
viz/           图表
```

依赖方向严格单向：`data → instruments → factors → processing → evaluation → backtest → notebooks`。

## 已实现的因子

| 类别 | 数量 | 代表因子 |
|---|---:|---|
| `curve` | 4 | `carry_roll_10y`、`curve_slope`、`curve_curvature`、`curve_level` |
| `macro` | 14 | `macro_pmi_level`、`macro_credit_impulse`、`macro_growth_composite`、`macro_real_yield_10y`、`macro_funding_stress` |
| `futures_ts` | 10 | `fut_mom_20`、`fut_mom_60`、`fut_roll_yield`、`fut_trend_strength`、`fut_oi_momentum_20` |
| `relative_value` | 4 | `fut_calendar_mr`、`fut_calendar_carry`、`rv_pair_mr`、`fut_calendar_spread` |
| `momentum` | 3 | `yield_mom_20d`、`price_mom_20d`、`reversal_5d`（现券，需现券数据） |
| `liquidity` | 2 | `amihud_20d`、`avg_amount_20d`（现券，需现券数据） |

完整清单与方向约定见 [docs/FACTORS.md](docs/FACTORS.md)。

**方向约定**：`direction` 是该因子与**未来债券收益**的预期符号，`-1` 表示因子越高、未来收益越低
（例如景气度上升 → 收益率上行 → 债券价格下跌）。评估时 `ic` 保留原始符号，
`timing_tstat` 等指标已按 `direction` 调整，正值代表“符合注册方向”。

## 安装

需要 Python 3.12+。

```bash
# 推荐 uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 或 pip
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

国内网络可用镜像：

```bash
uv pip install --python .venv/bin/python -e ".[dev]" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

常用命令：

```bash
make sample   # 生成离线合成样本
make test     # pytest
make lint     # ruff
make fetch    # 拉取 2017 年以来的期货/曲线/资金面/宏观到 data/cache
make report   # 生成 reports/factors_20d.md（IC、择时 t 值、BH q 值）
make notebook # 重新执行全部 notebook
```

`make fetch` 的产物在 `data/cache`（已在 `.gitignore` 中），不会进入版本库。

## 快速开始

```python
import pandas as pd
from bondfactor.data.macro import fetch_macro_panel, macro_wide
from bondfactor.factors.context import FactorContext
from bondfactor.factors import macro as mf
from bondfactor.factors import futures_ts as ft

futures = pd.read_parquet("data/cache/futures_daily.parquet")
curves = pd.read_parquet("data/cache/curves_daily.parquet")
funding = pd.read_parquet("data/cache/funding_daily.parquet")

calendar = pd.DatetimeIndex(sorted(futures["date"].unique()))
macro = macro_wide(fetch_macro_panel(), calendar)   # 按发布日对齐，无前视

ctx = FactorContext(futures_daily=futures, curves=curves, funding=funding, macro=macro)

pmi = mf.pmi_level(ctx)          # 长表：date, asset, asset_type, factor, value
roll = ft.roll_yield(ctx)
```

评估：

```python
from bondfactor.evaluation.time_series import evaluate_factor_long

prices = ctx.continuous_panel("adj_price")
table = evaluate_factor_long(pd.concat([pmi, roll]), prices, horizons=(1, 5, 20))
print(table.head(20))
```

## Notebooks

| 文件 | 内容 |
|---|---|
| [01_data_overview.ipynb](notebooks/01_data_overview.ipynb) | 离线样本：曲线、carry、期货连续、因子注册表 |
| [02_macro_futures_factors.ipynb](notebooks/02_macro_futures_factors.ipynb) | 真实数据：宏观面板、展期收益率、因子 IC、BH FDR、择时 vs 一直持有 |

## 数据声明

- 仓库**不包含**商业数据或用户提供的原始现券数据。
- `data/sample/` 仅含合成样本，用于离线测试与演示。
- 宏观数据为 akshare 提供的最新 vintage；回测按“参考期结束 + 保守发布滞后”对齐，
  不构成真实实时数据。详见 [docs/DESIGN.md](docs/DESIGN.md) §3。
- 数据接口与字段契约见 [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)。

## 许可证

MIT。上游归属见 [NOTICE](NOTICE)。

## 免责声明

本项目仅用于研究与教育，不构成投资建议。历史回测不代表未来收益。
