# bond-factor-lab

中国债券多因子研究平台：利率债、信用债与国债期货。

> 当前状态：**M0 数据层 + M1 债券/合约工具已完成**；P0 曲线/Carry、动量、流动性因子已接入；下一步 M2 基差/IRR 与现券因子、M3 评估、M4 回测。
> 设计文档见 [docs/DESIGN.md](docs/DESIGN.md)，数据字段见 [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)。

## 定位

- **数据**：国债期货走 akshare；现券使用使用者提供的日度数据（不入库）；曲线、资金面、基准走 akshare。
- **评估内核**：[`ml4t-diagnostic`](https://github.com/ml4t/diagnostic)（MIT）负责 IC、分位收益、换手、HAC、DSR/PBO/CPCV。
- **自建薄层**：债券数据契约、合约/现券工具（转换因子、CTD、基差、IRR）、债券因子库、中性化/正交化、回测。
- **目标**：点时正确、可复现、有测试，而不是一次性 notebook。

## 分层

```
data/          期货、现券、曲线、资金面、宏观、日历、缓存
instruments/   债券定价、久期/凸性/DV01、转换因子、基差/IRR/CTD
factors/       因子注册表与因子实现
processing/    去极值、标准化、中性化、正交化、复合
evaluation/    ml4t-diagnostic 适配 + 时序评估 + 多重检验
backtest/      向量化回测 + 成本 + 换月 + 绩效
viz/           图表
```

依赖方向严格单向：`data → instruments → factors → processing → evaluation → backtest → notebooks`。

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
make fetch    # 拉取期货/曲线/资金面到 data/cache
```

## 快速开始

```python
import pandas as pd
from bondfactor.data.cashbond import load_cash_bond_daily
from bondfactor.instruments.bond import price_from_yield, modified_duration
from bondfactor.processing.orthogonalize import symmetric_orthogonalize

# 1) 现券数据（列名可通过 YAML 映射）
panel = load_cash_bond_daily("data/sample/cash_bond_daily.csv")

# 2) 债券定价与风险
price = price_from_yield(ytm=0.025, coupon_rate=0.027, maturity=10.0, frequency=1)
duration = modified_duration(ytm=0.025, coupon_rate=0.027, maturity=10.0, frequency=1)

# 3) 因子正交化
# X = ...  # 标准化后的因子矩阵（T × K）
# X_orth = symmetric_orthogonalize(X)
```

## 数据声明

- 仓库**不包含**商业数据或用户提供的原始现券数据。
- `data/sample/` 仅含合成样本，用于离线测试与演示。
- 数据接口与字段契约见 [docs/DESIGN.md](docs/DESIGN.md) §3。

## 许可证

MIT。上游归属见 [NOTICE](NOTICE)。

## 免责声明

本项目仅用于研究与教育，不构成投资建议。历史回测不代表未来收益。
