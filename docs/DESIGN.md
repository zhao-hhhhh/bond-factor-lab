# bond-factor-lab 设计文档

> 版本：v0.1（草案） · 日期：2026-11-27 · 状态：已评审，实施中
>
> 实施状态：M0 数据层完成；M1 债券/合约工具核心完成；M2 已接入曲线、Carry/Roll-down、动量、流动性、**宏观基本面**与**期货时间序列**因子（共 29 个）；基差/IRR 与现券截面因子待现券数据到位后接入。
>
> 目标：把“债券因子研究”做成一个**可复现、可扩展、有测试**的中国债券多因子研究平台，而不是一次性 notebook 合集。

---

## 0. 一页摘要

| 项目 | 决策 |
|---|---|
| 项目名 | `bond-factor-lab` |
| 定位 | 中国利率债 / 信用债 / 国债期货的多因子研究平台 |
| 核心框架 | [`ml4t-diagnostic`](https://github.com/ml4t/diagnostic)（MIT，Python 3.12+）负责因子评估与统计校验 |
| 自建部分 | 债券数据层、合约/现券工具、债券因子库、中性化与正交化、回测引擎 |
| 数据 | 国债期货：akshare；现券：用户提供的日度数据；曲线/资金面/基准：akshare |
| 首版范围 | P0 因子（基差/IRR、曲线、Carry、动量、信用利差、流动性、久期）+ 横截面与时间序列评估 + 向量化回测 |
| 非目标 | 实盘交易、订单管理、商业数据再分发、因子动物园、黑箱深度学习 |

**一句话**：`ml4t-diagnostic` 解决“因子算得好不好”，本项目解决“债券因子怎么算、怎么中性化、怎么回测、怎么解释”。

---

## 1. 背景与定位

债券因子研究长期存在三个痛点：

1. **数据不自由**：个券估值、成交、可交割券信息多掌握在 Wind / Choice / iFinD / 中债终端里，开源项目很难复现。
2. **因子不正交**：动量、Carry、久期、信用、流动性高度相关，等权合成会隐性超配某一类风险。
3. **回测不严谨**：未来函数、幸存者偏差、估值价当成交价、忽略资金成本与换手成本。

本项目借鉴海通证券“债券多因子”研报的分析框架（该研报曾由 [`whosquant/security-research`](https://github.com/whosquant/security-research) 个人复现，但该仓库无许可证，**只借鉴方法，不复制代码与数据**），把它工程化：

- 数据层统一成**点时（point-in-time）面板**；
- 因子层统一成**可注册、可测试、可组合**的 `FactorSpec`；
- 评估层复用 `ml4t-diagnostic` 的 IC / 分位 / 换手 / HAC / DSR / PBO；
- 预处理层提供**中性化 + 正交化 + 正交顺序**的完整工具链；
- 回测层显式处理 T+1、成本、换月、资金成本与基准。

### 1.1 为什么不是 Fork 某个仓库

- `china-multi-asset-quant`（MIT）：固收模块值得复用，但它是“股债多资产”平台，依赖 cvxpy/lightgbm/baostock，定位不一致。
- `nelson_siegel_svensson`（MIT）：曲线拟合可复用，但只覆盖 NS/NSS。
- 可转债/债券因子类仓库（Rockyzsu 等）：多为**无许可证**，不能合法复用代码。
- `ml4t-diagnostic`（MIT）：因子评估内核成熟、活跃、许可证干净，适合作为依赖而非 Fork。

因此采用“**成熟内核 + 债券薄层**”的方式：依赖 `ml4t-diagnostic`，自己写债券领域真正缺失的部分，并在 `NOTICE` 中保留上游版权声明。

---

## 2. 目标与非目标

### 2.1 目标

1. **可复现**：一条命令拉取期货/曲线/资金面，一条命令跑完因子评估；样本数据离线可跑，CI 不联网。
2. **点时正确**：所有信号只使用当日收盘及之前可得的数据；宏观数据按发布日滞后；回测 T+1 执行。
3. **因子可组合**：因子注册表统一元数据；支持去极值、标准化、中性化、正交化、复合。
4. **评估严谨**：横截面 IC/RankIC、分位组合、换手、衰减；时间序列 IC、HAC t 值；多重检验校正。
5. **回测可信**：显式成本、换月、资金成本、流动性约束；绩效报告可追溯。
6. **可扩展**：新增因子只需实现一个函数并注册；新增数据源只需实现一个 adapter。

### 2.2 非目标

- 不做实盘交易、订单路由、风控中台。
- 不内置商业数据，不提交用户提供的原始现券数据。
- 不追求“因子越多越好”；首版只做有经济逻辑、可解释的因子。
- 不做黑箱 ML 选券；ML 组合仅作为后续可选扩展，并必须配合 walk-forward 与多重检验校正。

---

## 3. 数据基础

### 3.1 国债期货（akshare，已验证）

| 接口 | 用途 | 输出 |
|---|---|---|
| `ak.get_futures_daily(market="CFFEX", start_date, end_date)` | 全合约日线 | symbol、date、OHLC、volume、open_interest、turnover、settle、pre_settle、variety |
| `ak.futures_zh_daily_sina(symbol="T2603")` | 单合约日线 | date、OHLC、volume、hold、settle |
| `ak.futures_main_sina(symbol="T0")` | 主力连续 | 日期、OHLC、成交量、持仓量、动态结算价 |
| `ak.futures_contract_info_cffex(date)` | 合约元数据 | 合约代码、上市日、最后交易日、涨跌停、品种 |

> 注意：`futures_zh_daily_sina` 的 `settle` 字段在部分合约上为 0，结算价优先用 `get_futures_daily` 的 `settle`；两者交叉校验。

### 3.2 合约规格（M0 以中金所细则校准）

| 品种 | 面值 | 可交割券剩余期限 | 最小变动价位 | 最低保证金 | 上市日 |
|---|---|---|---|---|---|
| TS（2年） | 200 万元 | 1.5–2.25 年 | 0.005 元（部分资料记为 0.002，**待官方细则确认**） | 0.5% | 2018-08-17 |
| TF（5年） | 100 万元 | 4–5.25 年 | 0.005 元 | 1% | 2013-09-06 |
| T（10年） | 100 万元 | ≥ 6.5 年 | 0.005 元 | 2% | 2015-03-20 |
| TL（30年） | 100 万元 | ≥ 25 年 | 0.01 元 | 3.5% | 2023-04-21 |

- 报价方式：百元净价；合约月份：最近三个季月（3/6/9/12）。
- 名义票面利率：3%（用于转换因子）。
- 合约乘数：TS = 20,000 元/点；TF/T/TL = 10,000 元/点。
- 以上参数放在 `instruments/specs.py`，M0 用中金所官方合约细则做一次 golden test。

### 3.3 现券数据（用户提供）

用户提供日度现券数据，覆盖国债、政金债、地方债与信用债。项目不提交、不再分发原始数据；仓库只保留**字段契约、校验规则和合成样本**。

**最低字段**：`date`、`bond_code`、`ytm`。

**推荐字段**：`clean_price`、`dirty_price`、`accrued_interest`、`mod_duration`、`convexity`、`volume`、`amount`、`coupon_rate`、`maturity_date`、`bond_type`、`rating`。

**静态表**：债券代码、名称、类型、发行人、评级、票面利率、付息频率、发行日、到期日、发行规模、存量规模、市场、含权条款、税收属性。

**可交割券信息**：如果现券数据里已有“可交割券列表 / 转换因子”，优先使用；否则由本项目按中金所公式计算（见 §6.2）。

### 3.4 曲线、资金面、基准、宏观（akshare，已验证）

| 数据 | 接口 | 说明 |
|---|---|---|
| 中债收益率曲线 | `ak.bond_china_yield(start_date, end_date)` | 目前可取：国债、AAA 中短票、AAA 商业银行普通债；期限 3M/6M/1Y/3Y/5Y/7Y/10Y/30Y。**单次查询窗口过长会返回空**，按年切分（2017 年至今约 10 次请求） |
| 回购定盘利率 | `ak.interest_rate_repo_query_cm(symbol="回购定盘利率")` | FR001/FR007/FR014，2017 起；`interest_rate_repo_hist_cm` 已失效（只返回单条陈旧记录） |
| 交易所回购 | `ak.bond_repo_hist_em(symbol="204007")` | GC001/GC007/GC014 全历史，作为资金面长样本代理 |
| Shibor | `ak.interest_rate_interbank_em(market="上海银行同业拆借市场", symbol="Shibor人民币", indicator="3月")`（旧名 `rate_interbank`） | 2006 年至今 |
| 国债期货（历史） | `ak.futures_zh_daily_sina(symbol="T2403")` | 按季度合约逐个拉取，约 0.3 s/合约，2018 年至今可用 |
| 国债期货（日频全市场） | `ak.futures_daily(start_date, end_date, market="CFFEX")` | 数据完整但多年窗口极慢，仅用于小窗口校验 |
| 中债综合指数 | `ak.bond_composite_index_cbond()` | 2002 年至今，可作为基准或市场状态变量 |
| 宏观 | `macro_china_pmi`、`macro_china_cpi`、`macro_china_ppi`、`macro_china_money_supply_sina`、`macro_china_social_financing`、`macro_china_industrial_value_added`、`macro_china_gdp` | 月度/季度；按参考期 + 保守发布滞后对齐 |

> 中债曲线接口目前不提供国开曲线；如果用户现券数据覆盖国开债，可在数据层用现券估值自行构建国开曲线，或后续接入其他公开源。

### 3.5 数据契约

所有数据统一为**长表**，字段名固定；adapter 负责把用户文件映射到契约。日期统一为 `datetime64[ns]`（Asia/Shanghai 交易日）。

#### `futures_daily`

| 字段 | 类型 | 说明 |
|---|---|---|
| date | date | 交易日 |
| product | str | TS/TF/T/TL |
| contract | str | 合约代码，如 T2603 |
| open/high/low/close | float | 行情 |
| settle/pre_settle | float | 结算价/前结算价 |
| volume | int | 成交量 |
| open_interest | int | 持仓量 |
| turnover | float | 成交额 |
| source | str | 数据来源 |

#### `futures_contracts`

`contract, product, list_date, last_trade_date, delivery_month, multiplier, tick_size, margin_rate, deliverable_min_years, deliverable_max_years, notional_coupon`

#### `cash_bond_daily`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| date | date | ✓ | 估值/行情日 |
| bond_code | str | ✓ | 债券代码 |
| ytm | float | ✓ | 到期收益率（%） |
| clean_price | float |  | 净价 |
| dirty_price | float |  | 全价 |
| accrued_interest | float |  | 应计利息 |
| mod_duration | float |  | 修正久期 |
| convexity | float |  | 凸性 |
| volume | float |  | 成交量 |
| amount | float |  | 成交额 |
| quality_flag | str |  | 估值/成交/异常标记 |

#### `cash_bond_static`

`bond_code, bond_name, bond_type, issuer, rating, rating_agency, coupon_rate, coupon_frequency, issue_date, maturity_date, issue_amount, outstanding_amount, market, embedded_options, tax_status`

#### `curves_daily`

`date, curve_name, tenor_years, yield_pct, source`

#### `funding_daily`

`date, fr001, fr007, fr014, fdr001, fdr007, fdr014, shibor_on, shibor_3m, source`

#### `benchmark_daily`

`date, index_name, close, source`

#### `macro_monthly`

`indicator, period, release_date, value, unit, source`

- `indicator`：`pmi_mfg`、`pmi_nonmfg`、`cpi_yoy`、`ppi_yoy`、`m1_yoy`、`m2_yoy`、`tsf_increment`、`tsf_rmb_loan`、`iva_yoy`、`gdp_yoy`。
- `period`：月度 `YYYY-MM`，季度 `YYYY-Qn`。
- `release_date`：参考期结束 + 保守滞后（PMI 0 天、CPI/PPI 9 天、M1/M2 与社融 15 天、工业增加值 16 天、GDP 18 天）。
- **vintage 限制**：akshare 只提供最新修订值，不是实时发布值；本项目的宏观因子是“修订后口径 + 点位对齐”，报告中必须注明。

### 3.6 时点、缺失与幸存者偏差

1. **时点规则**：EOD 数据在收盘后可得；`t` 日信号只使用 `≤ t` 的数据；回测在 `t+1` 执行。
2. **宏观发布滞后**：优先使用 `release_date`；若数据源没有发布日，使用保守滞后（PMI：次月第 1 个交易日；CPI：次月第 9 个自然日；M2/社融：次月第 15 个自然日），并写入配置。
3. **评级/发行人财务**：必须有生效日；只有当前快照的数据标记为 `not_pit`，不进入 P0 因子。
4. **缺失值**：估值收益率可前向填充（最多 N 个交易日，默认 5）；成交量/成交额**不填充**；停牌/无估值日保留 NaN，由因子层决定是否剔除。
5. **幸存者偏差**：现券池必须包含研究期内到期、违约、被赎回的债券。如果用户只提供当前存续债券快照，必须在报告中标注“存在幸存者偏差”，并把结论限定为“存续券内部比较”。
6. **估值 vs 成交**：中债估值是模型价；用估值计算的收益是“mark-to-model”。因子评估与回测都必须在报告里注明口径；P0 优先使用估值 + 成交额过滤，P1 再接入成交价。

### 3.7 缓存与样本

- `data/cache/`：akshare 与用户数据的本地缓存（Parquet），`.gitignore`。
- `data/sample/`：少量**合成或公开**样本，供测试与离线演示；不包含用户原始数据。
- 所有 loader 支持 `force_refresh=False`，按 `(source, params)` 哈希缓存。

---

## 4. 上游复用与许可证

| 上游 | 许可证 | 复用方式 | 义务 |
|---|---|---|---|
| [ml4t-diagnostic](https://github.com/ml4t/diagnostic) | MIT | 作为依赖调用（`analyze_signal`、`PortfolioAnalysis`、DSR/PBO/CPCV） | 保留 LICENSE 与版权声明（依赖分发时） |
| [china-multi-asset-quant](https://github.com/DRiaton/china-multi-asset-quant) | MIT | 参考/移植 `carry_roll`、`theoretical_return` 的思路与实现 | 在 `NOTICE` 中注明来源与版权 |
| [nelson_siegel_svensson](https://github.com/luphord/nelson_siegel_svensson) | MIT | 移植 NS/NSS 曲线类与 OLS 校准 | 在 `NOTICE` 中注明来源与版权 |
| [alphalens-reloaded](https://github.com/stefan-jansen/alphalens-reloaded) | Apache-2.0 | 备选评估内核；不默认依赖 | 若复用代码，保留 NOTICE |
| [whosquant/security-research](https://github.com/whosquant/security-research) | 无许可证 | **只借鉴方法论**，不复制代码/数据 | 在文档中致谢 |
| akshare | MIT | 数据接口依赖 | 保留 LICENSE |

项目自身采用 **MIT**。`NOTICE` 文件集中列出上述归属。

---

## 5. 总体架构

```
┌──────────────────────────────────────────────────────────────┐
│  notebooks/  研究示例：数据概览、基差、曲线、因子评估、正交化、回测 │
├──────────────────────────────────────────────────────────────┤
│  evaluation/   ml4t-diagnostic 适配 + 时序评估 + 多重检验        │
│  backtest/     向量化回测 + 成本 + 换月 + 绩效                  │
├──────────────────────────────────────────────────────────────┤
│  factors/      因子注册表 + 基差/曲线/动量/价值/流动性/结构/资金面 │
│  processing/   去极值、标准化、中性化、正交化、复合               │
├──────────────────────────────────────────────────────────────┤
│  instruments/  债券定价、久期/凸性/DV01、转换因子、CTD、发票价格   │
├──────────────────────────────────────────────────────────────┤
│  data/         期货、现券、曲线、资金面、宏观、日历、缓存          │
└──────────────────────────────────────────────────────────────┘
```

**依赖方向**：`data` ← `instruments` ← `factors` ← `processing` ← `evaluation` ← `backtest` ← `notebooks`。反向依赖禁止；`evaluation` 不直接读文件，只接收标准面板。

---

## 6. 模块设计

### 6.1 `data/`

| 模块 | 职责 |
|---|---|
| `futures.py` | 拉取 CFFEX 全合约日线；解析合约元数据；构建主力连续与换月表 |
| `cashbond.py` | 读取用户 CSV/Parquet/Excel；列名映射；schema 校验；质量标记 |
| `curves.py` | 中债曲线拉取；透视成 `date × tenor`；NS/NSS 拟合接口 |
| `funding.py` | FR/FDR/Shibor 拉取；对齐到交易日 |
| `macro.py` | 宏观数据拉取与发布日滞后对齐 |
| `calendar.py` | 交易日历（期货/现券/银行间取并集）；换月日、缴款日 |
| `cache.py` | 哈希缓存、Parquet 读写、强制刷新 |
| `validate.py` | 字段、主键、重复、缺失、异常值校验；输出数据质量报告 |

**关键设计**：

- 所有 loader 返回**标准长表**，不返回“某个接口的原始列名”。
- `cashbond.py` 用 YAML 配置列映射，例如：

```yaml
cash_bond_columns:
  date: "估值日期"
  bond_code: "债券代码"
  ytm: "中债估值收益率"
  clean_price: "净价"
  dirty_price: "全价"
  mod_duration: "修正久期"
  amount: "成交额"
```

- 数据质量报告包含：覆盖日期、债券数、字段缺失率、重复主键、收益率异常跳变、成交额为零占比、存续/到期分布。

### 6.2 `instruments/`

#### 债券定价与风险

对固定利率、年付息 `f` 次的债券：

```
P = Σ_{i=1..N} (C/f) / (1 + y/f)^(f·t_i) + 100 / (1 + y/f)^(f·T)
```

- `price_from_yield(ytm, coupon_rate, maturity, frequency, face=100)`
- `yield_from_price(price, ...)`：`scipy.optimize.brentq`
- `accrued_interest(...)`：按实际天数/付息周期
- `macaulay_duration` / `modified_duration` / `convexity` / `dv01`
- `total_return(...)`：全价 + 期间票息
- `carry_rolldown(...)`：见 §8.2

**验收**：平价债券价格 = 100；零息债闭式解；久期/凸性与数值微分一致（相对误差 < 1e-6）。

#### 国债期货

- `conversion_factor(coupon_rate, maturity, frequency, delivery_date)`：中金所公式
- `invoice_price(futures_price, cf, accrued_interest)`
- `basis(clean_price, futures_price, cf)`
- `carry(...)`：票息应计 − 回购资金成本
- `net_basis = basis − carry`
- `irr(...)`：持有到交割的隐含回购利率
- `ctd(deliverables)`：净基差最小 / IRR 最大
- `deliverable_bonds(contract, cash_bond_static)`：按品种剩余期限与发行期限筛选

转换因子（中金所，名义票面利率 3%）：

```
CF = 1/(1+r/f)^(x·f) · [c/f + c/r + (1 − c/r)/(1+r/f)^(n−1)] − c/f · (1 − x·f)
```

其中 `r = 3%`，`f` 为年付息次数，`c` 为票面利率，`x` 为交割月首日至下一付息日的年化时间，`n` 为剩余付息次数。

**验收**：用中金所公布的转换因子做 golden test；基差/IRR 在合成数据上满足到期收敛恒等式。

### 6.3 `factors/`

统一注册表：

```python
@dataclass(frozen=True)
class FactorSpec:
    name: str                 # 唯一名，如 "basis"
    category: str             # basis/curve/momentum/value/liquidity/structure/funding/calendar
    description: str
    required_fields: tuple[str, ...]
    direction: int            # +1 越大越好，-1 越小越好
    frequency: str            # "D"
    priority: str             # P0/P1/P2
    compute: Callable[[FactorContext], pd.DataFrame]
```

`FactorContext` 提供：现券面板、静态表、期货日线、曲线、资金面、合约规格、参数。因子函数**只读 context，不读文件、不访问网络**，保证可测试。

输出统一为长表：

```
date | asset | asset_type | factor | value
```

`asset_type ∈ {bond, futures, spread, tenor}`；横截面因子用 `bond/futures`，曲线/价差因子用 `spread/tenor`。

### 6.4 `processing/`

| 步骤 | 方法 | 说明 |
|---|---|---|
| 去极值 | MAD（5×MAD）或分位裁剪（1%/99%） | 按日横截面 |
| 标准化 | z-score 或 rank | 按日横截面 |
| 中性化 | 横截面 OLS 残差 / 分组 demean | 控制久期、规模、评级、品种 |
| 正交化 | 对称正交（Löwdin）或 Gram-Schmidt | 见 §9 |
| 复合 | 等权、IC 加权、ICIR 加权、自定义 | 权重必须 walk-forward |

**中性化默认暴露**：

- `mod_duration`（二次项）
- `log(outstanding_amount)`（规模）
- 评级哑变量（AAA/AA+/AA/AA-/A+ 及以下）
- 品种哑变量（国债/国开/农发/进出口/地方/信用）

信用因子研究时，**默认剔除久期暴露**，否则“信用利差因子”会退化成“久期因子”。

### 6.5 `evaluation/`

#### 横截面（P0）

```python
def evaluate_cross_section(
    factor_panel,          # date, asset, factor
    price_panel,           # date, asset, price（总收益指数或超额收益指数）
    periods=(1, 5, 20, 60),
    quantiles=5,
    min_assets=10,
) -> SignalResult:
    ...
```

内部调用 `ml4t.diagnostic.analyze_signal(factor, prices, periods=..., quantiles=...)`，补充：

- 因子方向统一为“越大越好”（`direction=-1` 时取负）；
- 超额收益指数构造：`price_t = Π(1 + r_excess)`，使 `analyze_signal` 的远期收益就是超额收益；
- 输出 IC、RankIC、IC t 值、ICIR、分位收益、多空价差、单调性、换手、半衰期。

#### 时间序列（P0）

用于曲线因子、资金面因子、期货择时：

- Spearman IC（signal_t vs forward_return_{t+1..t+h}）
- Newey-West/HAC t 值
- 命中率、多空累计收益、Sharpe、最大回撤、换手
- 滚动 IC 与子区间稳定性

#### 稳定性与多重检验（P1）

- 滚动 IC、子区间 IC、因子相关性矩阵、VIF
- Deflated Sharpe Ratio（DSR）
- Probability of Backtest Overfitting（PBO）
- FDR / White's Reality Check
- 所有试验次数必须记录；不允许“只报告最好的参数”。

### 6.6 `backtest/`

| 组件 | 设计 |
|---|---|
| 执行 | `t` 日收盘出信号，`t+1` 收盘/开盘成交；默认 `t+1` 收盘 |
| 成本 | 现券单边 `bp`（可配置，默认 10bp）；期货单边 `bp` + 每手固定费；换月成本 |
| 资金成本 | 期现套利/持有现券时计入回购成本（FR007/FDR007）；期货保证金不计入收益分母，但报告资金占用 |
| 约束 | 现券只做多（P0 不支持融券）；期货可多空；单券权重上限；组合久期偏离上限；流动性过滤（成交额/估值） |
| 换月 | 主力合约按持仓量切换；换月窗口与成本可配置 |
| 绩效 | `ml4t.diagnostic.PortfolioAnalysis` + 自建归因（久期、曲线、信用、Carry、选券） |

**策略模板（P0）**：

1. **现券多因子多头**：复合因子前 20%，久期中性，月度调仓，T+1，10bp 成本。
2. **期货曲线择时**：斜率/曲度 z-score 决定 T/TF/TS/TL 的多空与久期暴露。
3. **期现基差**：IRR > 资金成本时做多现券 + 空期货，持有至收敛；显式计入回购与交割成本。

### 6.7 `viz/`

- 曲线快照、曲线动画、利差历史、因子 IC 热力图、分位收益、因子相关性、回测净值/回撤。
- 遵循数据可视化规范：单一坐标轴、类别色固定顺序、≥2 条序列必有图例、网格弱化。
- Notebook 输出静态图；如需交互图，用 `ml4t-diagnostic[viz]` 的 Plotly。

---

## 7. 因子清单（P0/P1/P2）

> 方向：`+1` 表示因子值越大，预期未来收益越高；`−1` 反之。所有因子按日横截面计算，除非注明“时序”。

### 7.1 期现/基差（P0）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F01 | 基差 | `clean_price − futures_price × CF` | 现券净价、期货、CF | −1 |
| F02 | 净基差 | `basis − carry` | 同上 + 资金成本 | −1 |
| F03 | IRR | 持有至交割的隐含回购利率 | 现券全价、发票价格 | +1 |
| F04 | 基差动量 | `Δbasis`（5/20 日） | 基差序列 | −1 |
| F05 | 基差分位 | 滚动 252 日分位 | 基差序列 | −1 |
| F06 | CTD 切换 | CTD 是否切换 / CTD 久期变化 | 可交割券 | 事件 |

### 7.2 曲线（P0/P1）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F07 | 曲线水平 | NS β0 / 第一主成分 | 中债曲线 | 时序 |
| F08 | 曲线斜率 | `y(10Y) − y(2Y)`（或 10Y−1Y） | 曲线 | +1 |
| F09 | 曲线曲度 | `2·y(5Y) − y(2Y) − y(10Y)` | 曲线 | +1 |
| F10 | Carry | 票息 + 骑乘（见 §8.2） | 曲线、债券静态 | +1 |
| F11 | Roll-down | 持有 h 年的曲线下滑收益 | 曲线 | +1 |
| F12 | 远期偏离 | 远期利率 − 当前即期 | 曲线 | 时序 |
| F13 | 蝶式价差 | 2s5s10s / 5s10s30s | 曲线 | 均值回归 |

### 7.3 动量/反转（P0）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F14 | 收益率动量 | `−Δy`（5/20/60 日） | 现券收益率 | +1 |
| F15 | 价格动量 | 过去 20/60 日总收益 | 现券全价 | +1 |
| F16 | 短期反转 | 过去 5 日收益取负 | 现券全价 | −1 |
| F17 | 曲线动量 | 斜率变化 | 曲线 | 时序 |

### 7.4 价值/利差（P0/P1）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F18 | 估值偏离 | `y − NS/NSS拟合值` | 现券、曲线 | −1 |
| F19 | 信用利差 | `y_credit − y_govt(同期限)` | 现券、国债曲线 | −1 |
| F20 | 税收利差 | `y_国开 − y_国债` | 现券 | 均值回归 |
| F21 | 新老券利差 | 新券收益率 − 老券收益率 | 现券 | −1 |
| F22 | 利差分位 | 信用利差滚动分位 | 利差序列 | −1 |

### 7.5 流动性（P0/P1）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F23 | 成交额 | 过去 20 日平均成交额 | 现券 | +1 |
| F24 | Amihud | `mean(|r| / amount)` | 现券 | −1 |
| F25 | 最近成交间隔 | 距最近成交日的天数 | 现券 | −1 |
| F26 | 期货活跃度 | 成交量/持仓量、OI 变化 | 期货 | 事件 |

### 7.6 结构/条款（P0）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F27 | 修正久期 | 直接取 `mod_duration` | 现券 | 中性化用 |
| F28 | 凸性 | 直接取 `convexity` | 现券 | 中性化用 |
| F29 | 剩余期限 | `maturity_date − date` | 静态表 | +1（曲线陡峭时） |
| F30 | 票面/当前收益率 | `coupon_rate`、`coupon/clean_price` | 静态表 | +1 |
| F31 | 评级 | 评级序数（AAA=5 … A=1） | 静态表 | +1 |
| F32 | 存量规模 | `log(outstanding_amount)` | 静态表 | +1 |

### 7.7 资金面/宏观（P1/P2）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F33 | 资金利率 | FR007/FDR007 水平与变化 | 资金面 | 时序 |
| F34 | 资金面利差 | `repo − 政策利率` | 资金面 | 时序 |
| F35 | Shibor 动量 | 3M Shibor 20 日变化 | 资金面 | 时序 |
| F36 | 债券供给 | 国债/地方债净发行 | 发行数据 | 时序 |
| F37 | 宏观 surprise | PMI/CPI 实际 − 预期 | 宏观 | 时序 |

### 7.8 跨期/跨品种（P1）

| ID | 因子 | 定义 | 数据 | 方向 |
|---|---|---|---|---|
| F38 | 跨期价差 | 当季 − 下季 | 期货 | 均值回归 |
| F39 | 跨品种价差 | T−TF、T−TL、2TF−T | 期货 | 曲线交易 |
| F40 | 展期收益率 | 远月/近月年化 | 期货 | +1 |

**实施进度（2026-11-27）**

- 已实现：F07–F11（曲线水平/斜率/曲度/carry/roll-down）、F14–F16 的期货版本、
  F26（期货活跃度）、F33–F35（资金面，见 `macro_real_policy_rate`、`macro_funding_stress`）、
  F37 的近似版本（无一致预期数据，用滚动 z 值代替 surprise）、F40（展期收益率）。
- 已实现但属于新增：宏观增长/通胀/信用脉冲类因子（PMI、CPI、PPI、M1/M2、社融、工业增加值），
  见 `docs/FACTORS.md`。
- 待现券数据：F01–F06（基差/IRR/CTD）、F18–F25（估值偏离、信用利差、新老券、流动性）、
  F27–F32（久期/凸性/规模等中性化变量）。计算内核已在 `instruments/conversion.py` 与
  `instruments/ctd.py` 就位。

---

## 8. 收益与目标变量

### 8.1 现券总收益

```
r_total(t, t+h) = [P_dirty(t+h) + Coupons(t, t+h) − P_dirty(t)] / P_dirty(t)
```

- 若只有净价：`P_dirty = P_clean + AI`。
- 若只有收益率：近似

```
r_total ≈ y(t)·h/365 − D_mod(t)·Δy + 0.5·C(t)·Δy²
```

近似公式必须标记 `quality_flag="approx"`，并在报告中说明。

### 8.2 Carry 与 Roll-down

- Carry：票息应计（或 `y·h`）− 回购资金成本。
- Roll-down：持有 h 年后，债券剩余期限缩短，沿曲线下滑带来的价格变化：

```
roll = −D_mod · [y(T−h) − y(T)]
E[r] ≈ carry + roll
```

其中 `y(T)` 为当前同期限收益率，`y(T−h)` 为曲线在 `T−h` 处的收益率。曲线向上倾斜时 `y(T−h) < y(T)`，roll 为正。

### 8.3 超额收益（信用/选券因子的目标变量）

```
r_excess = r_total − r_govt_duration_matched
```

`r_govt_duration_matched` 用同修正久期的国债（曲线插值后重定价）计算。这样信用债因子不会退化成“久期因子”。

### 8.4 期货收益

- 主力连续：按持仓量选主力；换月日做**比例复权**，避免价格跳空。
- 单合约收益：`(close_t − close_{t−1}) / close_{t−1}`；结算价版本用于保证金/基差。
- 跨期/跨品种：按合约乘数换算成同名义本金后的价差收益。

### 8.5 预测周期

默认 `1/5/20/60` 个交易日；信用债流动性差，横截面评估以 `20/60` 日为主，`1/5` 日仅作参考。

---

## 9. 正交化设计

### 9.1 为什么正交化

研报的核心观察：动量、Carry、久期、信用、流动性之间高度相关；等权合成会隐性超配某一风险。正交化后，每个因子的边际信息更清晰，权重分配更可控。

### 9.2 方法

给定标准化后的因子矩阵 `X`（T×K）：

1. **对称正交（Löwdin，默认）**

```
S = XᵀX / T
X_orth = X · S^(−1/2)
```

- 与因子顺序无关；
- 输出列两两不相关；
- 适合作为默认方法。

2. **Gram-Schmidt（顺序正交）**

```
f1_orth = f1
f2_orth = f2 − proj(f2 | f1)
f3_orth = f3 − proj(f3 | f1, f2)
...
```

- 与顺序有关；
- 适合回答“在动量之后，Carry 还有多少增量信息”；
- 必须显式记录顺序。

3. **对称正交 + 顺序敏感性分析**

- 对 K! 或抽样顺序分别做 Gram-Schmidt，观察因子 IC 的分布；
- 报告“正交顺序对结论的影响”。

### 9.3 诊断

- 正交前后相关矩阵；
- VIF、条件数；
- 每个因子的方差保留比例；
- 正交前后 IC / ICIR / 分位价差的变化；
- 正交顺序敏感性。

**验收**：对称正交后任意两列相关系数绝对值 < 1e-8；Gram-Schmidt 残差与已选因子正交（< 1e-10）。

---

## 10. 回测设计

### 10.1 执行与成本

| 项目 | 默认值 | 说明 |
|---|---|---|
| 信号时点 | `t` 日收盘 | 只用 `≤ t` 的数据 |
| 执行时点 | `t+1` 收盘 | 可配置为 `t+1` 开盘 |
| 现券成本 | 10 bp/边 | 可配置；按成交名义本金 |
| 期货成本 | 1 bp/边 + 2 元/手 | 可配置 |
| 换月成本 | 1 bp/边 | 主力切换时计入 |
| 资金成本 | FR007/FDR007 | 期现套利、持有现券时计入 |
| 流动性过滤 | 20 日均成交额 > 阈值 | 低于阈值的债券不进入组合 |

### 10.2 约束

- 现券只做多；单券权重 ≤ 5%；组合久期偏离基准 ≤ ±1 年。
- 期货可多空；保证金占用单独报告，不混入收益率分母。
- 信用债组合按评级/品种设权重上限，避免集中度。
- 所有约束写入配置，回测报告必须列出。

### 10.3 基准与绩效

- 基准：中债综合指数（默认）；可切换中债国债总财富指数或用户提供的基准。
- 绩效：年化收益、波动、Sharpe、Sortino、最大回撤、Calmar、换手、胜率、暴露（久期/信用/品种）。
- 归因：久期、曲线、信用、Carry、选券、成本。

### 10.4 防过拟合

- Walk-forward：训练/验证/测试严格按时间切分；测试集只用一次。
- 参数网格必须全部记录；报告 DSR、PBO、FDR。
- 因子筛选在训练集完成，测试集不回头调参。
- 报告“样本外”结果，而不是全样本最优结果。

---

## 11. 目录结构

```
bond-factor-lab/
├── pyproject.toml
├── README.md
├── LICENSE
├── NOTICE
├── .gitignore
├── .github/workflows/ci.yml
├── docs/
│   ├── DESIGN.md
│   ├── DATA_SCHEMA.md
│   └── METHODOLOGY.md
├── src/bondfactor/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── futures.py
│   │   ├── cashbond.py
│   │   ├── curves.py
│   │   ├── funding.py
│   │   ├── macro.py
│   │   ├── calendar.py
│   │   ├── cache.py
│   │   └── validate.py
│   ├── instruments/
│   │   ├── specs.py
│   │   ├── bond.py
│   │   ├── conversion.py
│   │   └── ctd.py
│   ├── factors/
│   │   ├── registry.py
│   │   ├── context.py
│   │   ├── basis.py
│   │   ├── curve.py
│   │   ├── momentum.py
│   │   ├── value.py
│   │   ├── liquidity.py
│   │   ├── structure.py
│   │   ├── funding.py
│   │   └── calendar.py
│   ├── processing/
│   │   ├── clean.py
│   │   ├── neutralize.py
│   │   ├── orthogonalize.py
│   │   └── combine.py
│   ├── evaluation/
│   │   ├── cross_section.py
│   │   ├── time_series.py
│   │   ├── stability.py
│   │   └── multiple_testing.py
│   ├── backtest/
│   │   ├── engine.py
│   │   ├── costs.py
│   │   ├── portfolio.py
│   │   └── report.py
│   ├── viz/
│   │   └── plots.py
│   └── utils/
│       ├── dates.py
│       └── types.py
├── notebooks/
│   ├── 01_data_overview.ipynb
│   ├── 02_futures_basis.ipynb
│   ├── 03_curve_factors.ipynb
│   ├── 04_cashbond_factors.ipynb
│   ├── 05_orthogonalization.ipynb
│   └── 06_backtest.ipynb
├── scripts/
│   ├── fetch_data.py
│   └── build_sample.py
├── tests/
│   ├── conftest.py
│   ├── test_bond.py
│   ├── test_conversion.py
│   ├── test_basis.py
│   ├── test_factors.py
│   ├── test_processing.py
│   ├── test_evaluation.py
│   ├── test_backtest.py
│   └── test_no_lookahead.py
└── data/
    ├── sample/
    └── cache/          # .gitignore
```

---

## 12. 里程碑与验收

### M0：数据与骨架（1–2 天）

- 仓库骨架、`pyproject.toml`、CI、ruff、pytest。
- 期货 loader + 合约元数据 + 主力连续。
- 现券 adapter（列映射、schema 校验、质量报告）。
- 曲线/资金面/基准 loader。
- 合成样本 + 离线测试。
- **验收**：`pytest` 全绿；`scripts/fetch_data.py` 能拉取指定区间；数据质量报告可读。

### M1：债券与合约工具（1–2 天）

- 债券定价、YTM、久期、凸性、DV01。
- 转换因子、发票价格、基差、净基差、IRR、CTD。
- **验收**：平价债券 = 100；零息债闭式解；转换因子 golden test；基差/IRR 恒等式。

### M2：P0 因子库（2–3 天）

- `FactorSpec` 注册表 + P0 因子。
- 因子文档（定义、数据、方向、经济逻辑）。
- Notebook 02/03。
- **验收**：因子面板可复现；无未来函数测试；因子值与手工计算一致。

### M3：预处理与评估（2–3 天）

- 去极值、标准化、中性化、对称正交、Gram-Schmidt。
- `evaluate_cross_section` 封装 ml4t；`evaluate_time_series`。
- Notebook 04/05。
- **验收**：IC/分位/换手输出正确；正交后相关 < 1e-8；正交顺序敏感性报告。

### M4：回测（2–3 天）

- 向量化引擎、成本、换月、基准、绩效。
- 三个策略模板。
- Notebook 06。
- **验收**：空信号收益为 0；成本单调；无负净值；绩效报告可复现。

### M5：文档与发布（1 天）

- README、METHODOLOGY、DATA_SCHEMA、NOTICE。
- 一键复现脚本。
- **验收**：全新 clone → 安装 → 跑通样本 < 10 分钟。

---

## 13. 测试策略

| 类型 | 内容 |
|---|---|
| 单元测试 | 债券定价、久期/凸性、转换因子、基差/IRR、Carry/Roll-down、NS/NSS |
| Golden test | 中金所转换因子、已知债券价格、已知 IRR |
| 属性测试 | 对称正交后相关性为 0；Gram-Schmidt 残差正交；价格对收益率单调 |
| 无未来函数 | 截断未来数据，历史信号不变；宏观按发布日滞后 |
| 集成测试 | 合成数据端到端：数据 → 因子 → 评估 → 回测 |
| CI | Python 3.12/3.13；不联网；ruff + pytest；覆盖率门槛 |

---

## 14. 风险与限制

| 风险 | 影响 | 缓解 |
|---|---|---|
| 现券数据质量/覆盖不足 | 因子失真、样本偏差 | schema 校验、质量报告、流动性过滤、缺失规则 |
| 幸存者偏差 | 高估收益 | 要求包含到期/违约券；否则标注限制 |
| 估值价当成交价 | 回测不可交易 | 明确 mark-to-model；P1 接入成交价 |
| 个券流动性差 | 换手/成本失真 | 成交额过滤、成本敏感度分析 |
| 期货换月/CTD 切换 | 收益跳空、基差断点 | 比例复权、换月表、CTD 事件标记 |
| 多重检验/过拟合 | 假阳性因子 | DSR/PBO/FDR、walk-forward、记录全部试验 |
| 数据接口变更 | 拉数失败 | adapter 隔离、缓存、CI 不依赖网络 |
| ml4t-diagnostic 较新 | API 变动 | 固定版本区间、封装适配层、回归测试 |
| 数据许可 | 不能公开原始数据 | 原始数据不入库；只保留合成样本与字段契约 |

**免责声明**：本项目仅用于研究与教育，不构成投资建议。历史回测不代表未来收益。

---

## 15. 待确认事项

1. **现券数据样例**：能否先给一份脱敏样例（哪怕 5 个债券 × 20 天），确认字段与格式？
2. **覆盖范围**：国债/国开/农发/进出口/地方/信用各多少只？时间区间？是否包含已到期/违约券？
3. **估值口径**：是每日中债估值，还是成交价/中债估值混合？是否含应计利息、久期、凸性？
4. **可交割券**：数据里是否已有可交割券列表/转换因子？没有的话我们按中金所公式算。
5. **基准**：默认中债综合指数，还是你们内部基准？
6. **多空约束**：现券是否只做多？期现套利是否需要计入回购/融券成本？
7. **宏观因子**：首版是否纳入 PMI/CPI/社融等宏观因子，还是先做纯债市因子？
8. **公开仓库**：确认 `bond-factor-lab` 公开，但用户现券数据不入库。

---

## 16. 参考

- 中金所国债期货合约细则与转换因子公式（以官方发布为准）。
- [ml4t-diagnostic 文档](https://www.ml4trading.io/docs/diagnostic/)：`analyze_signal`、`PortfolioAnalysis`、DSR/PBO/CPCV。
- [akshare 文档](https://akshare.akfamily.xyz/)：国债期货、中债曲线、回购定盘利率、中债综合指数。
- Nelson & Siegel (1987)；Svensson (1994)；Diebold & Li (2006)：收益率曲线因子模型。
- 海通证券债券多因子研报（方法论参考；个人复现见 [whosquant/security-research](https://github.com/whosquant/security-research)，无许可证，仅借鉴方法）。
- [china-multi-asset-quant](https://github.com/DRiaton/china-multi-asset-quant)（MIT）：Carry/Roll-down 与债券信号实现参考。
- [nelson_siegel_svensson](https://github.com/luphord/nelson_siegel_svensson)（MIT）：NS/NSS 实现参考。

---

> 评审通过后，按 M0 → M5 推进；每个里程碑结束提交一次可运行版本，并在 README 更新进度。
