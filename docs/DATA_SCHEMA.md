# 数据契约

本文件定义 `bond-factor-lab` 的输入/输出字段。所有数据都是**长表**；日期统一为 `Asia/Shanghai` 交易日（时区无关的 `datetime64[ns]`）。

## 单位约定

| 数据 | 单位 |
|---|---|
| 现券 `ytm` / `coupon_rate` / 曲线 `yield_pct` | **百分数**（2.5 表示 2.5%） |
| `clean_price` / `dirty_price` / `accrued_interest` | 每 100 元面值 |
| 期货 `close` / `settle` | 每 100 元面值（百元净价） |
| `amount` | 元 |
| `volume` | 手/张（按数据源原样） |
| 债券函数（`instruments.bond`）入参 | **小数**（0.025 表示 2.5%） |

## 1. 现券日度 `cash_bond_daily`

最低要求三列：`date`、`bond_code`、`ytm`。

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| date | date | ✓ | 估值日/交易日 |
| bond_code | str | ✓ | 债券代码（保留前导零） |
| ytm | float | ✓ | 到期收益率（%） |
| clean_price | float |  | 净价 |
| dirty_price | float |  | 全价 |
| accrued_interest | float |  | 应计利息 |
| mod_duration | float |  | 修正久期 |
| convexity | float |  | 凸性 |
| volume | float |  | 成交量 |
| amount | float |  | 成交额 |
| bond_name | str |  | 债券简称 |
| bond_type | str |  | 国债/国开/农发/进出口/地方债/信用债 |
| rating | str |  | 外部评级（AAA/AA+/…） |
| quality_flag | str |  | 由 adapter 生成，不需要提供 |

> 基差、IRR、Carry、骑乘与个券横截面因子都依赖 `clean_price`、`dirty_price`、`accrued_interest`、`mod_duration`、`amount`。只有 `ytm` 时，收益只能走近似公式（见 `docs/DESIGN.md` §8.1），精度会下降。

## 2. 现券静态表 `cash_bond_static`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| bond_code | str | ✓ | 债券代码 |
| bond_name | str |  | 简称 |
| bond_type | str |  | 券种 |
| issuer | str |  | 发行人 |
| rating | str |  | 外部评级 |
| rating_agency | str |  | 评级机构 |
| coupon_rate | float |  | 票面利率（%） |
| coupon_frequency | int |  | 年付息次数（1/2/4） |
| issue_date | date |  | 发行日/起息日 |
| maturity_date | date |  | 到期日 |
| issue_amount | float |  | 发行规模 |
| outstanding_amount | float |  | 存量规模 |
| market | str |  | 银行间/交易所 |
| embedded_options | str |  | 含权条款 |
| tax_status | str |  | 免税/应税 |

## 3. 国债期货日度 `futures_daily`

由 akshare 自动生成；字段如下。

| 字段 | 说明 |
|---|---|
| date | 交易日 |
| product | TS / TF / T / TL |
| contract | 合约代码，如 T2603 |
| open/high/low/close | 行情 |
| volume | 成交量 |
| open_interest | 持仓量 |
| turnover | 成交额（Sina 合约档案无此字段，为 NaN） |
| settle/pre_settle | 结算价/前结算价（Sina 档案的 settle 可能为 0） |
| source | 数据来源（`akshare.futures_daily` 或 `akshare.futures_zh_daily_sina`） |

> 历史构建推荐用 `fetch_futures_history()`：按季度合约逐个月拉取 Sina 档案（约 0.3 s/合约），
> 2018 年至今可用；`fetch_futures_daily()` 数据更全但多年窗口非常慢，适合小窗口核对。

## 4. 收益率曲线 `curves_daily`

| 字段 | 说明 |
|---|---|
| date | 交易日 |
| curve_name | 曲线名称（中债国债/AAA中短票/AAA商行） |
| tenor_years | 期限（年）：0.25/0.5/1/3/5/7/10/30 |
| yield_pct | 收益率（%） |
| source | 数据来源 |

## 5. 资金面 `funding_daily`

| 字段 | 说明 |
|---|---|
| date | 交易日 |
| gc001/gc007/gc014 | 交易所回购收盘利率（%，EastMoney 204001/204007/204014） |
| fr001/fr007/fr014 | 银行间回购定盘利率（%，2023-11 起可用） |
| shibor_on/shibor_3m | Shibor 隔夜 / 3M（%） |

> DR007 / FDR007 在免费接口中不可用：`interest_rate_repo_hist_cm` 无论查询区间
> 都只返回一条 2023-12-06 的陈旧记录。因此实际利率因子默认使用 GC007，
> 可在 `FactorContext.params["funding_rate"]` 中切换为 `fr007`。

## 6. 宏观 `macro_panel`

| 字段 | 说明 |
|---|---|
| indicator | `pmi_mfg` / `pmi_nonmfg` / `cpi_yoy` / `ppi_yoy` / `m1_yoy` / `m2_yoy` / `tsf_increment` / `tsf_rmb_loan` / `iva_yoy` / `gdp_yoy` |
| period | 参考期：月度 `YYYY-MM`，季度 `YYYY-Qn` |
| release_date | 首次可见日期（参考期结束 + 保守滞后） |
| value | 数值（PMI 为指数，其余为 % 或亿元） |
| unit | `index` / `%` / `亿元` |
| source | 数据来源 |

宽表由 `macro_wide(panel, calendar)` 生成：按 `release_date` 做 backward as-of join，
超过 `max_lag_days`（默认 120 天）未更新则置 NaN。

## 7. 列映射

现券文件的列名不需要改；用 YAML 映射即可：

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

```python
from bondfactor.data.cashbond import load_cash_bond_daily

panel = load_cash_bond_daily("my_file.xlsx", mapping_path="configs/cash_columns.yaml")
```

内置别名覆盖常见中英文列名（见 `src/bondfactor/data/cashbond.py` 的 `DEFAULT_COLUMN_ALIASES`）。

## 8. 校验与质量标记

`load_cash_bond_daily` 会：

- 解析日期、统一债券代码（数字代码补足 6 位）
- 检查必需字段，缺失时抛出 `ValueError`
- 按 `(date, bond_code)` 去重、排序
- 生成 `quality_flag`：`ok` / `no_ytm` / `no_price` / `no_trade`（可组合）

`bondfactor.data.validate.check_cash_bond_daily` 输出质量报告：覆盖日期、债券数、字段缺失率、重复主键、收益率跳变、零成交额占比。
