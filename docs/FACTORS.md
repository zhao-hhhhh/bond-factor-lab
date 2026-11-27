# 因子清单

> 由 `bondfactor.factors.list_factors()` 生成；新增因子后运行
> `python -c "from bondfactor.factors import list_factors; print(list_factors().to_markdown(index=False))"`
> 重新生成本表。

## 约定

- 因子统一输出长表：`date, asset, asset_type, factor, value`。
  - 曲线因子 `asset` 是期限或价差标签（如 `10Y`、`10Y-2Y`）；
  - 期货因子 `asset` 是品种（`TS`/`TF`/`T`/`TL`）；
  - 现券因子 `asset` 是债券代码。
- `direction` 是因子与**未来债券收益**的预期关系：`1` 正向、`-1` 反向、`0` 无先验。
  例如 `macro_pmi_level` 的 `-1` 表示“景气度越高，未来债券收益越低”。
- 评估输出中 `ic` 保留因子原始符号，`timing_tstat`、`ann_return`、`sharpe`
  已按 `direction` 调整，正值代表符合注册方向。
- 宏观因子是市场级信号，广播到四个期货品种；期货时间序列因子按品种分别计算。

## 注册表

| name                     | category       |   direction | priority   | frequency   | required_fields                                                 | description                                                          |
|:-------------------------|:---------------|------------:|:-----------|:------------|:----------------------------------------------------------------|:---------------------------------------------------------------------|
| carry_roll_10y           | curve          |           1 | P0         | D           | curves_daily                                                    | 10Y 国债 Carry + Roll-down 年化预期收益                              |
| curve_level              | curve          |           0 | P0         | D           | curves_daily                                                    | 关键期限平均收益率（曲线水平）                                       |
| curve_slope              | curve          |           1 | P0         | D           | curves_daily                                                    | 10Y-2Y 期限利差（曲线斜率）                                          |
| fut_mom_20               | futures_ts     |           1 | P0         | D           | futures_daily                                                   | 国债期货连续合约 20 日价格动量                                       |
| fut_mom_60               | futures_ts     |           1 | P0         | D           | futures_daily                                                   | 国债期货连续合约 60 日价格动量                                       |
| fut_roll_yield           | futures_ts     |           1 | P0         | D           | futures_daily                                                   | 近远月合约年化展期收益率（正 = 近月贴水/远月升水）                   |
| amihud_20d               | liquidity      |          -1 | P0         | D           | cash_bond_daily, dirty_price, amount                            | 20 日 Amihud 非流动性                                                |
| avg_amount_20d           | liquidity      |           1 | P0         | D           | cash_bond_daily, amount                                         | 20 日平均成交额                                                      |
| macro_cpi_state          | macro          |           1 | P0         | D           | macro.cpi_yoy                                                   | 通胀状态分（CPI 同比三年滚动 z 值取负，越高越利多债券）              |
| macro_credit_impulse     | macro          |          -1 | P0         | D           | macro.tsf_increment                                             | 社融 3M/12M 流量比的三个月变化（信用脉冲）                           |
| macro_credit_state       | macro          |           1 | P0         | D           | macro.tsf_increment, macro.m1_yoy, macro.tsf_rmb_loan           | 信用扩张状态分（社融存量同比、M1、中长贷 z 值取负，越高越利多债券）  |
| macro_funding_state      | macro          |           1 | P0         | D           | funding_daily                                                   | 资金面状态分（7 天资金利率一年滚动 z 值取负，越高越宽松）            |
| macro_inflation_surprise | macro          |          -1 | P0         | D           | macro.cpi_yoy                                                   | CPI 同比相对自身三年均值的 z 值（通胀意外代理）                      |
| macro_pmi_level          | macro          |          -1 | P0         | D           | macro.pmi_mfg                                                   | 制造业 PMI 减去 50（景气水平）                                       |
| macro_pmi_momentum       | macro          |          -1 | P0         | D           | macro.pmi_mfg                                                   | 制造业 PMI 三个月变化                                                |
| macro_real_yield_10y     | macro          |           1 | P0         | D           | curves_daily, macro.cpi_yoy                                     | 10Y 国债收益率减 CPI 同比（实际利率估值锚）                          |
| macro_three_pillar       | macro          |           1 | P0         | D           | macro.tsf_increment, macro.m1_yoy, macro.cpi_yoy, funding_daily | 信用/通胀/资金三支柱合成（50/25/25），正值看多债券                   |
| yield_mom_20d            | momentum       |           1 | P0         | D           | cash_bond_daily, ytm                                            | 现券收益率 20 日动量（bp，取负号）                                   |
| fut_calendar_carry       | relative_value |           1 | P0         | D           | futures_daily, funding_daily                                    | 日历价差隐含融资利率减实际回购利率（正 = 做多近月/做空远月便宜）     |
| curve_curvature          | curve          |           1 | P1         | D           | curves_daily                                                    | 2×5Y−2Y−10Y 蝶式价差（曲线曲度）                                     |
| fut_low_vol_20           | futures_ts     |           1 | P1         | D           | futures_daily                                                   | 20 日已实现波动率取负（低波动偏好）                                  |
| fut_oi_momentum_20       | futures_ts     |           1 | P1         | D           | futures_daily                                                   | 主力合约持仓量 20 日变化率                                           |
| fut_reversal_5           | futures_ts     |           1 | P1         | D           | futures_daily                                                   | 5 日反转（取负的 5 日收益）                                          |
| fut_roll_mom_5           | futures_ts     |           1 | P1         | D           | futures_daily                                                   | 展期收益率 5 日变化                                                  |
| fut_trend_strength       | futures_ts     |           1 | P1         | D           | futures_daily                                                   | 60 日收益 / 20 日波动率（风险调整趋势）                              |
| macro_funding_stress     | macro          |          -1 | P1         | D           | funding_daily                                                   | Shibor 3M 减隔夜 Shibor（货币市场期限溢价，资金面压力代理）          |
| macro_growth_composite   | macro          |          -1 | P1         | D           | macro.pmi_mfg, macro.iva_yoy, macro.tsf_increment               | PMI、工业增加值、信用脉冲的三年滚动 z 值均值                         |
| macro_m1_m2_gap          | macro          |          -1 | P1         | D           | macro.m1_yoy, macro.m2_yoy                                      | M1 同比减 M2 同比（企业流动性偏好）                                  |
| macro_ppi_cpi_scissors   | macro          |          -1 | P1         | D           | macro.ppi_yoy, macro.cpi_yoy                                    | PPI 同比减 CPI 同比（工业再通胀压力）                                |
| macro_real_policy_rate   | macro          |          -1 | P1         | D           | funding_daily, macro.cpi_yoy                                    | 7 天资金利率（FR007，缺失时用 GC007）减 CPI 同比（事后实际政策利率） |
| price_mom_20d            | momentum       |           1 | P1         | D           | cash_bond_daily, dirty_price                                    | 现券全价 20 日动量                                                   |
| reversal_5d              | momentum       |          -1 | P1         | D           | cash_bond_daily, dirty_price                                    | 现券 5 日短期反转                                                    |
| fut_calendar_mr          | relative_value |           1 | P1         | D           | futures_daily                                                   | 日历价差 60 日 z 值取负（均值回归）                                  |
| fut_calendar_spread      | relative_value |           0 | P1         | D           | futures_daily                                                   | 近远月价差（(近−远)/远，%）                                          |
| rv_pair_mr               | relative_value |           1 | P1         | D           | futures_daily                                                   | T-TF、T-TL、2TF-T-TS 比价 60 日 z 值取负（均值回归）                 |
| fut_amihud_20            | futures_ts     |           1 | P2         | D           | futures_daily                                                   | Amihud 非流动性取负（越高越流动）                                    |
| fut_volume_ratio         | futures_ts     |           1 | P2         | D           | futures_daily                                                   | 5 日均量 / 60 日均量（成交活跃度）                                   |

## 说明

### 曲线（`curve`）

来自中债国债收益率曲线。`carry_roll_10y` 是 10Y 上的年化 carry + roll-down
（`y·h − D_mod·Δy`），`curve_slope` 是 10Y−2Y，`curve_curvature` 是 2×5Y−2Y−10Y。

### 宏观（`macro`）

数据来自 akshare 的月度/季度指标，按“参考期结束 + 保守发布滞后”对齐，
只在 `release_date` 之后可见。**限制**：akshare 只提供最新修订值，不是实时 vintage，
因此这些因子是修订后口径的点位正确版本，不能当作真实实时信号。

### 期货时间序列（`futures_ts`）

价格类因子用后复权连续合约（持仓量最大合约拼接），carry 类因子用近月/远月原始价格。
`fut_roll_yield = (近月 − 远月) / 远月 × 12 / 月数`，正值代表近月贵、远月便宜。
`fut_oi_momentum_20`、`fut_volume_ratio`、`fut_amihud_20` 使用主力合约的持仓/成交数据。

### 相对价值（`relative_value`）

单边只有四个高度相关的品种，相对价值层改为交易价差：

- `fut_calendar_carry`：日历价差隐含的融资利率减去实际回购利率（正 = 做多近月/做空远月便宜）；
- `fut_calendar_mr`：日历价差 60 日 z 值取负（均值回归）；
- `rv_pair_mr`：`T/TF`、`T/TL`、`2TF/(T·TS)` 比价 60 日 z 值取负；
- `fut_calendar_spread`：价差本身，仅作描述。

评估时用 **spread 收益**（价差比价的百分比变化），不是单边价格收益。
比价未做 DV01 中性化（缺现券 CTD 久期），是近似，不是严格的对冲价差。

### 状态分（三支柱）

`macro_credit_state`、`macro_cpi_state`、`macro_funding_state` 把宏观变量转成
“越高越利多债券”的状态分（滚动 z 值 + 方向），`macro_three_pillar` 按卖方常用的
信用 50% / 通胀 25% / 资金 25% 合成。与水平值因子相比，状态分对趋势的敏感度更低。

### 资金面

`macro_real_policy_rate` 默认用 GC007（交易所回购，全历史）减 CPI 同比；
可通过 `FactorContext.params["funding_rate"] = "fr007"` 切换到银行间定盘利率（2023-11 起）。
`macro_funding_stress` 用 Shibor 3M 减隔夜 Shibor，作为货币市场期限溢价与资金面压力的代理
（DR007/FDR007 在免费接口不可用）。

### 现券（`momentum` / `liquidity`）

需要用户提供的现券日度数据；数据到位前不出值。基差/IRR/CTD 因子在 `instruments/conversion.py`
与 `instruments/ctd.py` 中已有计算内核，待现券数据接入后注册为因子。

## 已知限制

1. **样本只有 4 个期货品种**：横截面检验的意义有限，因此宏观与期货因子以时间序列 IC / 择时 t 值为主。
2. **重叠收益**：多日 horizon 的 t 值用 Newey-West 修正（滞后 = horizon）。
3. **多重检验**：notebook 02 对 20 日 horizon 的 p 值做 Benjamini-Hochberg FDR 控制。
4. **无交易成本**：评估里的年化收益只是量级参考，不是可实现收益。
