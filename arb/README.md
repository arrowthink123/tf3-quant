# arb —— 严格套利腿（CFFEX 股指期权 / 期货）

目标：在现有“卖方波动”账本之外，加一条**低相关、低回撤**的真正套利腿，用组合优化把 Calmar 拉高。

## 1. 策略

对每个交易日、每个品种、每个到期月：

```
F_syn = median( K + (C(K) - P(K)) / DF ),   DF = exp(-rT)
edge  = F_fut - F_syn

edge > 0 → conversion：买 C、卖 P、卖期货，到期锁定 F_fut - F_syn
edge < 0 → reversal  ：卖 C、买 P、买期货，到期锁定 F_syn - F_fut
```

- 只做 **IO/HO/MO**（欧式、现金交割），对应 **IF/IH/IM** 同到期月期货。
- 到期时期权行权结算价与期货交割结算价同为标的指数最后 2 小时均价 → 到期损益锁定。
- 每个（品种, 到期月）只在第一次满足阈值时开 1 包，持有到期；无未来函数。
- 选 ATM 附近、成交量 ≥100、持仓量 ≥200 的行权价；成本含手续费、1 tick 滑点、行权费、100 元缓冲。
- 保证金按中金所单腿公式（权利金 + max(12%F-虚值, 7%F)）+ 期货 12%，**不含组合优惠**（保守）。

## 2. 文件

| 文件 | 作用 |
|---|---|
| `config.py` | 品种映射、乘数、费率、保证金、阈值 |
| `data.py` | 期权/期货缓存、逐日分组、F_syn/edge/ATM 腿 |
| `parity.py` | 每个到期月首次触发 → 一笔 conversion/reversal |
| `backtest.py` | 逐日盯市、保证金、到期内在价值、账本 |
| `combine.py` | 与 `execution/out/paper_c1` 卖方波动组合，网格 + walk-forward 优化 Calmar |
| `report.py` | 本报告（html/md/pdf） |
| `out/` | `daily_cr.parquet`、`trades_cr.csv`、`combine/`、`report/` |

## 3. 运行

```bat
cd /d <repo>
.venv\Scripts\python.exe -m arb.data          :: 构建 groups（首次约 3 分钟）
.venv\Scripts\python.exe -c "from arb import data,parity,backtest,config as C; g=data.build_groups(); cfg=C.ArbConfig(); tr=parity.select_trades(g,cfg); res=backtest.run(tr,cfg); print(backtest.perf(res.daily,cfg.capital)); res.daily.to_parquet('arb/out/daily_cr.parquet'); res.trades.to_csv('arb/out/trades_cr.csv',index=False)"
.venv\Scripts\python.exe -m arb.combine
.venv\Scripts\python.exe -m arb.report
```

## 4. 结果（2022-01 ~ 2026-10）

| 账本 | 年化 | 波动 | 夏普 | 最大回撤 | Calmar |
|---|---|---|---|---|---|
| 严格套利 | 0.87% | 2.69% | 0.34 | -1.21% | 0.72 |
| 卖方波动（execution 回放） | 1.88% | 1.82% | 1.03 | -4.47% | 0.42 |
| **85% 套利 + 15% 卖波动** | **1.03%** | 2.30% | 0.46 | **-1.07%** | **0.96** |
| 固定 85/15 ×1.15 | 1.18% | 2.64% | 0.46 | -1.22% | 0.96 |
| Walk-forward 样本外 2023-2026 | 1.77% | 1.68% | 1.05 | -0.84% | **2.10** |
| WF ×1.5（OOS） | 2.63% | 2.50% | 1.05 | -1.25% | 2.09 |

- 165 笔套利交易，胜率 **98.8%**，平均 +2,490 元/笔；只有 2 笔 HO conversion 小亏。
- 与卖方波动日频相关 **0.032**、月频 0.165；这是压回撤的关键。
- 成本 ×2 后年化仍有 0.78%、Calmar 0.63；r=1%~3% 结果基本不变。
- 保证金峰值：套利单腿 59.5%，85/15×1.15 约 60%，WF×1.5 约 62%。

## 4.1 相对价值试点（不纳入）

`arb/relative.py` 另做了日历（近远月 ATM call 期限结构）与偏斜（25Δ RR）两条非严格套利腿，单独风险预算：
日历 −62.2 万、偏斜 +24.9 万，合计 −37.3 万，年化 −0.84%、回撤 −6.10%。固定 10 天持有 + 只做入场 delta 对冲，
vega/theta 暴露过大，暂不纳入组合；保留代码供后续改进（每日 delta 重平衡、z 回归退出、straddle 结构）。

## 5. 为什么不做更多“套利”

- **Box / 垂直价差 / 蝶式静态边界**：用日频结算价能扫出大量“违反边界”，但绝大多数是深度虚值档位的陈旧报价/不可同时成交；严格过滤后边际很小（中位数 100~200 元/包），扣掉 4 条腿成本后不稳定，故不作为主策略。
- **商品期权**：美式，存在提前行权/被行权；不是严格套利。
- **日历/偏斜相对价值**：有 vega/gamma 暴露，不是无风险套利；已在原卖方波动库中覆盖。
- 因此严格套利腿就聚焦 **CFFEX 期权 vs 同到期月期货的转换/反转**，这是当前数据条件下最干净的一条。

## 6. 风险

1. 基差浮亏/追保：逐日 MTM 会出现 -1% 级别回撤，若保证金不足被迫平仓，锁定收益会变实亏。
2. 交割价口径：假设期权行权结算价 = 期货交割结算价。
3. 同日成交：用收盘/结算价估 edge，实盘需期权+期货同时成交，腿间不同步会吃掉边际。
4. 数据质量：ATM 过滤不能完全排除陈旧报价。
5. 容量：每个到期月 1 包，ATM 深度有限；放大到几十包冲击成本显著。
6. 收益低：严格套利年化不到 1%，定位是“低回撤压舱石”，不是收益引擎。

> 免责声明：历史回测不代表未来表现，不构成投资建议。
