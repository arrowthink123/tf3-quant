# execution —— 模拟交易 / 纸面撮合层

把 `D:\qiquan` 研究回测的逐笔信号，变成「订单 → 成交 → 逐日盯市 → 对账」的可执行链路。
只读研究数据，不改 `db/` 与 `integrated/`；所有输出写到 `execution/out/`。

## 1. 目录

| 文件 | 作用 |
|---|---|
| `config.py` | 18 品种乘数/最小变动/手续费/保证金率、账户与风控、成交模型 |
| `data.py` | 研究逐笔信号、腿代码 → 数据库合约映射、逐腿行情缓存、W 权重 |
| `targets.py` | 按 W × 6M 保证金预算定手数、单仓上限、生成组合订单 |
| `paper.py` | t+delay 成交、失败重试、保证金/成本、逐日 MTM、到期了结 |
| `risk.py` | 成交前单仓/组合保证金检查 |
| `ledger.py` | `orders / fills / positions_daily / equity_daily` 落 SQLite + CSV |
| `replay.py` | 历史回放 CLI（区间/延迟/滑点/规模） |
| `run_daily.py` | 每日信号 → 订单票据 + 成交可行性检查 |
| `report.py` | 生成 md/html/PDF 验证报告 |
| `arb_book.py` | 严格套利包 → 每日订单票据 / 目标持仓 |
| `run_all_daily.py` | 卖方波动 + 套利合并票据 |
| `arb_recon.py` | 套利票据覆盖对账 |
| `combine_book.py` | 85% 套利 + 15% 卖波动 ×1.15 组合账本 |
| `legsim.py` | CTP 逐腿成交 / 腿间不同步压力（蒙特卡洛） |
| `report_landing.py` | 落地报告 |
| `out/` | 每次回放的账本；`out/report/` 是报告与图 |
| **`risk_policy.py`** | **开仓前三道闸门**：最坏损失预算（±25% 到期 payoff + IV 平移）、净 Δ 对冲、单日亏损熔断判定 |
| **`sleeves.py`** | 28 个期权 sleeve 的 tf3 版定义（含 `apply_structure(...,"narrow")` 窄铁鹰） |
| **`sleeve_engine.py`** | 用 `db/tables` 重算 sleeve，**研究口径 / 可执行口径**双输出；`--validate` 与研究结果对账 |
| **`p1_condor.py`** | 卖方结构对照（base vs 窄铁鹰 25Δ/10-20Δ）× 双口径 × 组合，出 Calmar 表 |
| **`daily_signals.py`** | 每日卖方信号从 db 现算（替代截止 2026-10-30 的研究 pkl） |
| **`stress_test.py`** | 单个结构的 Black-76 情景压力测试（人工排障用） |

## 2. 每日实盘流程（2026-11-17 起）

```bat
cd /d D:	f3

:: 09:00 前：起行情采集（断线自动重连，日志在 db
aw	ick\）
db\start_md.bat bg

:: 15:10（或收盘后）：数据日更（含 bars1m 合并）
db\daily_update.bat 3

:: 出当日信号（db 现算，不再依赖研究 pkl）
.venv\Scripts\python.exe -m execution.daily_signals --date 2026-11-17

:: 信号 -> 票据 -> 报单（中间会过：保证金上限 65% / 最坏损失预算 / 可选 Δ 对冲）
.venv\Scripts\python.exe -m execution.run_all_daily 2026-11-16
.venv\Scripts\python.exe -m execution.live_bridge --targets execution/out/live/all_targets_20261116.json --trade-date 2026-11-18

:: 盘前自检
.venv\Scripts\python.exe -m execution.auto_daily --task preflight
```

关键约定（P0，2026-11-17 定）：

| 规则 | 值 | 依据 |
|---|---|---|
| 开仓窗口 | 09:35–14:45 | 尾盘 45 条样本模型 MAE +28.4% |
| 禁止开新仓 | 剩余 DTE ≤ 7 | DTE1 的 gamma 是 DTE32 的 5.7 倍 |
| 自动平仓 | 剩余 DTE ≤ 7 | 同上 |
| 单组最坏亏损预算 | 权益 × 0.5% | 裸卖跨式保证金小、尾部大 |
| 单日熔断 | −2% 停开 / −4% 全平+STOP | 全自动最后一道人工替身 |
| 结构 | `base`（narrow 可选） | 窄铁鹰实测把组合 Calmar 从 1.72 打到 1.01 |

## 3. 快速开始（历史回放）

```bat
cd /d <repo>

:: 研究口径（信号日结算价，作为上界）
.venv\Scripts\python.exe -m execution.replay --benchmark --tag benchmark

:: 主结果：t+1 纸面（收盘/结算价成交，1× 规模）
.venv\Scripts\python.exe -m execution.replay --delay 1 --fill-order close,settle --tag paper_c1

:: 压力：滑点 ×2
.venv\Scripts\python.exe -m execution.replay --delay 1 --fill-order close,settle --slip-mult 2 --tag stress_c1

:: 放大规模
.venv\Scripts\python.exe -m execution.replay --delay 1 --fill-order close,settle --scale 5 --tag paper_c5

:: 全历史、每信号 1 手（2021-01 ~ 2026-10）
.venv\Scripts\python.exe -m execution.replay --no-weights --start 2021-01-20 --end 2026-10-30 --tag all_c1

:: 报告（md/html/PDF）
.venv\Scripts\python.exe -m execution.report
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--delay 0/1` | 决策后第几个交易日成交 |
| `--fill-order close,settle` | 成交价优先级；CFFEX 有 open，商品多数只有 close/settle |
| `--slip-mult 2` | 滑点倍数（压力测试） |
| `--scale 3` | 手数整体放大（资金/容量压力测试） |
| `--no-weights` | 不按 W 配权，每信号固定 1 手 |
| `--benchmark` | 强制 delay=0 + 结算价，复现研究口径 |

## 4. 口径（与 qiquan 回测一致的部分）

- 乘数/最小变动/手续费/保证金率：`config.REG`
- 滑点：1/2/4 tick（按 `|log(K/F)|`），到期行权费 2 元/手
- 卖方保证金 = 权利金 + 保证金率 × 标的价；买方 = 权利金；**单腿相加、无组合优惠**
- 研究口径：信号日结算价成交；纸面口径：t+1 的 close → settle，成交日成交量必须 > 0
- 组合多腿 all-or-none；失败顺延最多 2 个交易日，否则拒单
- 账本 pnl 与「fills 成交价 + 到期结算价」逐笔可复算（99.8% 精确到 0.01 元）

## 5. 当前结果（2026-11-16）

W 配权 2022-01 ~ 2026-10（1,167 个交易日）：

| 口径 | 累计 | 年化 | 夏普 | 最大回撤 | 平均占用 | 峰值占用 |
|---|---|---|---|---|---|---|
| 研究（结算价） | 12.80% | 2.64% | 1.44 | -4.35% | 8.6% | 29.2% |
| 纸面 t+1 | 8.99% | 1.88% | 1.03 | -4.47% | 8.3% | 28.8% |
| 纸面 + 滑点×2 | 6.48% | 1.37% | 0.75 | -4.50% | 8.4% | 28.8% |

- 延迟成本 38.1 万（占研究 P&L 29.8%）；滑点×2 再 25.1 万（占纸面 27.9%）
- 全历史 1 手：5.8 年、15,333 信号，成交率 84.4%；延迟成本 131.2 万（25.3%）
- 5× 规模：累计 51.7% → 32.8%，峰值保证金 94.9%，26 天超 65% 上限
- 内部对账 1061/1063（99.81%）；与研究底稿 96.6% 单笔差 <1%（差异主要是研究链到期了结价口径）

## 6. 每日纸面交易

```bat
:: 1) 研究侧每天收盘后导出当日信号（production 由研究管线写 CSV）
:: 2) 生成订单票据 + 成交可行性
.venv\Scripts\python.exe -m execution.run_daily --date 2026-10-30 ^
    --signals execution/out/live/signals.csv --fill-check
```

`signals.csv` 列：

```
product,sleeve,entry,exit,legs[,weight]
MO,I4 日内卖25Δ宽跨,2026-10-30,2026-10-30,MO202611C6600:-1|MO202611P5800:-1
```

不传 `--signals` 时，会从研究回测里取 `entry == --date` 的当日信号做演练。

输出：
- `execution/out/live/targets_YYYYMMDD.json`（订单票据）
- `execution/out/live/tickets_YYYYMMDD.csv`（人工/OMS 可读）

## 7. 已知限制 / 下一步

1. **信号不重算**：本层只验证执行，不重新验证 alpha。生产需由研究管线每日写 `signals.csv`。
2. **商品期权无开盘价**：t+1 只能用 close/settle 代理；真实滑点需 tick/盘口校准。
3. **到期结算价口径**：研究链在部分合约上提前 1~3 个交易日了结，需统一到交易所结算价后重跑研究回测。
4. **保证金无组合优惠**：数值偏保守；压力日尖峰方向真实。
5. **未模拟**：部分成交、排队、追单、行权/被行权细节、盘中强平。
6. **规模**：5× 会击穿保证金上限；上线先 2×~3× + derisk，或降低单仓目标。

## 7.1 套利接入（2026-11-16 新增）

```bat
.venv\Scripts\python.exe -m execution.arb_book 2026-10-30
.venv\Scripts\python.exe -m execution.run_all_daily 2026-10-30
.venv\Scripts\python.exe -m execution.arb_recon
.venv\Scripts\python.exe -m execution.combine_book
.venv\Scripts\python.exe -m execution.legsim
```

- 165 笔套利包全部转票据：开/平仓各 165 次，缺腿 0；`all_or_none=True`，CTP 逐腿报、失败回滚。
- 组合 85/15×1.15：年化 1.18%、回撤 -1.22%、Calmar 0.96、保证金峰值 60.3%。
- CTP 逐腿压力：基准 39.4 万 → 压力 38.4 万；单笔亏损概率 0.66%；极端情景 14.1%。
- 报告：`execution/out/report_landing/套利落地_执行接入与CTP压力.pdf`。

## 8. 复现环境

- Python 3.12 + `<repo>\.venv`（pandas 3.1 / numpy 2.5 / pyarrow / matplotlib / pymupdf）
- 数据截止：`db/tables` 2026-11-13；报告生成 2026-11-16
- 研究底稿：`D:\qiquan\全部进度_20261031\04_数据\data\multi18_results.pkl`
- 权重：`<repo>\integrated\out\final_system.pkl`

> 免责声明：以上为回测/仿真验证，不构成投资建议。历史回放不代表未来表现。
