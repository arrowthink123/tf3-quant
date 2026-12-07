# autoexec —— 自建报单交易系统

不依赖无限易/PythonGO 的完整链路：**行情 → TimesFM 风控 → 策略票据 → OMS → 通道 → 账本/熔断 → 报告**。

```
                    ┌────────────── execution/*（已有研究产物）──────────────┐
                    │ daily_signals → 票据 → live_bridge → orders_<date>.json │
                    └───────────────────────┬───────────────────────────────┘
                                            │  orders json（已过最坏损失预算/保证金闸门）
        content-type: autoexec/          ┌──▼──────────────────────────────────────────┐
   feed:  CtpFeed (实时)                 │ engine.Session                              │
          ParquetFeed (回放)   ────────► │  ① 开仓前 risk_policy.check_group             │
          FakeFeed (自测)                │  ② TimesFM 闸门 (risk_state.json / 现场重算)  │
                                         │  ③ 账户熔断 −2% 停开 / −4% 全平               │
   broker: PaperBroker (tick 撮合) ◄────► │  ④ OMS：追单 / all-or-none 回滚 / 续跑       │
           BridgeBroker (pythonGO)        │  ⑤ 到期平仓 / 收盘强平 / 心跳落盘            │
           CtpTraderBroker (CTP 直连)     └──┬──────────────────────────────────────────┘
                                            │ out/state|fills|status|session_<date>_<broker>
```

## 快速开始

```bat
cd /d <repo>
set PYTHONIOENCODING=utf-8

:: 0) 离线自测（不需要行情/客户端/权限）
.venv\Scripts\python.exe -m autoexec selftest

:: 1) 出单：信号日 → 票据 → 报单（复用 execution.run_all_daily）
.venv\Scripts\python.exe -m autoexec plan --date 2026-11-17

:: 2) 纸面实盘：真实行情 + 纸面撮合（推荐先跑这个）
.venv\Scripts\python.exe -m autoexec run ^
    --orders execution\out\live\orders_2026-11-18.json ^
    --broker paper --feed ctp --duration 300

:: 3) 历史回放（用 db\raw\tick\<日期> 的 tick，200 倍速）
.venv\Scripts\python.exe -m autoexec run --broker paper --feed parquet ^
    --parquet-dir db\raw\tick\20261118 --speed 200 --no-preflight --duration 60

:: 4) 交给无限易执行（本系统只当大脑，pythonGO 当腿）
.venv\Scripts\python.exe -m autoexec run --broker bridge --feed ctp

:: 5) 看状态
.venv\Scripts\python.exe -m autoexec status
```


## 接仿真账户（CTP 直连）

```bat
:: 1) 复制模板，填自己的仿真账号（不要提交到 git / 打包快照）
copy execution\out\live\ctp.json.template execution\out\live\ctp.json

:: 2) 体检（只读：登录交易前置 + 查资金/持仓 + 登录行情并订阅试单合约）
.venv\Scripts\python.exe -m autoexec ctp-check --instruments im2612,IO2612-C-4000

:: 3) 纸面演练（真实行情 + 纸面撮合，不碰钱）
.venv\Scripts\python.exe -m autoexec run --orders execution\out\live\orders_<date>.json ^
    --broker paper --feed ctp --duration 300

:: 4) 实弹最小手（只下 1 手远月虚值限价单，验 报单→回报→撤单）
.venv\Scripts\python.exe -m autoexec run --orders execution\out\live\orders_demo_MO_202612_1.json ^
    --broker ctp --feed ctp --duration 600

:: 5) 离线演练（不需要行情/账号，假行情 + 纸面撮合）
.venv\Scripts\python.exe -m autoexec run --orders execution\out\live\orders_demo_MO_202612_1.json ^
    --date 2099-01-01 --broker paper --feed fake --open-window 00:00,23:59 --no-gate --no-preflight ^
    --fake-quote MO2612-C-6300=217.4/217.6 --fake-quote MO2612-P-6300=233.2/233.6
```

`ctp.json` 字段：

```json
{"broker_id":"9999","investor":"资金账号","password":"密码",
 "trade_front":"tcp://180.168.146.187:10130","md_front":"tcp://180.168.146.187:10131",
 "appid":"simnow_client_test","authcode":"0000000000000000"}
```

- SimNow：`broker_id=9999`，AppID/AuthCode 用官方测试值（`simnow_client_test` / 16 个 0），前置 IP 按 7×24 或交易时段两套地址选。
- 券商仿真/实盘：AppID+AuthCode 由券商下发，且**授权 IP 必须报备**，否则报 `认证失败 63`。
- 命令行也支持逐个覆盖：`--trade-front/--md-front/--broker-id/--investor/--password/--appid/--authcode`（密码会进 shell 历史，优先用 json）。

## 全链路（一条命令跑完 8 段）

```bat
:: 默认：采集 → 整合 → TimesFM → 选品种/策略 → 出单 → 报单 → 成交记录 → 报告
.venv\Scripts\python.exe -m autoexec pipeline --date 2026-11-18 ^
    --signal-date 2026-11-16 --stages all --plan-source regenerate ^
    --integrate merge --broker paper --feed ctp --duration 30

:: 只跑某几段 / 从某段开始
.venv\Scripts\python.exe -m autoexec pipeline --stages collect,forecast
.venv\Scripts\python.exe -m autoexec pipeline --start-at plan --broker bridge
```

2026-11-18 10:17 实测（真实行情、纸面成交）：

| 段 | 耗时 | 实测结果 |
|---|---|---|
| collect | 1.7s | 32,212 tick / 504 根 1m / 9 合约 / 最新 10:17:24（新鲜） |
| integrate | 2.1s | `bars1m_all` 合并 572 根（含当天 324 根） |
| forecast | 35.8s | TimesFM：block=False scale=1.0 driver=IH |
| select | 8.3s | 卖方信号 11 组 / 5 品种；配权 28 个 sleeve / 7 品种 |
| plan | 12.4s | 1 组 / 4 腿 / 保证金 74.3 万 / 最坏亏损 1.38 万 / 拒单 3 |
| execute | 30.9s | 4 腿全成交（真实盘口，纸面撮合） |
| record | 0.1s | 4 笔 / 4 手 / 平均滑点 0.3 元（1.5 跳，基准=开盘时 mid） |
| report | — | `out/pipeline/report_20261118.md` |

一键脚本：

```bat
autoexec
un_daily.bat check       :: 盘前：采集在跑/报价新鲜
autoexec
un_daily.bat preopen     :: 09:05 采集自检 + TimesFM 闸门
autoexec
un_daily.bat intraday    :: 盘中：复用今天报单自动报单（paper；改 BROKER=bridge 交给无限易）
autoexec
un_daily.bat close       :: 15:10 补日频库 + 全链路出明天单
autoexec
un_daily.bat report      :: 出当天成交/滑点报告
```

### 两条必须知道的规矩

1. **出单是“收盘后算次日”**：`close`（15:10）跑 `--integrate full --plan-source regenerate`，
   信号日=today、成交日=next trade day。盘中跑 `regenerate` 会 0 组（当天的期权/IV 数据还没入库），
   这是数据管道的天然滞后，不是 bug。
2. **盘中只做执行**：`intraday` 用 `--plan-source auto` 复用 `orders_<today>.json`；
   现算 0 组时 pipeline 会**回退到最近一份非空报单并显式告警**（`--strict-plan` 可关掉回退）。

### 全链路里哪一段还不是“真钱”

| 段 | 现状 | 上真钱还差什么 |
|---|---|---|
| 采集 | ✅ 真（SimNow 行情，2 条/秒） | 无 |
| 整合（1m） | ✅ 真（tick→bars1m→`bars1m_all`） | 日频库仍靠 `db/daily_update.bat`（akshare） |
| TimesFM | ✅ 真（闸门 + 配权里的 20 日 RV） | 无（CPU 30s/次） |
| 选品种/选策略 | ✅ 真（`daily_weights` + `daily_signals`） | 无 |
| 出单 | ✅ 真（`live_bridge` 三道闸门） | 无 |
| 报单 | ⚠️ 纸面（paper）真成交价、真手续费 | CTP 交易前置需券商 AppID/AuthCode；或 `--broker bridge` 交给无限易 |
| 成交记录 | ✅ 真（自建流水 + 对账） | 实盘要加柜台成交回报对账 |
| 报告 | ✅ 真（滑点/成交率/权益/闸门） | 想给非技术看可再过 `final_report/make_daily_report.py` 出 PDF |

## 全链路报告（给非技术看的那种）

```bat
.venv\Scripts\python.exe -m autoexec.report_full --date 2026-11-18 --pdf
.venv\Scripts\python.exe -m autoexec.report_full --date 2026-11-18 --run --pdf   :: 先跑再出
```

报告内容（全部取自真实产物，不手工填数）：8 段耗时与摘要、当日 tick 覆盖、
TimesFM 各品种 RV/预测/分位、卖方信号明细、配权前 10、报单逐腿（IV/Δ/参考价）、
被闸门拒掉的组及原因、开盘盘口、成交流水（滑点 vs 开盘 mid）、执行时间线、
闸门逐个对账、权益/手续费/持仓、复现命令、产物清单。

样例：`autoexec/out/pipeline/全链路运行报告_20261118.{md,html,pdf}`
（归档在 `报告归档_20261118/01_…`）。

## 三种通道

| 通道 | 用途 | 现状 |
|---|---|---|
| `paper` | 真实盘口 + 纸面撮合（吃对手价、受挂单量限制、按 REG 收手续费） | ✅ 已用今日行情跑通（4 腿全成交） |
| `bridge` | 写 `orders_<date>.json`，回收 `exec_state.json` / `fills_*.jsonl` | ✅ 与 pythonGO 桥同目录，可直接切 |
| `ctp` | openctp_ctp `tdapi` 直连交易前置 | ⚠️ 代码完整，但**没有可用交易前置**：30011 报 `77 无此功能`（纯行情网关）、30001/30002 报 `4 用户不活跃`、10130 连不上 → 仍需券商 AppID/AuthCode/授权 IP |

> `--feed ctp` 与交易通道独立：行情用 SimNow 行情前置（不校验密码），已验证能收到 IO/MO/IF 实时盘口。

## 关键设计

1. **状态机在本机**：`out/state_<date>_<broker>.json` 每次变更即落盘；`--no-resume` 可关闭续跑。
2. **追单口径与 pythonGO 一致**：买 = 卖一 + chase_ticks×第几次×tick，卖 = 买一 − 同理；超时→撤单→加价重报（`max_chase` 次）。
3. **all-or-none**：任一腿失败 → 撤在途 → 已成交腿反向平掉，回滚单落 `rollback[]` 与 `fills.jsonl`（`note=rollback`）。
4. **TimesFM 只有一票否决权**：`risk_state.json` 的 `decision.block_open` = true 时 `oms.halt()`（停开新仓、撤在途），
   不清仓；`--gate-refresh-sec 600` 会现场调 `execution.risk_guard.build_state`（模型加载 ~30s）。
5. **两套熔断**：进程内（本引擎 −2%/−4%）+ 进程外（`execution/daily_guard.py` 读 `status/exec_state`）。
6. **不改研究口径**：票据、配权、最坏损失预算全走 `execution/*`，本包只负责「把票变成成交」。

## 产物

```
autoexec/out/
  state_20261118_paper.json     组/腿状态（续跑用）
  fills_20261118_paper.jsonl    成交流水（含 rollback 标记）
  status_20261118_paper.json    心跳+账户+持仓+闸门快照（外部守护可读）
  log_20261118_paper.jsonl      事件流（orders/risk_ok/gate/fill/chase/rollback/halt…）
  session_20261118_paper.md     人看的会话小结
```

## 已知问题 / 下一步

- `PaperBroker` 只对「对手价 + 挂单量」建模，没有排队位置和撤单延迟 → 实盘前用 `bridge` 对比点差成本。
- `CtpTraderBroker` 的报单/撤单/成交回报回调已实现，但**没有真前置验证过**；拿到 AppID 后先跑
  `--broker ctp --duration 30` 只下 1 手远月虚值限价单验证「报单-回报-撤单」闭环。
- 保证金用票据的 `est_margin` 估算，未接柜台 `Available`。
- TimesFM 现场重算会**阻塞主循环 ~30s**（成交仍会在下一次 step 处理）；要极致可挪到后台线程。
