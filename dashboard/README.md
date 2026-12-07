# dashboard —— 五模块可视化面板

一条命令打开：`dashboard\run_dashboard.bat bg`（或 `python -m dashboard --open`）→ http://127.0.0.1:8710

**零依赖**：Python 标准库 `http.server` + 原生 JS + 内联 SVG，没有 flask/streamlit/前端构建。

## 五个页签 = 五个模块

| 页签 | 对应模块 | 看什么 | 能做什么 |
|---|---|---|---|
| **数据** | 数据模块 | 今日 tick 逐合约、tick 速率（近 5 分钟均速）、最新 tick 滞后、采集进程、库表新鲜度（main_adj/opt_front/futures_daily/bars1m_all）、1 分钟线覆盖 | 启动/停止采集、跑 `collect+integrate` |
| **品种** | 品种模块 | 品种权重（1/σ×打分，条形图）、品种列表（权重/sleeve 数/信号数）、sleeve 权重前 20 | TimesFM 重算闸门、重新选品种 |
| **策略** | 策略模块 | 卖方信号明细（品种/sleeve/DTE/IV 分位/结构/腿）、报单逐腿（IV/Δ/保证金/最坏亏损/净Δ）、**到期盈亏曲线 + 盈亏平衡点**、被闸门拒掉的组及原因 | 重新出单、重算闸门 |
| **交易** | 交易模块 | 权益/当日%/持仓浮盈/手续费、持仓明细、成交流水（含 vs 开盘 mid 的滑点）、执行事件时间线、权益曲线 | 跑纸面会话、执行阶段、熔断体检 |
| **报告** | 报告模块 | 8 段链路状态（ok/耗时/摘要+耗时条）、报告文件（md/html/pdf 可点开） | 生成全链路报告（含 PDF）、跑完整链路 |

顶栏常驻：行情段（连续/午休/收盘/夜盘）、采集状态、行情新鲜度、TimesFM 闸门、策略可开仓/已停、告警数、权益/当日/持仓/成交。

## 操作怎么落地

所有按钮 → `POST /api/action` → 白名单动作（`dashboard/actions.py`）→ 后台子进程
→ 右侧抽屉实时看日志（1 秒轮询 `/api/jobs/<id>`）→ 结束后自动刷新面板。

| 动作 | 实际命令 |
|---|---|
| `collect.start` | `db\start_md.bat bg`（隐藏窗口） |
| `collect.stop` | 按命令行匹配 `db.ctp_md` 杀进程 |
| `gate.refresh` | `python -m execution.risk_guard --once --all-hours`（约 35s） |
| `pipeline.data` | `autoexec.pipeline --stages collect,integrate` |
| `pipeline.forecast/select/plan` | 对应段 |
| `pipeline.execute` | `--stages execute,record,report` |
| `pipeline.all` | `--stages all --plan-source regenerate` |
| `session.paper` | `autoexec run --broker paper` |
| `report.full` | `autoexec.report_full --pdf` |
| `guard.once` | `daily_guard --once --dry-run` |

前端**只能发动作名**，参数由服务端固定模板拼装（不给任意命令执行口子）。
`/files?path=` 只允许 `autoexec/out`、`execution/out`、`报告归档_*`、`dashboard/out` 四个根。


## 告警推送（离开电脑也能收到）

```bat
:: 1) 配通道（复制示例后填自己的机器人地址）
copy dashboard
otify.example.json dashboard
otify.json
:: 或者只设环境变量（通用 webhook）
set TF3_WEBHOOK=http://your.host/hook

.venv\Scripts\python.exe -m dashboard.notify --test        :: 发测试消息
.venv\Scripts\python.exe -m dashboard.notify --once        :: 体检一次
.venv\Scripts\python.exe -m dashboard.notify --loop        :: 常驻（30 秒）
.venv\Scripts\python.exe -m dashboard.notify --dry-run --once  :: 只打印不发
```

面板上也能点：报告页 →「发测试消息 / 体检一次 / 常驻告警（30s）」。
`notify.json` 里加 `"auto": true` 可让面板进程自己带告警循环（与 `--loop` 二选一，别同时开）。

| 规则 | 级别 | 触发条件 |
|---|---|---|
| `collect_down` | P1 | 交易时段没有 `db.ctp_md` 进程 |
| `tick_stale` | P1 | 最新 tick 超过 10 分钟 |
| `gate_block` | P2 | TimesFM 判定波动率激增（暂停开仓） |
| `halted` | P1 | 策略 halted（窗口外/熔断/闸门） |
| `daily_stop` / `daily_flatten` | P1 / P0 | 当日 −2% / −4% |
| `stop_file` | P0 | `live/STOP` 出现 |
| `heartbeat_stale` | P2 | 交易进程 15 分钟没写事件 |

* 支持：企业微信 / 钉钉 / 飞书 / Slack / 通用 webhook / SMTP 邮件
* 同一件事 **30 分钟内只发一次**（`dedup_min` 可调），状态恢复后再触发会重新发
* 发送记录：`dashboard/out/notify_log.jsonl`；冷静期状态：`dashboard/out/notify_state.json`

## 真钱动作二次确认（服务端强制）

`bridge / ctp` 通道、`collect.stop` 属于**危险动作**，`POST /api/action` 会返回
`428 Need Confirm` + 一次性 token（120 秒、绑定动作+参数、用完即废）：

```
1) POST /api/action {"name":"session.paper","broker":"ctp"}      -> 428 + summary + token
2) 前端弹窗：通道/交易日/组数腿数/最坏亏损/保证金/权益 + 红色风险提示
   勾选「我已核对最坏亏损与成交通道」后按钮才可点
3) 点确认 -> POST /api/action {...,"confirm":token} -> 真正执行
   点「先演练（paper）」-> 自动把 broker 换成 paper 再跑一遍
```

token 在服务端校验（改参数、复用、伪造、超时全部拒绝），前端只是展示层，绕不过去。
`/api/confirm` 只校验 token 不执行，方便自测/诊断。

## 接口

```
GET  /api/overview        五模块快照（3 秒缓存；SSE 每 3 秒推一份）
GET  /api/timeseries      权益/成交/闸门时间序列（10 秒记一条，画曲线用）
GET  /api/jobs  /api/jobs/<id>   任务列表 / 单个任务日志
POST /api/action          触发动作（白名单）
POST /api/cancel/<id>     终止任务
GET  /files?path=...      下载/预览报告
GET  /api/stream          SSE（断线前端自动退回 3 秒轮询；`?poll=1` 强制轮询）
```

## 性能与坑

* tick 统计按 `(mtime, size)` 缓存 + `pyarrow` 只读 metadata，3 秒轮询不会把盘读爆；
  `bars1m_all` 的“行数/最新日期”也各有缓存。
* 采集器默认 `--flush-sec 300`（5 分钟落一次盘），所以「最新 tick 滞后 144s」是正常的，
  面板会标出来；想接近实时就把 `db\start_md.bat` 的 `--flush-sec` 改成 60。
* 采集进程用 PowerShell `Get-CimInstance` 查（8 秒缓存），返回两个 PID 是
  `.venv` 启动器 + 真 python 子进程，属正常。
* 端口冲突换 `--port 8711`；后台日志在 `dashboard/out/server.log`。

## V3 看板（四策略透视，`/v3`）

第三套页面，和 V1/V2 不共享代码、只共享进程：**趋势跟踪 / 期权卖方 / 期权套利 / 估值对冲**
四条腿的资金、收益、风险、对冲关系、长期曲线一次看完。

| 入口 | 地址 |
|---|---|
| 本机 | `http://127.0.0.1:8710/v3` |
| 深链 | `/v3#legs`、`/v3#hedge`、`/v3#pnl`、`/v3#capital` |

- 数据：`GET /api/v3/overview`（`v3data.py`，读 `portfolio/out/legs4.parquet` + `combine4.json` + `plan_min4.json`，缓存 300s）
- 页面：`static/v3/index.html` + `v3.css` + `app.js`（复用 `static/v2/charts.js` 的 SVG 图元，不引入任何外链）
- 五个页签：总览 / 四策略明细 / 对冲关系 / 收益分解 / 资金与情景
- 只读：V3 没有任何写操作接口，不看也就不动任何数据

详细说明见 **`doc/V3看板说明.md`**。

## 目录

```
dashboard/
  api.py        五模块快照（只读产物 + 缓存）
  actions.py    白名单动作 + 后台任务 + 日志落盘（out/jobs/<id>.json）
  server.py     HTTP/SSE 路由
  notify.py     告警推送（7 条规则 + 5 类通道 + 冷静期去重）
  notify.example.json / notify.json
  v3data.py     V3 四策略只读接口（legs4.parquet → 资金/收益/风险/对冲/曲线）
  static/       index.html + app.js + style.css（V1，原生 SVG 图表）
  static/v2/    V2 图表版（charts.js 也被 V3 复用）
  static/v3/    V3 四策略透视（index/css/app）
  out/          server.log / jobs/ / timeseries.jsonl / 截图
  run_dashboard.bat
```
