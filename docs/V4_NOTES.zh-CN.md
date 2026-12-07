# tf3 v4 版本说明

> 版本：**v4.0.0** ｜ 发布：2026-11-21 ｜ 上一版：v3（四策略透视看板）
> 一句话：把 Vibe 的 **478 个 Alpha 因子库 + 回测/因子检验能力**移植进 tf3，
> 接入 **TimesFM 3.0** 与 **清华 Kronos** 两个时序基础模型，做出**组合搜索 + 审计**闭环，
> 并把 **pi-agent** 和**术语小窗**嵌进交易终端界面（`/v4`）。

---

## 1. 这一版解决了什么问题

| 之前（v3 及以前） | 现在（v4） |
|---|---|
| 因子是散落在 `vibe_lab/` 的 399 个 CSV，没有目录、没有说明、没有体检 | 统一 **因子库**：478 个因子带昵称/主题/公式/说明，399 个可算，全部有 IC/t/稳定性/换手/相关性聚类 |
| 因子怎么变成腿全靠一次性脚本，含前视（全样本挑因子） | **walk-forward 选因子**（每期只用过去 IC），因子腿全部样本外 |
| 只有 TimesFM 用于中证1000 选股 | **TimesFM 3.0 + Kronos** 双模型，可单独/集成，界面可选品种出预测 |
| 组合靠人工试权重 | **组合搜索引擎**：2~6 腿穷举 × 4 种配权 × walk-forward，DSR/PBO/bootstrap 审计 |
| 看板只能看，不能算 | v4 界面**能选腿、跑回测、跑模型、派任务给 pi、查术语** |
| 术语要另开小窗 | 术语库内置到 `/v4`，一键让 pi 结合本系统数字解释 |

---

## 2. 新增模块

```
v4/
├── paths.py                 路径/板块/窗口常量（唯一口径来源）
├── data.py                  期货面板（收盘价口径）、策略腿、对齐工具
├── legs.py                  分数→多空持仓→净收益（成本/波动目标/板块中性）
├── metrics.py               Calmar/MDD/溃疡/DSR/PBO/bootstrap/回撤明细
├── factors/
│   ├── catalog.py           478 个因子目录（导出/读取/describe）
│   ├── quality.py           IC/IR/分年稳定性/衰减/换手/相关性聚类
│   ├── composite.py         **walk-forward 多因子合成**（核心）
│   └── ../third_party/factors/catalog.json
├── models/
│   ├── timesfm.py           TimesFM 3.0 适配（价格 / RV 两种目标，多进程）
│   ├── kronos.py            清华 Kronos 适配（OHLCV K 线，批量预测）
│   └── base.py              调仓日/上下文/并行分片/结果合并
├── backtest/search.py       DC 配权（EW/逆波动/ERC/上限/最大 Calmar）+ 子集搜索 + 归因
├── app/
│   ├── api.py               /api/v4/* 的实现（总览/因子/腿/组合/回测/预测/术语）
│   ├── agent.py             **pi-agent 桥**（JSON 事件流 → 界面实时输出）
│   └── jobs.py              线程任务管理（回测/预测/pi 都在后台跑）
├── lab/                     研究流水线（10~16，可重跑）
└── third_party/
    ├── src/factors/         Vibe Alpha Zoo 原始因子代码（478 个，供追溯公式）
    ├── kronos_model/        Kronos 模型代码（已修 import）
    └── weights/             Kronos-small + Tokenizer-base（110 MB，hf-mirror 下载）
```

界面：`dashboard/static/v4/{index.html,app.js,v4.css}`，路由 `/v4`（dashboard/server.py 已加）。

### 2.1 Vibe 功能映射（哪些能力被移植了、落在哪）

| Vibe-Trading 能力 | v4 里的落地 | 说明 |
|---|---|---|
| `alpha_zoo` / 478 因子库 | `v4/factors/catalog.py` + 界面「因子库」 | 目录、公式、说明、主题、依赖列全部保留 |
| `factor_analysis`（IC/IR） | `v4/factors/quality.py` + 体检表 | 加了分年稳定性、换手、相关性聚类 |
| `alpha_bench`（因子打榜） | 界面「因子库」按 \|t\|/IC 排序 + 体检摘要 | 结果落 `v4/out/factor_quality.csv` |
| `backtest`（回测） | `v4/backtest/search.py` + 界面「回测」 | walk-forward 配权、ERC、成本、归因 |
| 策略库 / `list_strategies` | 策略腿 `sv/fut/arb/cs/bond` 进腿池 | 用 tf3 自己的腿，不重复造 |
| `list_backtest_runs` / 任务 | `v4/app/jobs.py` + 界面「最近任务」 | 回测/预测/pi 都是后台任务 |
| `analyze_options`（期权定价） | 暂未搬（tf3 已有 `db/pricer.py`、`db/vrp`） | v4.1 再接 |
| `paper_trade_step`（纸面交易） | 已有 `portfolio/shadow.py`（影子账本） | v4 界面先给入口，未做买卖按钮 |
| `run_swarm`（多智能体） | 用 pi 助手替代（更轻、可读文件） | 见 §3.6 |

---

## 3. 界面怎么用（`/v4`）

终端里双击 `cs\启动TF3终端.vbs` 或浏览器打开 `http://127.0.0.1:8710/v4`。
`cs/config.json` 的 `start_path` 已改为 `/v4`，启动即进新界面；顶部还有 V1/V2/V3 链接。

### 3.1 总览
- 5 张卡：因子库规模、组合搜索规模、样本外最优 Calmar、官方四腿基准、模型状态；
- 组合净值曲线（最优 vs 官方）+ 最近任务 + 报告链接 + 版本要点。

### 3.2 因子库
- 搜索/按 zoo/按主题筛选/按 |t|·IC·覆盖率排序；
- 列表字段：IC1、t、IC5、覆盖率、换手；
- 点一行看详情：公式（LaTeX 原文）、说明、依赖列、衰减期、**分年 IC 柱状图**；
- 「让 pi 解释这个因子」→ 自动带着该因子的 t 值/IC 去问 pi。

### 3.3 模型
- 选模型：TimesFM 3.0 / Kronos（清华）/ 双模型集成；
- 选信号日（空=最新）、预测步长 h、品种列表（逗号分隔）；
- 跑完给「看多/看空/最强/最弱」四张卡 + 预期收益条形图 + 明细表；
- 底部有模型说明与**样本外 IC 校验**（防止把过拟合当能力）。

### 3.4 回测
- 选腿（策略腿/因子腿/模型腿，默认勾选五条策略腿）；
- 选配权：ERC（推荐）/逆波动/逆波动+上限/最大 Calmar/等权；
- 参数：开始、结束、训练窗（默认 252）、波动目标（可选）；
- 结果：年化/回撤/Calmar/波动/DSR/胜率 + 净值与回撤曲线 + **归因表（权重 vs Euler 风险贡献）**
  + 分年 + 最大回撤段 + 运行日志。
- 全部 walk-forward，扣 2bp 成本，缺数据严格对齐（不 fillna 0）。

### 3.5 组合研究
- 研究结论 Top20 表（组合、配权、年化、回撤、Calmar、Sharpe）；
- 点表行切换净值曲线（含官方基准）；
- 因子优势摘要（多少因子/多少家族/为什么单独不赚钱）+ 稳健性（DSR/PBO/bootstrap）。

### 3.6 pi 助手
- 输入任务 → 派给本机 `pi`（工作目录 `<repo>`）；
- **默认只对话**（关闭文件/命令工具）；勾选「允许 pi 执行任务」后可读写文件、跑脚本；
- 快捷指令：影子账本体检、解释最优组合、自查 bug、给配仓建议；
- 输出是流式的（pi 的 JSON 事件流逐段显示在界面里），会话持久（同一次会话可连续追问）。

### 3.7 术语
- 内置 `术语小窗/glossary.json` 的 70 条词条（一句话/大白话/本次数字/出处/相关词）；
- 搜索或点标签；每张卡「问 pi 深入解释」→ 带着词条上下文问 pi，回答直接显示在 pi 助手页。

---

## 4. 数据与口径（必须知道）

| 项 | v4 口径 |
|---|---|
| 期货价格 | **收盘价**（`db/tables/main_close.parquet`），主力连续、后复权 |
| 结算价 | 只作为对照（会高估趋势 3.4pp/年、把因子 IC 放大约 8 倍） |
| 收益 | `close.pct_change()`，信号 t 日收盘可得，收益用 t+1（`shift(-1)`） |
| 成本 | 单边 2bp × 换手（回测页可改） |
| 对齐 | 多腿取**交集**，禁止 `fillna(0)`（上一版对齐 bug 多出 22 个假交易日） |
| 因子 | Vibe Alpha Zoo 原始公式，399 个在 6 列价量面板上可算 |
| 模型 | TimesFM 3.0（本地 `hf_cache`）、Kronos-small（`v4/third_party/weights`） |
| 组合窗口 | 联合 2022-08-31~2026-10-30（985 天）；长窗口 2017~2026（因子/模型） |

---

## 5. 研究结论摘要（详见 `报告归档_20261121_V4组合优势/`）

1. 因子库**单独做日频多空不赚钱**（成本吃光），价值在**截面分散**与**低频化**；
2. 去重后只剩 ~55 个独立因子家族，"478 个因子"里大部分是线性变换；
3. TimesFM / Kronos 的截面 IC 在 0.01~0.03 量级，t 值 1~3，**只能当其中一个信息源**；
4. 组合搜索里 Calmar 提升主要来自**风险再分配**（不是收益变高）；
5. 任何结论都要看 DSR/PBO，别只看 Calmar。

---

## 6. 依赖与安装

```bat
cd /d <repo>
:: 1) 基础依赖（已在 .venv 里装好）
.venv\Scripts\python.exe -m pip install einops            :: Kronos 需要
:: 2) Kronos 权重（已下载，110MB，若丢失可重下）
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as d; d('NeoQuasar/Kronos-small', local_dir='v4/third_party/weights/Kronos-small'); d('NeoQuasar/Kronos-Tokenizer-base', local_dir='v4/third_party/weights/Kronos-Tokenizer-base')"
:: 3) TimesFM 权重（hf_cache 里已有）
:: 4) 启动
.venv\Scripts\python.exe -m dashboard      :: http://127.0.0.1:8710/v4
```

> Kronos 代码已 vendored 到 `v4/third_party/kronos_model`（原仓库 `from model.module import *`
> 已改为相对导入），不依赖 pip 安装。

---

## 7. 已知限制

1. **Kronos 是投机采样**（T=1.0, top_p=0.9, sample_count=1），单次预测有方差；建议 `sample_count=3` 取平均（慢 3 倍）。
2. **模型腿区间短**：2021 起才有足够上下文，联合窗口只有 ~4 年，样本外 ~3 年。
3. **因子库的天花板**：商品期货截面只有 60 个品种，IC 上限本来就低；股票端（cs1000）潜力更大，但需要财报/行业数据。
4. **pi 助手**执行任务时有本机文件权限，生产环境建议只开对话模式。
5. PBO/DSR 只能缓解、不能消除选择偏差；**新组合上线前必须前向跟踪**（`portfolio/shadow.py`、`cs1000/track.py`）。

---

## 8. 常用命令

```bat
:: 研究流水线（可重跑）
.venv\Scripts\python.exe -m v4.lab.10_factor_quality
.venv\Scripts\python.exe -m v4.lab.11_factor_legs
.venv\Scripts\python.exe -m v4.lab.12_model_forecast --models timesfm_price timesfm_rv kronos
.venv\Scripts\python.exe -m v4.lab.13_model_legs
.venv\Scripts\python.exe -m v4.lab.14_combo_search
.venv\Scripts\python.exe -m v4.lab.15_ui_export
.venv\Scripts\python.exe -m v4.lab.16_report

:: 界面
.venv\Scripts\python.exe -m dashboard            :: /v4
cs\启动TF3终端.vbs                               :: 原生窗口（默认 /v4）
```
