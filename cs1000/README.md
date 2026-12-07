# cs1000 —— 中证1000 时序预测选股 + IM 对冲（研究沙盒）

一句话：**每期用 TimesFM 3.0 预测中证1000 每只成分股 20 日后的价格 → 截面排序 → 买前 35%
（按指数权重归一）→ 用 IM 股指期货做 β 中性对冲 → 每月调仓**，并与基线（20 日反转 / 动量 / 随机）对比。

## 数据（全部免费源，无 token）
| 表 | 来源 | 说明 |
|---|---|---|
| `out/close_hfq.parquet` | 新浪 `klc_kl.js` + `hfq.js` | 5218 只 × 1666 交易日**后复权**收盘（含分红再投） |
| `out/mcap.parquet` | 新浪 `ShareAmount` | 历史**流通市值** = 不复权价 × 当期流通股本 |
| `out/volume.parquet` | 同上 | 成交量 |
| `out/index_daily.parquet` | 中证官网 `perf/index-perf` | 000852（价格）+ **H00852（全收益）** |
| `out/cons_latest.parquet` / `weight_latest.parquet` | 中证官网 `cons.xls` / `closeweight.xls` | 官方最新成分与月度权重（仅最新，历史用复刻） |

## 流程
```bat
python -m cs1000.data all                      :: 抓数（约 10 分钟；全A 5218 只）
python -m cs1000.universe                      :: 自建复刻：第 801~1800 名 = 中证1000，权重∝流通市值
.venv\Scripts\python -m cs1000.signals --ctx 512 --h 20 --workers 1   :: TimesFM 打分（约 2 小时）
python -m cs1000.baselines --full              :: 基线：20日反转 / 动量 / 随机（秒级）
python -m cs1000.backtest --score model         :: 回测（model/rev/mom/rand）
python -m cs1000.report                        :: 汇总表 + 净值图
```

## 关键口径
- **复刻校验**：与官方 000852 日收益相关 **0.987**、年化跟踪误差 **4.3%**（流通市值 vs 自由流通市值差异）
- 多头权重：复刻指数权重（选中集合内归一化）→ 多头敞口 = 空头名义
- 空头：IM 主力，β 中性（滚动 60 日 β，整手取整，1 手 = 200 元/点）
- 成本：12bp × 双向换手（佣金+印花+滑点）
- 基准三层：复刻指数（同权重全持仓）/ 000852（价格）/ H00852（全收益）

## 官方权重口径（2026-11-19 新增）

`doc@0.xls`（中证官网 closeweight，**仅 2026-10-30 一期**）→ 按官方权重配仓的回测链路：

```bat
python -m cs1000.weights_official                                 :: xls → out/weight_official.parquet
.venv\Scripts\python.exe -m cs1000.signals_official --dates 2026-10-30,2026-11-18   :: 官方 1000 只全量打分
python -m cs1000.backtest_official --suite                        :: 15 个口径（official/replica/equal × pit/official 宇宙）
python -m cs1000.live_portfolio_official --N 10000000             :: 当前可执行组合（含整手股数）
python -m cs1000.live_portfolio_official --realized               :: 上一期已实现跟踪
python -m cs1000.report_official                                  :: 报告（md/html/pdf + 8 图）
```

结果：字面口径 年化 **12.39%** / 回撤 **-8.94%** / Sharpe 1.17；**同口径随机 9.20% = 偏差水位**，
模型真实增量 ≈ +3.2pp/年（详见 `cs1000_官方权重口径结论.md`）。

## 调仓与回撤优化（2026-11-19 晚）

```bat
python -m cs1000.diagnostics      :: 持有期统计 + 分期限 IC（diag_hold/diag_gain.json）
python -m cs1000.improve --suite   :: 26 个结构实验（缓冲带/季度/波动目标/刹车/组合信号）
python -m cs1000.report_improve    :: 报告（5 图）
```

要点：名义月度调仓、名字均持 2.1 个月、月换手 49%；模型 IC 20 日 +0.017（增益 ≈ +1pp/年，不显著）；
**缓冲带 70~80%（跌出后 30% 才卖）→ 回撤 -10.1%→-8.3%、年化 3.4%→6.3%**；季度调仓更差。

## 输入变换与排序指标（2026-11-19 夜）

```bat
.venv\Scripts\python.exe -m cs1000.signals_v2 --transform logret --periods 24 --sample 300   :: logprice/logret/zret/relprice
python -m cs1000.signals_price      :: 13 个纯价格指标（rev5/vol60/maxret20…）
python -m cs1000.eval_v2            :: 输入变换 × 排序指标的 IC 与回测
python -m cs1000.eval_indicators    :: 价格指标 IC + Calmar
python -m cs1000.combos             :: 模型+rev5 组合（含缓冲带）
python -m cs1000.report_v3          :: 报告（4 图）
```

结论：对数收益输入让模型变动量外推（IC -0.049）；**标准化是空操作**（TimesFM 内部归一化，zret≡logret）；
相对价格 IC≈0；斜率 IC 0.031 > 端点 0.027（噪声内）；曲率 -0.044；**Calmar 只能靠卖出规则（缓冲带 0.34→0.76）+ rev5 组合**。

## 目录
| 文件 | 作用 |
|---|---|
| `data.py` | 抓数 + 宽表 |
| `sina.py` | 新浪 K 线/股本/复权因子（自写，比 akshare 快且线程安全） |
| `universe.py` | 时点成分 + 权重复刻 + 校验 |
| `signals.py` | TimesFM 批量打分（多云 worker 掉头慢，建议 1 worker 16 线程） |
| `baselines.py` | 反转/动量/随机基线 |
| `backtest.py` | L0 向量化回测 + 归因 + IC |
| `report.py` | 汇总报告 |
| `weights_official.py` | 官方 closeweight xls → parquet |
| `backtest_official.py` | 权重/宇宙可插拔回测（15 个口径矩阵） |
| `signals_official.py` | 官方 1000 只全量 TimesFM 打分 |
| `live_portfolio_official.py` | 当前可执行组合 + 上一期已实现 |
| `report_official.py` | 官方权重口径图表与报告 |
| `diagnostics.py` | 持有期 / 分期限 IC 诊断 |
| `improve.py` | 调仓频率、缓冲带、波动目标、刹车等结构实验 |
| `report_improve.py` | 调仓与回撤优化报告 |
| `signals_v2.py` | 输入变换（logprice/logret/zret/relprice）+ 派生排序指标 |
| `signals_price.py` | 13 个纯价格指标打分 |
| `eval_v2.py` / `eval_indicators.py` / `combos.py` / `report_v3.py` | 输入变换/指标/组合的评估与报告 |
