# CI-DB：国内期货 / 期权本地数据库

> 位置 `<repo>\db`｜面向回测的日频数据库：**期货逐合约 + 主力连续（复权）+ 期权全链（含 IV/希腊字母）+ VRP 面板**。
> 全部 parquet，单一入口 `api.py`；不依赖数据库服务、不联网也能跑。

---

## 1. 一分钟上手

```bat
cd /d <repo>\db

:: 1) 本地存量 -> 标准化表（不联网，约 45 秒）
..\.venv\Scripts\python.exe build.py

:: 2) 派生表（连续合约 / ATM / 期限结构 / VRP，约 10 秒）
..\.venv\Scripts\python.exe derive.py

:: 3) 体检（覆盖率 + 质量，约 1 分钟）
..\.venv\Scripts\python.exe qa.py

:: 4) 读数据
..\.venv\Scripts\python.exe -c "import api; print(api.main('rb').tail())"
```

补录（**用系统 Python 3.12**，它装了 akshare）：

```bat
"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe" backfill.py main
"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe" backfill.py opt --ex all --from 2017-04-19 --to 2025-12-31
:: 补完再跑 build.py + derive.py 重建
```

---

## 2. 表清单（`tables/`）

| 文件 | 行数 | 内容 | 主键 |
|---|---|---|---|
| `futures_daily.parquet` | 112 万 | 期货**逐合约**日线：OHLC、结算价、成交量、持仓量、乘数 | date + prod + contract |
| `options_daily.parquet` | 1304 万 | 期权**全链**：结算价、IV、delta、OI、标的价 F、dte | date + prod + contract |
| `main_vendor.parquet` | 21.5 万 | 供应商主力连续（新浪，2005+；未复权） | date + prod |
| `main_adj.parquet` | 23.6 万 | 主力连续（**结算价**，复权；P&L / 保证金对照用） | date + prod |
| `main_close.parquet` | 23.6 万 | 主力连续（**收盘价**，复权；**研究/信号/回测主口径**） | date + prod |
| `opt_atm.parquet` | 21.3 万 | 每个 (日期, 品种, 到期月) 的 ATM IV / 25d IV / skew / 平值 F | date + prod + yyyymm |
| `opt_front.parquet` | 4.3 万 | 每 (日期, 品种) 近月 + 次月：期限结构 `ts_slope`、`iv_slope` | date + prod |
| `vrp_daily.parquet` | 23.6 万 | **回测主表**：收益 + RV20/60 + 未来 RV + IV + VRP + 分位 | date + prod |
| `minute_1m.parquet` | 22.3 万 | **1 分钟**：主连 + 当前主力合约（统一 schema） | datetime + symbol |
| `minute_5m.parquet` | 18.2 万 | 5 分钟 | datetime + symbol |
| `minute_15m.parquet` | 62.9 万 | 15 分钟（并入旧 `futures_15m`，含 ag 2024-04 起） | datetime + symbol |
| `minute_30m.parquet` | 16.4 万 | 30 分钟（2026-11 新增） | datetime + symbol |
| `minute_60m.parquet` | 16.3 万 | 60 分钟 | datetime + symbol |
| `minute_coverage.parquet` | 1,292 | 每个 (周期, 代码) 的首末时间 / 根数 | period + symbol |
| `opt_atm_cffex.parquet` | 9 千 | 中金所 IO 的 ATM 面板（gamma_quant 原表） | date + yyyymm |
| `products.parquet` | 89 | 品种元数据：交易所、乘数、最小变动、覆盖区间 | prod |
| `calendar.parquet` | 5351 | 交易日历（2005-01 ~ 2026-11-13） | date |
| `coverage.parquet` | 91 | 每品种覆盖统计（qa.py 生成） | prod |

### 价格口径约定（2026-11-29 起）

> **研究 / 信号 / 回测统一用收盘价 `main_close`；`main_adj`（结算价）只做 P&L、保证金和旧报告对照。**
>
> 原因：结算价≈当日 VWAP，lag1 自相关 +0.08（收盘价 ≈ 0.00），会让动量/趋势类因子被系统性高估。
> v4 / `vibe_lab` 面板（`wide_close`）已按收盘价构建；卖方/套利用期权链自身价格，不受影响。

### 关键字段口径

| 字段 | 含义 |
|---|---|
| `contract` | 统一为 `品种+YYYYMM`（如 `rb202405`、`SR202407C5500`），不用交易所原始 3/4 位码 |
| `settle` | 交易所结算价；期货缺失时用 `close` 回填 |
| `iv` | **小数**（0.18 = 18%）；`vrp_daily.iv_atm_pct` 才是百分数 |
| `delta` | 交易所公布值（郑商所/上期所/广期所），已夹到 [-1, 1] |
| `F` | 期权标的期货价：本地链自带；补录数据用 put-call parity 反推 |
| `dte` | 自然日；本地链为精确到期日，补录数据为「交割月 1 号 - 15 天」近似 |
| `ret` | 主力连续日收益，**换月日按新合约两天价格计算**（无跨期跳空），截尾 ±25% |
| `adj_close` | 1000 起点累乘，可直接算净值 |
| `vrp` | `iv_atm_pct - rv20`（波动率点） |
| `*_pct252` | 过去 252 日的因果分位（0~1），回测择时用 |

---

## 3. 现在覆盖了什么

| 类别 | 覆盖 |
|---|---|
| 期货逐合约 OHLC+OI+成交量 | **83 品种**，2018-01 ~ **2026-11-13**（商品：郑商所/上期所/能源全部合约，大商所靠新浪最近 1 年；中金所：**IF 2010-04、TF 2013-09、IC/IH/T 2015、TS 2018-08、IM 2022-07、TL 2023-04 起全历史**） |
| 期货主力连续 | 87 品种，2005-01 ~ 2026-11-13（商品 + 股指/国债全部合约级复权） |
| 期权全链（含 IV） | **52 个品种**（郑商所 21 + 上期所 19 + 能源 4 + 广期所 5 + 中金所 IO/HO/MO）：**48 个品种在最新交易日有 IV** |
| 期权历史 | **2017-04 ~ 2026-11-13**（郑商所 2017-04、上期所 2018-09、**中金所 IO 2019-12-23 / MO 2022-07-22 / HO 2022-12-19**、广期所 2022-12 起） |
| 中金所专项 | IO/HO/MO 期权 **100% 有 OI+delta**（交易所原始文件）；IF/IC/IH/IM 主力连续分别从 2010/2015/2015/2022 年开始，换月已复权 |
| VRP 面板 | 87 品种日频；其中 48 个品种有完整 IV（约 4.5 万个品种日） |
| 分钟数据 | ❌ 暂未纳入（`D:\duanxian\raw` 每个品种约 10 天，不够回测） |

**数据来源**：`D:\duanxian`（期权全链/逐合约/主连）、`D:\gamma_quant`（IF/IO 历史）、`D:\qiquan`（大商所+广期所主连）、新浪财经（主连 + 大商所逐合约）、郑商所/上期所/能源中心/广期所/中金所官网（日行情批量文件）。

---

## 4. 已知缺口 / 限制

1. **大商所期权没有**。DCE 官网是瑞数反爬（412），免费源只能逐合约抓新浪（只有成交日有价，无法拼出完整链）。要补需要付费源（Tushare 2000 积分 / RQData / Wind）。
2. **2017 年之前没有期权**（品种本身也没上市）；期货主连可到 2005。
3. **广期所日行情不含 IV**：用 Black-76 从结算价反算（`pricer.py`），dte 为近似值，深度虚值可能反算不稳（已用价格>内在价值过滤）。
4. **供应商主连不复权**：`main_adj` 里 `status=="vendor"` 的品种（A/B/EB/LH/RR/LG/BZ/FB/PL/si/lc/SP 等）换月有跳空，做动量类因子要小心，或先补齐逐合约历史。
5. **中金所已补全**：IF/TF/IC/IH/T/TS/IM/TL 逐合约与 IO/HO/MO 期权均从上市日起全历史（本次已跑完），不再有“只有最近一段”的缺口。
6. **大商所逐合约已补到 2019-01**（`backfill_dce_contracts.py`，新浪到期合约接口保留约 5 年）；2005-2018 仍只能靠 `D:\duanxian\data\contracts2`（2018+）与供应商主连。
7. **IV 清洗**：越界（<0.5% 或 >300%）已置空；郑商所深度虚值的官方 IV 波动很大，做 skew 时建议按 delta 0.15~0.40 取。
8. **分钟只到「免费源上限」**：1m 4~5 天、5m 16~19 天、15m 46~60 天、30m 86 天、60m 170~182 天。
   长历史 1m/tick 需付费源（天勤专业版 / iFinD / 米筐）或每天跑 `minute_daily.bat` 累积。

---

## 5. 目录结构

```
<repo>\db\
├─ dbconfig.py     路径 / 67 品种元数据（交易所、乘数、最小变动）/ 到期码解析
├─ pricer.py       Black-76、向量化 IV 反解、put-call parity 估 F
├─ build.py        本地存量 -> 标准化表
├─ derive.py       连续合约 / ATM / 期限结构 / VRP
├─ backfill.py     联网补录（新浪主连 / 三家交易所期权批量文件）
├─ qa.py           体检 -> db_report.md / coverage.json
├─ api.py          读取接口（回测用）
├─ minute_collect.py    分钟抓取（1/5/15/30/60m，主连+合约）
├─ backfill_dce_contracts.py  大商所逐合约 2019+（新浪到期合约）
├─ make_inventory.py    覆盖清单 -> 数据清单_YYYYMMDD.md
├─ make_report.py       数据源调研报告 -> 数据源调研与补齐_YYYYMMDD.md
├─ minute_daily.bat     分钟数据每日累积（任务计划 15:35 / 23:35）
├─ run_backfill.sh 一键补录脚本
├─ tables/         最终 parquet 表
├─ raw/            联网抓取的原始缓存（可按日期增量）
└─ db_report.md    最新体检报告
```

---

## 6. API 速查

```python
import api

api.main("rb", "2023-01-01", "2024-12-31")   # 主力连续（复权）
api.main("rb", adjusted=False)               # 不复权
api.futures("SR", yyyymm=202407)             # 逐合约
api.options("au", start="2024-01-01")        # 期权全链
api.chain("2024-05-10", "SR")                # 某日完整链
api.atm("ag")                                # ATM IV / skew（按到期月）
api.front("ag")                              # 近月/次月期限结构
api.vrp("ag", "2023-01-01")                  # 回测主表
api.option_products()                        # 有期权的品种
api.coverage()                               # 覆盖统计

# 分钟（统一 schema：datetime/symbol/prod/kind/period/OHLCV/oi/source）
m15 = pd.read_parquet(r"<repo>\db\tables\minute_15m.parquet")
m15[m15.kind == "contract"]                  # 当前主力合约（无换月跳空）
m15[m15.kind == "main"]                      # 主力连续（有换月跳空）
```

---

## 7. 重建 / 增量更新

**一键更新到最新（推荐）**：

```bat
cd /d <repo>\db
bash daily_update.sh 5     :: 补最近 5 个自然日 + 重建 + 体检（约 8 分钟）
```

脚本依次做：期权（郑商所/上期所/广期所）→ 期货逐合约（郑商所/上期所/能源）→ 中金所（期权+期货）→ 大商所逐合约（新浪）→ 新浪主连 → `build.py` / `derive.py` / `qa.py`。

**分步命令**（用系统 Python 3.12 抓数据）：

```bat
python backfill.py opt --ex all --days 5        :: 期权最近 5 个交易日
python backfill.py fut --ex all --days 5        :: 期货逐合约
python backfill.py cffex --days 5              :: 中金所 IO/HO/MO + IF/IH/IC/IM
python backfill.py fut-sina                    :: 大商所逐合约（新浪，最近 240 天）
python backfill.py main                        :: 83 个品种主连
python build.py && python derive.py && python qa.py
```

分钟数据（每次 1~2 分钟；1m 只留 4 天，务必每天跑）：
```bat
.venv\Scripts\python.exe -m db.minute_collect --periods 1,5,15,30,60
.venv\Scripts\python.exe -m db.minute_collect --stat
```

补历史（可选）：
```bat
python backfill.py opt --ex czce --from 2017-04-19 --to 2020-12-31
python backfill.py fut --ex all --from 2018-01-01 --to 2021-12-31
python backfill.py cffex --from 2010-04-16 --to 2026-11-13   :: 约 40 分钟，已跑完
```

`build.py` 是幂等的：`raw/options_extra_*.parquet` 里已有的日期会去重（本地全链优先），重复跑不会重复计数；抓取失败的日期直接重跑即可（已缓存的原始文件不会再联网）。

---

## 8. 校验

见 `db_report.md`（每次 `qa.py` 覆盖）。当前 12 项检查：
主键唯一 / 价格>0 / high>=low / 合约级收益无极端跳变 / 供应商主连跳空 / IV 范围 / delta 范围 / 行权价 / 交易日连续 / VRP 覆盖率 / 换月频率。
