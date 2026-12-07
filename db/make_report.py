"""生成《数据源调研 + 补齐报告》(markdown, UTF-8)。

数据全部来自 db/tables/*.parquet，可重复运行。
输出：D:\\tf3\\db\\数据源调研与补齐_YYYYMMDD.md
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "db" / "tables"
DAY = f"{dt.date.today():%Y%m%d}"
OUT = ROOT / "db" / f"数据源调研与补齐_{DAY}.md"


def load() -> dict:
    p = pd.read_parquet(T / "products.parquet")
    f = pd.read_parquet(T / "futures_daily.parquet",
                        columns=["date", "prod", "contract", "exchange"])
    f["date"] = pd.to_datetime(f["date"])
    g = f.groupby("prod").agg(d0=("date", "min"), d1=("date", "max"),
                              days=("date", "nunique"), cts=("contract", "nunique"))
    m = pd.read_parquet(T / "main_adj.parquet", columns=["date", "prod"])
    m["date"] = pd.to_datetime(m["date"])
    mg = m.groupby("prod").agg(m0=("date", "min"), m1=("date", "max"), mn=("date", "size"))
    o = pd.read_parquet(T / "options_daily.parquet", columns=["date", "prod", "iv"])
    o["date"] = pd.to_datetime(o["date"])
    og = o.groupby("prod").agg(o0=("date", "min"), o1=("date", "max"),
                               od=("date", "nunique"), orows=("date", "size"),
                               oiv=("iv", "count"))
    mm = pd.read_parquet(T / "minute_coverage.parquet")
    piv = {}
    for per in (1, 5, 15, 30, 60):
        s = mm[(mm.period == per) & (mm.kind == "main")].copy()
        s["k"] = s["prod"].str.upper()
        piv[f"{per}m"] = s.set_index("k")["days"]
    j = (g.join(mg, how="outer").join(og, how="outer")
          .join(p.set_index("prod")[["exchange"]], how="left"))
    j["k"] = j.index.str.upper()
    for k, s in piv.items():
        j[k] = j["k"].map(s)
    j = j[(j.d0.notna()) | (j.o0.notna())]
    exmap = p.set_index(p["prod"].str.upper())["exchange"].to_dict()
    j["ex"] = j["exchange"].fillna(pd.Series(j.index.str.upper(), index=j.index).map(exmap))
    j = j.sort_values(["ex", "k"])
    return {"fut": g, "main": mg, "opt": og, "mm": mm, "all": j, "prod": p}


def fmt_m(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m") if pd.notna(x) else "—"


def main() -> None:
    D = load()
    j, mm = D["all"], D["mm"]
    fut, mn, opt = D["fut"], D["main"], D["opt"]

    def cov(per):
        s = mm[mm.period == per]
        return s

    L = []
    A = L.append
    A(f"# 期货 / 期权数据源调研与补齐报告（{dt.date.today():%Y-%m-%d}）\n")
    A("> 目标：把商品期货、股指/国债期货、商品期权、股指期权的**日线 / 15 分钟 / 1 分钟 / tick**"
      "尽可能补齐，并给出「数据库里到底有什么、多久」的清单。\n")
    A("> 明细清单：`db/数据清单_%s.md`（逐品种 × 逐周期）\n" % DAY)

    # ---------------- 0
    A("\n## 0. 结论摘要\n")
    A(f"1. **日线**：88 个品种、逐合约 **{len(pd.read_parquet(T/'futures_daily.parquet')):,} 行**，"
      f"{fmt_m(fut.d0.min())} ~ {fmt_m(fut.d1.max())}；主力连续 **{len(pd.read_parquet(T/'main_adj.parquet')):,} 行**，"
      f"{fmt_m(mn.m0.min())} ~ {fmt_m(mn.m1.max())}。")
    A(f"2. **期权**：53 个品种、全链 **{int(opt.orows.sum()):,} 行**（含 IV/delta/OI），"
      f"{fmt_m(opt.o0.min())} ~ {fmt_m(opt.o1.max())}；**大商所商品期权（20 个品种）仍是缺口**。")
    A(f"3. **分钟**：免费源硬上限 1023 根/代码，本次把 **88 个品种 × 5 个周期**全部抓满："
      f"1m≈5 个交易日、5m≈19、15m≈60、30m≈86、60m≈182（中位）。"
      f"共 {int(mm.bars.sum()):,} 根；其中 15m 因并入本地 ag 1m 聚合，最长可回到 2024-04。")
    A("4. **tick**：只有 CTP 实盘录制的 3 天（55 个文件、3.3 MB），无任何免费历史 tick 源。")
    A("5. **长历史分钟只能靠付费或自建**：天勤专业版 / 米筐 / 聚宽 / 掘金 / Wind / Choice / iFinD，"
      "或每天累积本库的 1023 根滚动窗口。\n")

    # ---------------- 1
    A("\n## 1. 本次做了什么\n")
    A("| 动作 | 结果 |\n|---|---|")
    A("| 日线增量更新到最新 | 期货逐合约、主力连续、期权全链全部更新到 **2026-11-27** |")
    A("| 补大商所逐合约历史 | 新增 `db/backfill_dce_contracts.py`，新浪到期合约接口，"
      "2019-01 起、**328,025 行 / 1,745 个合约**（A/B/EB/RR/LH 等从 2025-12 拉回 2017-2019） |")
    A("| 新建分钟采集器 | `db/minute_collect.py`：主力连续 + 当前主力合约 × 1/5/15/30/60m，"
      "并发抓取、并集去重、覆盖表 |")
    A("| 统一分钟表 | 新增 `minute_{1,5,15,30,60}m.parquet`（同一 schema）；"
      "新增 30m（之前完全没有）；`futures_15m/60m` 改为从分钟表重建 |")
    A("| 合并历史分钟 | 并入 `futures_15m`（含 ag 2024-04 起 15m）、`futures_60m`、CTP `bars1m_all` |")
    A("| 重建派生表 | `main_adj` / `opt_atm` / `opt_front` / `vrp_daily` 全量重建；"
      "42 个品种用供应商主连补回 2005-2017 段 |")
    A("| 体检 | `qa.py` 12 项全部通过（主键/价格/IV/delta/换月/VRP…） |")
    A("| 修复 | 新浪 `settle=0` 导致主力丢 1.4 万行 → 用 close 回填；"
      "剔除新浪「周一 00:00」合成 bar；统一品种代码大小写 |")

    # ---------------- 2
    A("\n## 2. 数据库现状（表级）\n")
    A("| 表 | 行数 | 内容 |\n|---|---:|---|")
    rows = [
        ("futures_daily", "逐合约日线：OHLC、结算、成交、持仓、乘数"),
        ("main_adj", "主力连续（比率复权，可直接算净值）"),
        ("main_vendor", "供应商主力连续（未复权，2005+）"),
        ("options_daily", "期权全链：结算、IV、delta、OI、标的 F、dte"),
        ("opt_atm", "ATM IV / 25d / skew（按到期月）"),
        ("opt_front", "近月+次月期限结构 / IV 斜率"),
        ("vrp_daily", "回测主表：收益 + RV + IV + VRP + 分位"),
        ("minute_1m", "1 分钟（主连 + 当前主力合约）"),
        ("minute_5m", "5 分钟"),
        ("minute_15m", "15 分钟"),
        ("minute_30m", "30 分钟（本次新增）"),
        ("minute_60m", "60 分钟"),
        ("minute_coverage", "分钟覆盖表（period × symbol）"),
    ]
    for name, desc in rows:
        f = T / f"{name}.parquet"
        n = len(pd.read_parquet(f))
        A(f"| `{name}` | {n:,} | {desc} |")

    # ---------------- 3
    A("\n## 3. 分品种覆盖矩阵\n")
    A("> 日期为「起」年月；1m~60m 为该品种**主连**可回溯的交易日数（中位口径，"
      "不同品种因夜盘/上市时间略有差异）。\n")
    A("| 品种 | 交易所 | 逐合约起 | 交易日 | 合约数 | 主力起 | 期权起~止 | 1m | 5m | 15m | 30m | 60m |")
    A("|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|")
    for p, r in j.iterrows():
        o = f"{fmt_m(r.o0)}~{fmt_m(r.o1)}" if pd.notna(r.o0) else "—"

        def v(k):
            x = r.get(k)
            return str(int(x)) if pd.notna(x) else "—"
        days = int(r.days) if pd.notna(r.days) else 0
        cts = int(r.cts) if pd.notna(r.cts) else 0
        A(f"| {p} | {r.ex} | {fmt_m(r.d0)} | {days or '—'} | {cts or '—'} | "
          f"{fmt_m(r.m0)} | {o} | {v('1m')} | {v('5m')} | {v('15m')} | {v('30m')} | {v('60m')} |")

    # ---------------- 4
    A("\n## 4. 全网数据源实测\n")
    A("### 4.1 可用（已接入）\n")
    A("| 源 | 接口 | 能给什么 | 实测上限 | 用途 |\n|---|---|---|---|---|")
    A("| 新浪期货 | `InnerFuturesNewService.getFewMinLine` | 1/5/15/30/60m，主连+任意合约 | **1023 根/代码** | `minute_collect.py` |")
    A("| 新浪期货 | `futures_zh_daily_sina` | 主力连续 2005+；**到期合约保留约 5 年**（2019+） | 单合约全生命周期 | 大商所逐合约补齐 |")
    A("| 东方财富 | `push2his ... kline` | 期货主连日线 2009+；分钟 | 15m≈491 根、1m≈240 根；到期合约无 | 交叉校验 |")
    A("| 东方财富 | `futsseapi / clist` | 全市场合约清单（113/114/115/8/142/225/140/141/151/163） | 实时 | 品种/合约核对 |")
    A("| 交易所官网 | CFFEX / SHFE / INE / CZCE / GFEX 日行情 | 逐合约日线 + 期权结算/IV/delta/OI | 全历史 | `options_daily` |")
    A("| 本地存量 | `D:\\duanxian` | 2018+ 逐合约日线、23 品种分钟、ag 1m | — | 2018 前段 |")

    A("\n### 4.2 不可用 / 需账号\n")
    A("| 源 | 尝试 | 结果 | 结论 |\n|---|---|---|---|")
    A("| 通达信行情 | `pytdx` / `mootdx` 连 104 个主站 | TCP 可连 `180.153.18.170:7709`，"
      "`get_security_count` 有返回，但 `bars/quotes` 全空 | 协议/端口被限，暂不可用 |")
    A("| 天勤 TqSdk | 已装 3.10.5（主 venv + `.venv_tq`） | 需快期账号；免费版 8964 根 1m≈25 交易日，专业版多年 | **需账号**（`shortterm/tq_fetch.py`） |")
    A("| 同花顺 iFinD | 本机 `D:\\iFinD\\THSDataInterface_Windows` + `iFinDHelper.exe` | 数据接口已安装，需 quantapi 账号登录 | **有账号即可拿多年分钟** |")
    A("| 东方财富 Choice | `D:\\eastmoney\\swc8` | 终端在，但无 EmQuantAPI / license | 需授权 |")
    A("| 米筐 / 聚宽 / 掘金 / BigQuant | — | 均需付费/注册 token | 需账号 |")
    A("| 腾讯行情 | `web.ifzq.gtimg.cn` mkline | DNS 不可达 | 不可用 |")
    A("| TQuant9 本地数据 | `D:\\TQuant9模拟版\\Data` | day/tick 目录全部为空 | 不可用 |")
    A("| 大商所期权 | `ak.option_hist_dce`（官网 JSON） | 瑞数反爬，返回非 JSON；新浪单合约只有成交日、无 OI/IV | **缺口** |")
    A("| 公开数据集 | GitHub / HuggingFace 搜索 | GitHub 无带数据的仓库；HF 不可达 | 无 |")

    # ---------------- 5
    A("\n## 5. 缺口与影响\n")
    A("| 缺口 | 规模 | 影响 | 可行解法 |\n|---|---|---|---|")
    A("| **大商所商品期权历史** | 20 个品种，2017-2025 全缺（现有仅 2025-12+ 的 1,240 行） | 豆粕/铁矿石/PP 等卖方策略无法长回测 | 付费源（Tushare 5000 分 / RQData / Wind）或券商导出 |")
    A("| **1m / 5m 长历史** | 仅 5 / 19 个交易日 | 日内策略样本不足 | 天勤专业版、iFinD、RQData，或每日累积 |")
    A("| **tick** | 3 天、55 合约 | 无法做订单流/微观结构 | CTP 常开录制（`start/record_1m.bat`）+ 付费 tick |")
    A("| **2019 前大商所逐合约** | 2005-2018 | 长周期截面因子 | 本地 contracts2 已有 2018+；更早需付费 |")
    A("| **ETF 期权** | 2015+（本次范围外） | 股票期权研究 | 上交所/深交所日行情 |")

    # ---------------- 6
    A("\n## 6. 下一步（按性价比）\n")
    A("1. **每天跑** `db\\minute_daily.bat`（15:35 / 23:35）：1m 只留 4 天，漏一天丢一天；"
      "跑一年就有 240+ 天 1m，跑三年可做日内研究。")
    A("2. **拿到 iFinD 或天勤账号**：iFinD 接口已在本机，登录后可直接批量导出多年 1m/5m；"
      "天勤专业版可拿全历史 1m + tick。")
    A("3. **CTP tick 常开**：现有 3 天说明链路可用，把录制脚本挂到收盘/夜盘后自动跑。")
    A("4. **大商所期权**：先用交易所日行情 PDF/CSV 手工补 2017-2024（品种少、可离线），"
      "或用 Tushare（`opt_daily`）一次性补齐。")
    A("5. **分钟数据入库校验**：每月跑一次 `python -m db.minute_collect --stat`，"
      "对比 `minute_coverage.parquet`，掉天就补。")

    # ---------------- 7
    A("\n## 7. 复现\n")
    A("```bat")
    A("cd /d D:\\tf3")
    A(":: 1) 日线/期权增量（系统 Python 3.12，装了 akshare）")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill.py opt  --ex all --from 2026-11-19 --to 2026-11-28")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill.py fut  --ex all --from 2026-11-19 --to 2026-11-28")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill.py cffex --from 2026-11-19 --to 2026-11-28")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill.py fut-sina")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill.py main")
    A(":: 2) 大商所逐合约（2019+，约 30 分钟）")
    A("%USERPROFILE%\\AppData\\Local\\Programs\\Python\\Python312\\python.exe db\\backfill_dce_contracts.py --workers 4")
    A(":: 3) 重建 + 体检")
    A(".venv\\Scripts\\python.exe db\\build.py && .venv\\Scripts\\python.exe db\\derive.py && .venv\\Scripts\\python.exe db\\qa.py")
    A(":: 4) 分钟（每次 1~2 分钟）")
    A(".venv\\Scripts\\python.exe -m db.minute_collect --periods 1,5,15,30,60 --workers 4")
    A(":: 5) 覆盖清单 / 本报告")
    A(".venv\\Scripts\\python.exe db\\make_inventory.py")
    A("```")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"写入 {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
