"""生成《数据库品种 × 周期 覆盖清单》markdown。

输出：D:\\tf3\\db\\数据清单_YYYYMMDD.md（同时打印摘要）

对每个品种给出：
  - 日线：逐合约起止 / 合约数 / 交易日数；主力连续起止
  - 期权：起止 / 品种日数 / 到期月数
  - 分钟：1/5/15/30/60 分钟（主连 + 当前主力合约）起止 / 根数
  - tick：CTP 录制覆盖
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "db" / "tables"
OUT = ROOT / "db" / f"数据清单_{dt.date.today():%Y%m%d}.md"


def fmt(d) -> str:
    if pd.isna(d):
        return "-"
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def table_overview() -> pd.DataFrame:
    rows = []
    for f in sorted(T.glob("*.parquet")):
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        rows.append({"table": f.stem, "rows": len(d), "MB": round(f.stat().st_size / 1e6, 1),
                     "cols": len(d.columns)})
    return pd.DataFrame(rows)


def fut_by_prod() -> pd.DataFrame:
    fd = pd.read_parquet(T / "futures_daily.parquet",
                         columns=["date", "prod", "contract", "volume", "exchange"])
    fd["date"] = pd.to_datetime(fd["date"])
    g = fd.groupby("prod").agg(
        ex=("exchange", "first"), d0=("date", "min"), d1=("date", "max"),
        days=("date", "nunique"), contracts=("contract", "nunique"),
        rows=("date", "size"))
    ma = pd.read_parquet(T / "main_adj.parquet", columns=["date", "prod", "status"])
    ma["date"] = pd.to_datetime(ma["date"])
    mg = ma.groupby("prod").agg(m_d0=("date", "min"), m_d1=("date", "max"),
                                m_days=("date", "nunique"), m_src=("status", "first"))
    return g.join(mg, how="outer")


def opt_by_prod() -> pd.DataFrame:
    od = pd.read_parquet(T / "options_daily.parquet",
                         columns=["date", "prod", "contract", "iv", "oi"])
    od["date"] = pd.to_datetime(od["date"])
    od["has_iv"] = od["iv"].notna()
    g = od.groupby("prod").agg(
        o_d0=("date", "min"), o_d1=("date", "max"), o_days=("date", "nunique"),
        o_contracts=("contract", "nunique"), o_rows=("date", "size"),
        iv_days=("has_iv", "sum"))
    return g


def minute_by_prod() -> pd.DataFrame:
    rows = []
    for per in (1, 5, 15, 30, 60):
        f = T / f"minute_{per}m.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=["datetime", "symbol", "prod", "kind"])
        d["datetime"] = pd.to_datetime(d["datetime"])
        d["date"] = d.datetime.dt.normalize()
        for (prod, kind), g in d.groupby(["prod", "kind"]):
            rows.append({"prod": prod, "kind": kind, "period": per,
                         "d0": g.datetime.min(), "d1": g.datetime.max(),
                         "days": g.date.nunique(), "bars": len(g),
                         "n_sym": g.symbol.nunique()})
    return pd.DataFrame(rows)


def tick_cover() -> pd.DataFrame:
    rows = []
    for day in sorted((ROOT / "db" / "raw" / "tick").glob("2*")):
        if not day.is_dir():
            continue
        fs = list(day.glob("*.parquet"))
        if not fs:
            continue
        rows.append({"date": day.name, "files": len(fs),
                     "MB": round(sum(f.stat().st_size for f in fs) / 1e6, 2)})
    return pd.DataFrame(rows)


def main() -> None:
    ov = table_overview()
    fut = fut_by_prod().sort_index()
    opt = opt_by_prod()
    mm = minute_by_prod()
    tk = tick_cover()

    L = []
    A = L.append
    A(f"# 期货 / 期权数据库覆盖清单（{dt.date.today():%Y-%m-%d}）\n")
    A(f"> 目录 `{T}`｜由 `db/make_inventory.py` 自动生成\n")

    A("\n## 0. 一句话\n")
    A(f"- 日线：**{len(fut)} 个品种**、逐合约 **{int(fut['rows'].sum()):,} 行**，"
      f"区间 {fmt(fut['d0'].min())} ~ {fmt(fut['d1'].max())}")
    ovo = opt.dropna(subset=["o_d0"])
    A(f"- 期权：**{len(ovo)} 个品种**、全链 **{int(ovo['o_rows'].sum()):,} 行**，"
      f"区间 {fmt(ovo['o_d0'].min())} ~ {fmt(ovo['o_d1'].max())}")
    for per in (1, 5, 15, 30, 60):
        s = mm[mm.period == per]
        if s.empty:
            continue
        A(f"- {per} 分钟：**{s['prod'].nunique()} 个品种 / {s.n_sym.sum()} 个代码**、"
          f"**{int(s.bars.sum()):,} 根**，可回溯 {int(s.days.median())} 个交易日"
          f"（中位），区间 {fmt(s.d0.min())} ~ {fmt(s.d1.max())}")
    if not tk.empty:
        A(f"- tick：**{len(tk)} 天**、{int(tk.files.sum())} 个文件、{tk.MB.sum():.1f} MB（CTP 实盘录制）")

    A("\n## 1. 表级清单\n")
    A("| 表 | 行数 | MB | 列数 |\n|---|---:|---:|---:|")
    for r in ov.itertuples():
        A(f"| `{r.table}` | {r.rows:,} | {r.MB} | {r.cols} |")

    A("\n## 2. 日线：逐品种\n")
    A("| 品种 | 交易所 | 逐合约起 | 逐合约止 | 交易日 | 合约数 | 行数 | 主力起 | 主力止 | 主力来源 |")
    A("|---|---|---|---|---:|---:|---:|---|---|---|")
    for p, r in fut.iterrows():
        if pd.isna(r.get("d0")):
            continue
        A(f"| {p} | {r.ex} | {fmt(r.d0)} | {fmt(r.d1)} | {int(r.days)} | "
          f"{int(r.contracts)} | {int(r.rows):,} | {fmt(r.m_d0)} | {fmt(r.m_d1)} | {r.m_src} |")

    A("\n## 3. 期权：逐品种（全链，含 IV/delta/OI）\n")
    A("| 品种 | 起 | 止 | 品种日 | 合约数 | 行数 | 有 IV 行数 |")
    A("|---|---|---|---:|---:|---:|---:|")
    for p, r in ovo.sort_values("o_rows", ascending=False).iterrows():
        A(f"| {p} | {fmt(r.o_d0)} | {fmt(r.o_d1)} | {int(r.o_days)} | "
          f"{int(r.o_contracts)} | {int(r.o_rows):,} | {int(r.iv_days):,} |")

    A("\n## 4. 分钟：逐周期\n")
    for per in (1, 5, 15, 30, 60):
        s = mm[mm.period == per]
        if s.empty:
            continue
        A(f"\n### {per} 分钟\n")
        A("| 品种 | 主连起 | 主连止 | 主连根数 | 主力合约起 | 主力合约止 | 合约根数 |")
        A("|---|---|---|---:|---|---|---:|")
        piv = s.pivot_table(index="prod", columns="kind",
                            values=["d0", "d1", "bars"], aggfunc="first")
        for p in sorted(s["prod"].unique()):
            def g(k, f):
                try:
                    return piv.loc[p, (f, k)]
                except Exception:
                    return None
            def iv(x):
                return int(x) if pd.notna(x) else 0
            A(f"| {p} | {fmt(g('main', 'd0'))} | {fmt(g('main', 'd1'))} | "
              f"{iv(g('main','bars'))} | {fmt(g('contract','d0'))} | "
              f"{fmt(g('contract','d1'))} | {iv(g('contract','bars'))} |")

    if not tk.empty:
        A("\n## 5. tick（CTP 录制）\n")
        A("| 日期 | 文件数 | MB |\n|---|---:|---:|")
        for r in tk.itertuples():
            A(f"| {r.date} | {r.files} | {r.MB} |")

    A("\n## 6. 口径与来源\n")
    A("- 日线逐合约：郑商所/上期所/能源/广期所官网批量文件 + 大商所（新浪最近 240 天，"
      "2018+ 来自 `D:\\duanxian` 本地存量）+ 中金所官网全历史。")
    A("- 主力连续：`main_adj` = 最大持仓合约 + 比率复权，可直接算净值。")
    A("- 期权：郑商所/上期所/广期所/中金所官网日行情（含 IV、delta、OI）；"
      "大商所仅新浪最近一年（见缺口）。")
    A("- 分钟：新浪 `InnerFuturesNewService.getFewMinLine`，单代码硬上限 **1023 根**；"
      "1m≈4 交易日、5m≈16、15m≈46、30m≈86、60m≈173。")
    A("- tick：`db/raw/tick/<日期>/<合约>.parquet`，由 `start/record_1m.bat` 系列 CTP 录制。")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"写入 {OUT}  ({OUT.stat().st_size/1024:.1f} KB)")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
