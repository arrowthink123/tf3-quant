"""C2：日内（t+0）腿的数据体检（2026-12-01）。

这条腿的价值在于「和所有日频腿零相关」，但前提是有足够的分钟/tick 数据。
这里只做一件事：把手上所有日内数据的**覆盖度**数清楚，对照「能开一条日内腿」的门槛
（≥20 个主力合约 × ≥60 个交易日），给出缺多少、怎么补。

产出：out/intraday_audit.json、figs/fig_c2_*.png、报告 04
用法：python -m portfolio.intraday_audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, plot_bars, say

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
DB = BASE / "db" / "tables"
NEED_DAYS, NEED_CONTRACTS = 60, 20


def cov(path: Path, tcol="datetime", ccol="contract", dcol=None) -> dict:
    if not path.exists():
        return dict(file=path.name, exists=False)
    d = pd.read_parquet(path)
    if d.empty:
        return dict(file=path.name, exists=True, rows=0)
    t = pd.to_datetime(d[tcol])
    day = t.dt.normalize()
    days = day.nunique()
    per_day_c = d.groupby(day)[ccol].nunique() if ccol in d.columns else pd.Series(dtype=float)
    per_day_n = day.value_counts()
    full = int((per_day_c >= NEED_CONTRACTS).sum()) if len(per_day_c) else 0
    return dict(file=path.name, exists=True, rows=int(len(d)), days=int(days),
                contracts=int(d[ccol].nunique()) if ccol in d.columns else None,
                bars_per_day=float(per_day_n.median()) if len(per_day_n) else np.nan,
                contracts_per_day=float(per_day_c.median()) if len(per_day_c) else np.nan,
                days_with20=full,
                start=str(t.min()), end=str(t.max()))


def main():
    say("C2 日内数据体检")
    rows = []
    for f, tcol, ccol in [("bars1m_all.parquet", "datetime", "contract"),
                          ("minute_1m.parquet", "datetime", "contract"),
                          ("web_minute_1m.parquet", "datetime", "contract"),
                          ("futures_15m.parquet", "datetime", "contract")]:
        c = cov(DB / f, tcol, ccol)
        c["用途"] = {"bars1m_all.parquet": "CTP 自采 1 分钟",
                     "minute_1m.parquet": "行情源 1 分钟",
                     "web_minute_1m.parquet": "新浪 1 分钟",
                     "futures_15m.parquet": "15 分钟（跨日）"}.get(f, "")
        rows.append(c)
        if c.get("rows"):
            say(f"  {f}: {c['rows']:,} 行 / {c['days']} 天 / {c.get('contracts')} 合约 / "
                f"{c['start'][:10]}~{c['end'][:10]}")
            say(f"      每天中位数 {c.get('bars_per_day', 0):.0f} 根、"
                f"{c.get('contracts_per_day', 0):.1f} 个合约；"
                f"「≥{NEED_CONTRACTS} 个合约」的天数 {c.get('days_with20', 0)}")
        else:
            say(f"  {f}: 缺失")

    # tick 原始目录
    tick = BASE / "db" / "raw" / "tick"
    tinfo = dict(days=0, files=0, mb=0.0, by_day={})
    if tick.exists():
        for day in sorted(p for p in tick.iterdir() if p.is_dir()):
            fs = list(day.glob("*.parquet"))
            sz = sum(f.stat().st_size for f in fs) / 1e6
            n = 0
            for f in fs[:200]:
                try:
                    n += len(pd.read_parquet(f, columns=["LastPrice"]))
                except Exception:                    # noqa: BLE001
                    pass
            tinfo["by_day"][day.name] = dict(files=len(fs), mb=round(sz, 1), ticks=n)
            tinfo["days"] += 1
            tinfo["files"] += len(fs)
            tinfo["mb"] += sz
        say(f"  db/raw/tick: {tinfo['days']} 个交易日 / {tinfo['files']} 个文件 / {tinfo['mb']:.1f} MB")

    bars = pd.DataFrame([r for r in rows if r.get("rows")])
    best = bars.loc[bars["days"].idxmax()] if len(bars) else None
    gap_days = max(0, NEED_DAYS - int(tinfo["days"]))
    day_tbl = pd.DataFrame(tinfo["by_day"]).T.reset_index().rename(columns={"index": "交易日"})
    say("\n能开一条日内腿吗？")
    say(f"  门槛：≥{NEED_CONTRACTS} 个主力合约 × ≥{NEED_DAYS} 个交易日")
    if best is not None:
        say(f"  最好的一份：{best['file']}  {best['days']} 天 × {best['contracts']} 合约")
    say(f"  tick 原始数据：{tinfo['days']} 天（还差 {gap_days} 天）")

    if len(day_tbl):
        f1 = plot_bars(day_tbl["交易日"].astype(str).tolist(),
                       day_tbl["ticks"].astype(float).tolist(),
                       FIG / "fig_c2_tick.png", "手上的 tick 数据：每天的条数", ylabel="tick 条数",
                       color="#0891b2")
    else:
        f1 = None
    f2 = plot_bars([r["file"].replace(".parquet", "") for r in rows],
                   [r.get("days", 0) for r in rows],
                   FIG / "fig_c2_days.png", "各分钟数据：覆盖的交易日数（绿线=60 天门槛）",
                   ylabel="交易日数", color="#0d9488")

    res = dict(tables=[{k: (v if not isinstance(v, (np.integer, np.floating)) else float(v))
                        for k, v in r.items()} for r in rows],
               tick=tinfo, need_days=NEED_DAYS, need_contracts=NEED_CONTRACTS,
               gap_days=gap_days,
               verdict="不够（需要连续采集）" if gap_days > 0 else "够了",
               figs=[str(p) for p in [f1, f2] if p])
    (OUT / "intraday_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                        default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "intraday_audit.json"))
    return res


if __name__ == "__main__":
    main()
