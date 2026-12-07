"""Tushare 补充：股票列表（含退市）+ 关键指数日线 + 交易日历（有权限的都拿）。

权限实测（2026-12-05）：`daily` 不限频；`stock_basic`/`index_daily`/`trade_cal`/`daily_basic`
等 1 次/分钟；`index_weight`/财务/资金流 无权限。

产出
    db/raw/ts_stock_basic.parquet      全部 A 股（L/D/P，含退市）—— 之前一直缺这个文件
    db/raw/ts_index_daily.parquet      关键指数（含中证500/1000/300、上证、创业板、科创50…）
    db/raw/ts_trade_cal.parquet        交易日历（若权限允许）
用法（系统 Python）
    python -X utf8 -m db.fetch_ts_extra
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.fetch_ts import TOKEN, RAW, pro  # noqa: E402

IDX = ["000001.SH", "000016.SH", "000300.SH", "000905.SH", "000852.SH", "000688.SH",
       "000010.SH", "000009.SH", "000013.SH", "000015.SH", "000903.SH", "000906.SH",
       "000985.SH", "932000.CSI", "399001.SZ", "399006.SZ", "399303.SZ", "399905.SZ",
       "399852.SZ", "399300.SZ", "399016.SZ", "H00852.CSI", "H00300.CSI"]


def say(*a):
    print(*a, flush=True)


def basic(p):
    out = []
    for st in ("L", "D", "P"):
        for k in range(3):
            try:
                d = p.stock_basic(exchange="", list_status=st,
                                  fields="ts_code,symbol,name,area,industry,market,list_date,delist_date,is_hs")
                break
            except Exception as e:                                # noqa: BLE001
                say(f"  {st} 重试 {k}: {str(e)[:60]}")
                time.sleep(62)
                d = pd.DataFrame()
        if len(d):
            d["list_status"] = st
            out.append(d)
            say(f"  {st}: {len(d)}")
        if st != "P":
            time.sleep(62)
    D = pd.concat(out) if out else pd.DataFrame()
    if len(D):
        D.to_parquet(RAW / "ts_stock_basic.parquet")
        say(f"[basic] {len(D)} 只（L/P/D）-> ts_stock_basic.parquet")
    return D


def index_daily(p):
    out = []
    old = RAW / "ts_index_daily.parquet"
    if old.exists():
        out.append(pd.read_parquet(old))
        have = set(pd.concat(out)["ts_code"].unique())
    else:
        have = set()
    for i, c in enumerate(IDX, 1):
        if c in have:
            say(f"  [{i}/{len(IDX)}] {c} 已有，跳过")
            continue
        try:
            d = p.index_daily(ts_code=c, start_date="20040101", end_date="20261231")
            if len(d):
                out.append(d)
                say(f"  [{i}/{len(IDX)}] {c} {len(d)} 行 {d['trade_date'].min()}~{d['trade_date'].max()}")
        except Exception as e:                                    # noqa: BLE001
            say(f"  [{i}/{len(IDX)}] {c} 失败 {str(e)[:60]}")
        time.sleep(62)
    if out:
        D = pd.concat(out).drop_duplicates(["ts_code", "trade_date"])
        D.to_parquet(RAW / "ts_index_daily.parquet")
        say(f"[index] {D['ts_code'].nunique()} 个指数 / {len(D):,} 行")


def calendar(p):
    try:
        d = p.trade_cal(exchange="SSE", start_date="20000101", end_date="20261231")
        d.to_parquet(RAW / "ts_trade_cal.parquet")
        say(f"[cal] {len(d)} 行")
    except Exception as e:                                        # noqa: BLE001
        say(f"[cal] 失败 {str(e)[:80]}")


def main() -> None:
    p = pro()
    basic(p)
    index_daily(p)
    calendar(p)
    say("done")


if __name__ == "__main__":
    main()
