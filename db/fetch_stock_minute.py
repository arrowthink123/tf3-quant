"""股票/指数分钟线补齐（2026-12-06）：沪深300 + 中证500 成分 + 主要指数。

源：新浪 `stock_zh_a_minute(symbol='sh600519', period='5|15|30|60')` —— 实测 **1,970 根**（比期货的 1023 多），
约 6 个月的 15m/60m；指数同接口（sh000300 / sh000905 / sh000852 / sh000016）。

抓什么
    ① 沪深300 代理池（市值前 300，最新一个月）× 15/60 分钟
    ② 中证500 代理池（301~800）× 15/60 分钟
    ③ 4 个指数 × 5/15/30/60
产出
    db/raw/stock_min/{period}/{symbol}.parquet（增量合并）
    db/tables/stock_{p}m.parquet
    db/tables/stock_min_coverage.json
用法（系统 Python）
    python -X utf8 -m db.fetch_stock_minute            # 全量（约 25 分钟）
    python -X utf8 -m db.fetch_stock_minute --periods 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "db" / "raw" / "stock_min"
TAB = BASE / "db" / "tables"
INDEX = ["sh000300", "sh000905", "sh000852", "sh000016", "sh000001", "sz399006"]


def say(*a):
    print(*a, flush=True)


def universe() -> list[str]:
    out = []
    for f in ("cs500/out/rebal300_proxy.parquet", "cs500/out/rebal500_proxy.parquet"):
        p = BASE / f
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        d["date"] = pd.to_datetime(d["date"])
        last = d[d["date"] == d["date"].max()]
        out += list(last["code"].astype(str))
    out = sorted(set(out))
    # 6 位代码 → 交易所前缀
    syms = []
    for c in out:
        if c.startswith(("60", "68", "9")):
            syms.append("sh" + c)
        elif c.startswith(("00", "30", "2")):
            syms.append("sz" + c)
        elif c.startswith(("4", "8")):
            syms.append("bj" + c)
    return syms


def save(d: pd.DataFrame, sym: str, period: str) -> int:
    if d is None or d.empty:
        return 0
    d = d.copy()
    d.columns = [str(c).lower() for c in d.columns]
    if "day" not in d.columns:
        return 0
    d["datetime"] = pd.to_datetime(d["day"])
    d["symbol"] = sym
    for c in ("open", "high", "low", "close", "volume", "amount"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    cols = [c for c in ("datetime", "symbol", "open", "high", "low", "close", "volume", "amount") if c in d.columns]
    out = d[cols]
    p = RAW / str(period) / f"{sym}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        out = pd.concat([pd.read_parquet(p), out], ignore_index=True)
    out = out.drop_duplicates(["symbol", "datetime"]).sort_values("datetime")
    out.to_parquet(p, index=False)
    return len(out)


def fetch(sym: str, period: str) -> int:
    import akshare as ak
    for k in range(3):
        try:
            return save(ak.stock_zh_a_minute(symbol=sym, period=str(period)), sym, period)
        except Exception as e:                                    # noqa: BLE001
            if k == 2:
                say(f"   {sym} {period}m FAIL {type(e).__name__}: {str(e)[:50]}")
                return 0
            time.sleep(0.6)


def merge() -> dict:
    cov = {}
    for period in (1, 5, 15, 30, 60):
        files = sorted((RAW / str(period)).glob("*.parquet")) if (RAW / str(period)).exists() else []
        if not files:
            continue
        D = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        D = D.drop_duplicates(["symbol", "datetime"]).sort_values(["symbol", "datetime"])
        D.to_parquet(TAB / f"stock_{period}m.parquet", index=False)
        per = D.groupby("symbol").agg(bars=("datetime", "size"), d0=("datetime", "min"), d1=("datetime", "max"))
        cov[str(period)] = dict(symbols=int(D["symbol"].nunique()), rows=int(len(D)),
                                d0=str(D["datetime"].min()), d1=str(D["datetime"].max()),
                                median_bars=int(per["bars"].median()),
                                median_days=float(((per["d1"] - per["d0"]).dt.days).median()))
        say(f"[{period}m] {cov[str(period)]}")
    (TAB / "stock_min_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1), "utf-8")
    return cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=["15", "60"])
    ap.add_argument("--index-periods", nargs="+", default=["5", "15", "30", "60"])
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    if a.merge_only:
        merge()
        return
    syms = universe()
    say(f"[成分] {len(syms)} 只 × {a.periods}")
    ok = 0
    for i, s in enumerate(syms, 1):
        for p in a.periods:
            ok += 1 if fetch(s, p) else 0
            time.sleep(0.12)
        if i % 50 == 0:
            say(f"  {i}/{len(syms)} ok={ok}")
    say(f"[成分] 完成 ok={ok}")

    say(f"[指数] {len(INDEX)} × {a.index_periods}")
    for s in INDEX:
        for p in a.index_periods:
            fetch(s, p)
            time.sleep(0.15)
    merge()
    say("done")


if __name__ == "__main__":
    main()
