"""把能拿到的期货小周期数据全部补齐（2026-12-06）。

源：新浪免费分钟线（akshare `futures_zh_minute_sina`），**每次最多 1023 根**：
    | period | 1023 根 ≈ | 说明 |
    |---|---|---|
    | 5m  | 15 个交易日 | |
    | 15m | 46 个交易日 | |
    | 30m | 65~87 天 | 有夜盘的品种更多 |
    | 60m | 170+ 天 | |
（东方财富的 klt 接口在本机网络被掐，试过 113.RB0 等 secid 全部 RemoteDisconnected，故只用新浪。）

抓什么
    · 84 个**主连**（品种+0）× 4 个周期（5/15/30/60）
    · 每个品种按持仓量取 **top N 个具体合约** × 2 个周期（15/60）
    · 1 分钟：新浪只给 3~4 天，仍跑一遍（能补就补，日常需每日累积）

产出
    db/raw/intraday/{period}/{symbol}.parquet     增量合并（去重）
    db/tables/futures_{period}m.parquet          全量合并（主连 + 合约）
    db/tables/intraday_coverage.json             覆盖报告
用法（**系统 Python，akshare 不在 .venv**）
    python -X utf8 -m db.fetch_intraday_all --periods 5 15 30 60 --top 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "db" / "raw" / "intraday"
TAB = BASE / "db" / "tables"
COLS = ["datetime", "prod", "symbol", "open", "high", "low", "close", "volume", "oi", "period", "source"]


def say(*a):
    print(*a, flush=True)


def save(d: pd.DataFrame, symbol: str, period: str, src="sina") -> int:
    if d is None or d.empty:
        return 0
    d = d.copy()
    d = d.rename(columns={"hold": "oi", "position": "oi"})
    for c in ["open", "high", "low", "close", "volume", "oi"]:
        if c not in d.columns:
            d[c] = pd.NA
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["symbol"] = symbol
    d["prod"] = "".join(ch for ch in symbol if ch.isalpha()).upper()
    d["period"] = str(period)
    d["source"] = src
    out = d[COLS]
    p = RAW / str(period) / f"{symbol}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = pd.read_parquet(p)
        out = pd.concat([old, out], ignore_index=True)
    out = out.drop_duplicates(["symbol", "datetime"]).sort_values("datetime")
    out.to_parquet(p, index=False)
    return len(out)


def fetch(symbol: str, period: str) -> int:
    import akshare as ak
    for k in range(3):
        try:
            d = ak.futures_zh_minute_sina(symbol=symbol, period=str(period))
            return save(d, symbol, period)
        except Exception as e:                                    # noqa: BLE001
            if k == 2:
                say(f"   {symbol} {period}m FAIL {type(e).__name__}: {str(e)[:50]}")
                return 0
            time.sleep(0.5)


def merge() -> dict:
    cov = {}
    for period in (1, 5, 15, 30, 60):
        files = sorted((RAW / str(period)).glob("*.parquet")) if (RAW / str(period)).exists() else []
        if not files:
            continue
        frames = [pd.read_parquet(f) for f in files]
        D = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "datetime"])
        D["contract"] = D["symbol"]          # 兼容旧表口径（wk15/ft_data3 用 contract）
        D = D.sort_values(["symbol", "datetime"])
        D.to_parquet(TAB / f"futures_{period}m.parquet", index=False)
        per_sym = D.groupby("symbol").agg(bars=("datetime", "size"), d0=("datetime", "min"),
                                          d1=("datetime", "max"))
        cov[str(period)] = dict(symbols=int(D["symbol"].nunique()), rows=int(len(D)),
                                prods=int(D["prod"].nunique()),
                                d0=str(D["datetime"].min()), d1=str(D["datetime"].max()),
                                median_bars=int(per_sym["bars"].median()),
                                median_days=float(((per_sym["d1"] - per_sym["d0"]).dt.days).median()))
        say(f"[{period}m] {cov[str(period)]}")
    (TAB / "intraday_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1), "utf-8")
    return cov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=["5", "15", "30", "60"])
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--skip-contracts", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    if a.merge_only:
        merge()
        return

    import akshare as ak
    mains = ak.futures_display_main_sina()
    syms = [str(s) for s in mains["symbol"]]
    say(f"[主连] {len(syms)} 个 × {a.periods}")
    ok = 0
    for i, s in enumerate(syms, 1):
        for p in a.periods:
            n = fetch(s, p)
            ok += 1 if n else 0
            time.sleep(0.12)
        if i % 20 == 0:
            say(f"  {i}/{len(syms)} ok={ok}")
    say(f"[主连] 完成 ok={ok}")

    if not a.skip_contracts and a.top > 0:
        F = pd.read_parquet(TAB / "futures_daily.parquet",
                            columns=["date", "prod", "yyyymm", "volume", "oi"])
        last = F["date"].max()
        cur = F[(F["date"] == last) & (F["volume"].fillna(0) > 0)].copy()
        picks = cur.sort_values(["prod", "oi"], ascending=[True, False]).groupby("prod").head(a.top)
        sym2 = sorted({f"{p.upper()}{int(y) % 10000:04d}" for p, y in zip(picks["prod"], picks["yyyymm"])})
        say(f"[合约] top {a.top}/品种 → {len(sym2)} 个 × 15/60m")
        ok2 = 0
        for i, s in enumerate(sym2, 1):
            for p in ("15", "60"):
                n = fetch(s, p)
                ok2 += 1 if n else 0
                time.sleep(0.12)
            if i % 40 == 0:
                say(f"  {i}/{len(sym2)} ok={ok2}")
        say(f"[合约] 完成 ok={ok2}")

    merge()


if __name__ == "__main__":
    main()
