"""补录 15 分钟 / 60 分钟数据（新浪免费源，约 1~3 个月）。

    python backfill_intraday.py --what main --periods 15 60
    python backfill_intraday.py --what contracts --top 8 --periods 15
    python backfill_intraday.py --what local          # 本地 1 分钟聚合
    python backfill_intraday.py --what build          # 合并成表

输出
    db/raw/intraday/{period}/{symbol}.parquet
    db/tables/futures_15m.parquet / futures_60m.parquet
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import akshare as ak
import pandas as pd

from dbconfig import RAW, TABLES, canon_prod

INTR = RAW / "intraday"


def save(symbol: str, period: str, d: pd.DataFrame, source: str, merge: bool = True) -> None:
    d = d.rename(columns={"datetime": "datetime", "hold": "oi", "position": "oi"})
    for c in ["datetime", "open", "high", "low", "close", "volume", "oi"]:
        if c not in d.columns:
            d[c] = pd.NA
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["symbol"] = symbol
    d["prod"] = canon_prod("".join(ch for ch in symbol if ch.isalpha()))
    d["period"] = str(period)
    d["source"] = source
    p = INTR / str(period)
    p.mkdir(parents=True, exist_ok=True)
    cols = ["datetime", "prod", "symbol", "open", "high", "low", "close", "volume",
            "oi", "period", "source"]
    out = d[cols]
    f = p / f"{symbol}.parquet"
    if merge and f.exists():
        try:
            old = pd.read_parquet(f)
            out = (pd.concat([old, out], ignore_index=True)
                     .drop_duplicates(subset=["datetime"], keep="last")
                     .sort_values("datetime"))
        except Exception:
            pass
    out.to_parquet(f, index=False)


def fetch(symbol: str, period: str, force: bool = False) -> bool:
    """增量更新：文件里最新一根已经是今天就跳过，否则重拉并合并。"""
    p = INTR / str(period) / f"{symbol}.parquet"
    if p.exists() and not force:
        try:
            last = pd.read_parquet(p, columns=["datetime"])["datetime"].max()
            if pd.Timestamp(last).date() >= pd.Timestamp.today().date():
                return True
        except Exception:
            pass
    try:
        d = ak.futures_zh_minute_sina(symbol=symbol, period=str(period))
        if d is None or d.empty:
            return False
        save(symbol, period, d, "sina")
        return True
    except Exception as e:                                        # noqa: BLE001
        print(f"  {symbol} {period} FAIL {type(e).__name__}: {str(e)[:60]}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True,
                    choices=["main", "contracts", "local", "build"])
    ap.add_argument("--periods", nargs="+", default=["15"])
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    if args.what == "main":
        lst = ak.futures_display_main_sina()
        print(f"main symbols {len(lst)}", flush=True)
        ok = 0
        for i, r in enumerate(lst.itertuples(), 1):
            for per in args.periods:
                ok += fetch(r.symbol, per)
                time.sleep(0.15)
            if i % 20 == 0:
                print(f"  {i}/{len(lst)} ok={ok}", flush=True)
        print("done main", flush=True)
        return

    if args.what == "contracts":
        F = pd.read_parquet(TABLES / "futures_daily.parquet",
                            columns=["date", "prod", "contract", "yyyymm", "volume", "oi"])
        last = F["date"].max()
        cur = F[F["date"] == last].copy()
        cur = cur[cur["volume"].fillna(0) > 0]
        cur["oi"] = cur["oi"].fillna(0)
        picks = (cur.sort_values(["prod", "oi"], ascending=[True, False])
                    .groupby("prod").head(args.top))
        # 数据库 contract = 品种+YYYYMM；新浪要 品种+YYMM（如 rb2612 → RB2612）
        syms = sorted({f"{p.upper()}{int(y) % 10000:04d}"
                       for p, y in zip(picks["prod"], picks["yyyymm"])})
        print(f"contracts {len(syms)} (top {args.top}/prod, {last.date()})", flush=True)
        ok = 0
        for i, s in enumerate(syms, 1):
            for per in args.periods:
                ok += fetch(s, per)
                time.sleep(0.15)
            if i % 50 == 0:
                print(f"  {i}/{len(syms)} ok={ok}", flush=True)
        print("done contracts", flush=True)
        return

    if args.what == "local":
        p = Path(r"D:\duanxian\data\clean\ag_main_1min.csv")
        d = pd.read_csv(p)
        d["datetime"] = pd.to_datetime(d["datetime"])
        d = d.set_index("datetime").sort_index()
        out = []
        for per, rule in [(15, "15min"), (60, "60min")]:
            g = d["close"].resample(rule, label="right", closed="right").agg(
                ["first", "max", "min", "last"]).dropna()
            g.columns = ["open", "high", "low", "close"]
            g = g.reset_index()
            g["volume"] = pd.NA
            g["oi"] = pd.NA
            save("AG0", str(per), g, "local_1m_close")
            out.append((per, len(g)))
        print("local ag:", out, flush=True)
        return

    if args.what == "build":
        for per in ["15", "60"]:
            files = sorted((INTR / per).glob("*.parquet"))
            if not files:
                continue
            d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            d = d.dropna(subset=["datetime"]).sort_values(["prod", "symbol", "datetime"])
            d["contract"] = d["symbol"]
            d = d[["datetime", "prod", "contract", "open", "high", "low", "close",
                   "volume", "oi", "period", "source"]]
            f = TABLES / f"futures_{per}m.parquet"
            d.to_parquet(f, index=False)
            print(f"{f.name}: {len(d):,} 行 · {d['prod'].nunique()} 品种 · "
                  f"{d.datetime.min()} ~ {d.datetime.max()}", flush=True)
        return


if __name__ == "__main__":
    main()
