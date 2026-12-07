"""补录沪深 ETF 期权日频（新浪，当前挂牌合约）。"""
from __future__ import annotations

import re
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "db" / "raw" / "etf_options"
TAB = ROOT / "db" / "tables"
RAW.mkdir(parents=True, exist_ok=True)

UNDER = {"50ETF": "510050", "300ETF": "510300", "500ETF": "510500",
         "创业板ETF": "159915", "科创50ETF": "588000"}


def parse_name(name: str):
    m = re.search(r"(\d+)月(\d+)", str(name))
    if not m:
        return None, None
    cp = "C" if "购" in str(name) else ("P" if "沽" in str(name) else None)
    return cp, float(m.group(2))


def fetch(code: str, und: str, month: str, cp: str, retries: int = 2) -> bool:
    p = RAW / f"{code}.parquet"
    if p.exists() and p.stat().st_size > 0:
        return True
    for _ in range(retries):
        try:
            meta = ak.option_sse_greeks_sina(symbol=code)
            nm = str(meta.iloc[0, 1])
            c2, k = parse_name(nm)
            d = ak.option_sse_daily_sina(symbol=code)
            if d is None or d.empty:
                return False
            d = d.rename(columns={"日期": "date", "开盘": "open", "最高": "high",
                                  "最低": "low", "收盘": "close", "成交量": "volume"})
            d["date"] = pd.to_datetime(d["date"])
            d["code"] = code
            d["underlying"] = und
            d["name"] = nm
            d["month"] = month
            d["cp"] = c2 or cp
            d["strike"] = k
            d.to_parquet(p, index=False)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    return False


def main() -> None:
    rows, ok, fail = [], 0, []
    for name, code in UNDER.items():
        try:
            months = ak.option_sse_list_sina(symbol=name)
        except Exception as e:  # noqa: BLE001
            print(name, "list FAIL", type(e).__name__, flush=True)
            continue
        print(name, code, months, flush=True)
        for m in months:
            for cp_cn, cp in [("看涨期权", "C"), ("看跌期权", "P")]:
                try:
                    cs = ak.option_sse_codes_sina(symbol=cp_cn, trade_date=m, underlying=code)
                except Exception:  # noqa: BLE001
                    continue
                for c in cs["期权代码"].tolist():
                    if fetch(str(c), name, m, cp):
                        d = pd.read_parquet(RAW / f"{c}.parquet")
                        rows.append(d)
                        ok += 1
                    else:
                        fail.append(str(c))
                    time.sleep(0.12)
        print(f"  {name}: ok={ok} fail={len(fail)}", flush=True)
    if rows:
        out = pd.concat(rows, ignore_index=True)
        out = out[["date", "underlying", "code", "name", "month", "cp", "strike",
                   "open", "high", "low", "close", "volume"]]
        out["prod"] = out["underlying"]
        out["source"] = "sina_etf"
        out = out.sort_values(["date", "underlying", "code"]).reset_index(drop=True)
        out.to_parquet(TAB / "etf_options_daily.parquet", index=False)
        print("saved", out.shape, out.date.min(), out.date.max(), out.underlying.nunique())
        print(out.groupby("underlying").agg(n=("code", "size"), contracts=("code", "nunique"),
                                            start=("date", "min"), end=("date", "max")).to_string())
    print("ok", ok, "fail", len(fail), fail[:10])


if __name__ == "__main__":
    main()
