"""抓取 ETF 期权当日分钟线（新浪，仅当日）。"""
from __future__ import annotations

import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "db" / "tables"
UNDER = {"50ETF": "sh510050", "300ETF": "sh510300", "500ETF": "sh510500",
         "创业板ETF": "sz159915", "科创50ETF": "sh588000"}


def spot(sym: str) -> float:
    d = ak.option_sse_underlying_spot_price_sina(symbol=sym)
    return float(d.iloc[6, 1])


def main() -> None:
    d = pd.read_parquet(TAB / "etf_options_daily.parquet")
    day = d["date"].max()
    d = d[(d["date"] == day) & (d["month"] == "202611") & (d["volume"] > 0)]
    rows = []
    for name, sym in UNDER.items():
        s = spot(sym)
        g = d[d["underlying"] == name]
        if g.empty or not s:
            continue
        ks = g["strike"].dropna().unique()
        picks = sorted(ks, key=lambda k: abs(k - s))[:3]
        g = g[g["strike"].isin(picks)]
        print(name, "spot", s, "strikes", picks, "n", len(g), flush=True)
        for r in g.itertuples(index=False):
            try:
                m = ak.option_sse_minute_sina(symbol=r.code)
                m = m.rename(columns={"日期": "date", "时间": "time", "价格": "price",
                                      "成交": "volume", "持仓": "oi", "均价": "avg"})
                m["date"] = pd.to_datetime(m["date"])
                m["underlying"], m["code"], m["cp"], m["strike"] = name, r.code, r.cp, r.strike
                rows.append(m)
            except Exception as e:  # noqa: BLE001
                print("  fail", r.code, type(e).__name__, flush=True)
            time.sleep(0.15)
    if rows:
        out = pd.concat(rows, ignore_index=True)
        out["source"] = "sina_etf_minute"
        out = out.sort_values(["date", "time", "code"]).reset_index(drop=True)
        out.to_parquet(TAB / "etf_options_minute.parquet", index=False)
        print("saved", TAB / "etf_options_minute.parquet", out.shape,
              out["date"].min(), out["date"].max(), out["code"].nunique())
    else:
        print("no rows")


if __name__ == "__main__":
    main()
