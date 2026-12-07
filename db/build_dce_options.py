"""把 db/raw/dce_options 的逐合约历史合成日频表。"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "db" / "raw" / "dce_options"
TAB = ROOT / "db" / "tables"
pat = re.compile(r"^([a-z]+)(\d{4})([CP])(\d+)$")
rows = []
for p in sorted(RAW.glob("*.parquet")):
    m = pat.match(p.stem)
    if not m:
        continue
    prod, ym, cp, k = m.groups()
    d = pd.read_parquet(p)
    d["prod"], d["yyyymm"], d["cp"], d["strike"] = prod, f"20{ym}", cp, float(k)
    rows.append(d)
if rows:
    out = pd.concat(rows, ignore_index=True)
    out["oi"] = float("nan")
    out["source"] = "sina_dce"
    out = out[["date", "prod", "yyyymm", "contract", "cp", "strike",
               "open", "high", "low", "close", "volume", "oi", "source"]]
    out = out.sort_values(["date", "prod", "contract"]).reset_index(drop=True)
    out.to_parquet(TAB / "dce_options_daily.parquet", index=False)
    print("saved", out.shape, out.date.min(), out.date.max(), out["prod"].nunique())
    print(out.groupby("prod").agg(n=("contract", "size"), contracts=("contract", "nunique"),
                                   start=("date", "min"), end=("date", "max")).to_string())
