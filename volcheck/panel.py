"""构建对数收益 / 已实现波动 / EWMA 面板（全品种）。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parents[1] / "db"
OUT = Path(__file__).resolve().parents[1] / "volcheck" / "out"
OUT.mkdir(parents=True, exist_ok=True)
ANN = np.sqrt(252.0)


def main():
    M = pd.read_parquet(DB / "tables" / "main_adj.parquet",
                        columns=["date", "prod", "price", "adj_close", "oi"])
    M["date"] = pd.to_datetime(M["date"])
    M = M.sort_values(["prod", "date"])
    rows = []
    for p, g in M.groupby("prod"):
        g = g.dropna(subset=["adj_close"]).set_index("date")
        if len(g) < 1200:
            continue
        px = g["adj_close"]
        r = np.log(px).diff()
        rv20 = r.rolling(20, min_periods=12).std() * ANN * 100
        rv5 = r.rolling(5, min_periods=4).std() * ANN * 100
        ew = np.sqrt((r.pow(2).ewm(alpha=0.06, adjust=False).mean()) * 252) * 100
        fwd = r.iloc[::-1].rolling(20, min_periods=15).std().iloc[::-1].shift(-1) * ANN * 100
        d = pd.DataFrame({"date": g.index, "prod": p, "close": px.values,
                          "logp": np.log(px).values, "ret": r.values,
                          "rv5": rv5.values, "rv20": rv20.values,
                          "ewma": ew.values, "fwd": fwd.values,
                          "oi": g["oi"].values})
        med = d["rv20"].median()
        if not (3 <= med <= 100) or d["date"].max() < pd.Timestamp("2026-09-01"):
            continue
        rows.append(d)
    P = pd.concat(rows, ignore_index=True).sort_values(["prod", "date"])
    P.to_parquet(OUT / "panel.parquet", index=False)
    print(f"品种 {P['prod'].nunique()} · 行 {len(P):,} · {P.date.min().date()} ~ {P.date.max().date()}")
    print(P.groupby("prod").agg(n=("date", "size"), rv=("rv20", "median"),
                                d1=("date", "max")).round(1).to_string())


if __name__ == "__main__":
    main()
