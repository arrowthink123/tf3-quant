"""两种预测：
    A) 对数收益 -> RV20 -> TimesFM 直接预测波动（log RV）
    B) TimesFM 直接预测对数价格 -> 用 10/90 分位带宽反推波动
    python forecast_all.py [--step 15] [--start 2020-01-01]
"""
from __future__ import annotations
from pathlib import Path

import argparse
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tf3lib

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "volcheck" / "out"
CTX = 256
H = 20
CHUNK = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    P = pd.read_parquet(OUT / "panel.parquet")
    P["date"] = pd.to_datetime(P["date"])
    cal = sorted(P["date"].unique())
    origins = [d for d in cal if d >= pd.Timestamp(args.start)][::args.step]

    # 构造 jobs
    jobs = []
    for p, g in P.groupby("prod"):
        g = g.set_index("date").sort_index()
        rv = np.log(g["rv20"].clip(lower=0.5))
        lp = g["logp"]
        for d in origins:
            if d not in g.index:
                continue
            h_rv = rv.loc[:d].dropna()
            h_lp = lp.loc[:d].dropna()
            if len(h_rv) < 200 or len(h_lp) < CTX:
                continue
            jobs.append(dict(prod=p, date=d,
                             ctx_rv=h_rv.iloc[-CTX:].to_numpy(np.float32),
                             ctx_lp=h_lp.iloc[-CTX:].to_numpy(np.float32),
                             rv20=float(g.loc[d, "rv20"]),
                             ewma=float(g.loc[d, "ewma"]),
                             rv_last=float(g.loc[d, "rv20"]),
                             fwd=float(g.loc[d, "fwd"]) if np.isfinite(g.loc[d, "fwd"]) else np.nan))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"jobs {len(jobs):,} · prods {len(set(j['prod'] for j in jobs))}", flush=True)

    model = tf3lib.get_model()
    print("model loaded", flush=True)
    rows = []
    for s in range(0, len(jobs), CHUNK):
        part = jobs[s:s + CHUNK]
        # A: log RV
        pr, _, _ = tf3lib.predict(model, [j["ctx_rv"] for j in part], horizon=H)
        # B: log price + quantiles
        pp, lo, hi = tf3lib.predict(model, [j["ctx_lp"] for j in part], horizon=H)
        for j, a, b, l, h in zip(part, pr, pp, lo, hi):
            rv_hat = float(np.mean(np.exp(np.asarray(a, float))))
            if l is None:
                sig = np.nan
            else:
                l = np.asarray(l, float); h = np.asarray(h, float)
                steps = np.arange(1, H + 1)
                sig = float(np.mean((h - l) / (2 * 1.2816) * np.sqrt(252 / steps))) * 100
            rows.append(dict(date=j["date"], prod=j["prod"], rv_hat=rv_hat,
                             px_vol=sig, rv_last=j["rv_last"], ewma=j["ewma"],
                             fwd=j["fwd"]))
        if len(rows) >= 2000:
            f = OUT / "forecasts.parquet"
            old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
                ["date", "prod"], keep="last").to_parquet(f, index=False)
            rows.clear()
            print(f"  {s+len(part):,}/{len(jobs):,}  {time.time():.0f}", flush=True)
    if rows:
        f = OUT / "forecasts.parquet"
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
            ["date", "prod"], keep="last").to_parquet(f, index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
