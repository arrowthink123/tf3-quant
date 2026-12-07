"""TimesFM + 协变量（past-only）：18 个有多品种期权的品种。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tf3lib

OUT = Path(__file__).resolve().parents[1] / "enh" / "out"
VL = Path(__file__).resolve().parents[1] / "volcheck" / "out"
CTX, H, CHUNK = 256, 20, 8
PRODS = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
         "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]
MAP = {"MO": "MO", "IO": "IO", "HO": "HO", "CU": "cu", "AL": "al", "ZN": "zn",
       "AU": "au", "AG": "ag", "RB": "rb", "SC": "sc", "MA": "MA", "TA": "TA",
       "SA": "SA", "CF": "CF", "SR": "SR", "RM": "RM", "PK": "PK", "OI": "OI"}


def main():
    P = pd.read_parquet(OUT / "panel2.parquet")
    P["date"] = pd.to_datetime(P["date"])
    O = pd.read_parquet(VL / "forecasts.parquet")[["date", "prod"]]
    O["date"] = pd.to_datetime(O["date"])
    jobs = []
    for code in PRODS:
        p = MAP[code]
        g = P[P["prod"] == p].set_index("date").sort_index()
        if g.empty:
            continue
        od = [d for d in O.loc[O["prod"] == p, "date"] if d in g.index]
        for d in od:
            h = g.loc[:d].tail(CTX)
            if len(h) < CTX:
                continue
            lrv = np.log(h["rv20"].clip(lower=0.5)).to_numpy(np.float32)
            cov = h[["ret", "rv5", "vol_z", "oi_chg", "iv", "ts", "skew"]].astype(float).copy()
            cov["ret"] = cov["ret"].abs() * np.sqrt(252) * 100
            cov = cov.fillna(cov.median())
            z = ((cov - cov.mean()) / cov.std().replace(0, 1)).to_numpy(np.float32).T
            jobs.append((d, code, lrv, z))
    print(f"jobs {len(jobs):,}", flush=True)
    model = tf3lib.get_model()
    print("loaded", flush=True)
    rows = []
    for s in range(0, len(jobs), CHUNK):
        part = jobs[s:s + CHUNK]
        preds, _, _ = tf3lib.predict(model, [j[2] for j in part], po=[j[3] for j in part],
                                     horizon=H)
        for (d, code, _, _), pr in zip(part, preds):
            rows.append(dict(date=d, prod=code,
                             rv_cov=float(np.mean(np.exp(np.asarray(pr, float))))))
        if len(rows) >= 1000:
            f = OUT / "cov_fc.parquet"
            old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
                ["date", "prod"], keep="last").to_parquet(f, index=False)
            rows.clear()
            print(f"  {s+len(part):,}/{len(jobs):,} {time.time():.0f}", flush=True)
    if rows:
        f = OUT / "cov_fc.parquet"
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
            ["date", "prod"], keep="last").to_parquet(f, index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
