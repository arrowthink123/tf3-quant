"""TimesFM 3.0 波动率预测（周频起点，h=20）。

预测目标：RV20（年化 %）。每周五用过去 256 个交易日做上下文，预测未来 20 个交易日，
取均值作为「未来一个月的预期波动率」。

    python forecast.py            # 断点续跑，缓存 out/fc.parquet
    python forecast.py --limit 40 # 调试：只跑前 40 个 (date, prod)

输出：out/fc.parquet  date, prod, rv_hat, rv_hat5, rv_last, n_ctx
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "D:/tf3")
import data
import tf3lib

OUT = data.OUT
CTX = 256
H = 20
CHUNK = 8


def rebalance_dates(daily_index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """每 5 个交易日一个起点（与策略库日历对齐），从 2021-01 起。"""
    idx = [d for d in daily_index if d >= pd.Timestamp("2021-01-01")]
    return idx[::5]


def build_jobs(st: pd.DataFrame, dates: list[pd.Timestamp], prods=None) -> list[tuple]:
    rv = data.rv_wide(st)
    jobs = []
    for p in rv.columns:
        if prods and p not in prods:
            continue
        s = rv[p].dropna()
        if len(s) < 200:
            continue
        s = s.clip(1.0, 250.0)
        for d in dates:
            if d not in s.index:
                continue
            hist = s.loc[:d]
            if len(hist) < 150:
                continue
            ctx = hist.iloc[-CTX:].to_numpy(np.float32)
            jobs.append((d, p, ctx))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--prods", nargs="+", default=None)
    args = ap.parse_args()

    t0 = time.time()
    P, caps, R, _ = data.load_pnl()
    st = data.load_state()
    start = pd.Timestamp(args.start)
    if start < P.index.min():
        base = sorted(pd.to_datetime(st["date"].unique()))
    else:
        base = list(P.index)
    dates = [d for d in base if d >= start][::5]
    jobs = build_jobs(st, dates, args.prods)
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"jobs {len(jobs):,} · dates {len(dates)} · prods {st['prod'].nunique()}")

    cache = OUT / f"fc_h{args.h}.parquet"
    done = pd.DataFrame(columns=["date", "prod", "rv_hat", "rv_hat5", "rv_last", "n_ctx"])
    if cache.exists():
        done = pd.read_parquet(cache)
        done["date"] = pd.to_datetime(done["date"])
        have = set(zip(done["date"], done["prod"]))
        jobs = [j for j in jobs if (j[0], j[1]) not in have]
        print(f"已完成 {len(have):,}，待跑 {len(jobs):,}")

    if not jobs:
        print("全部已缓存")
        return

    model = tf3lib.get_model()
    print(f"模型加载 {time.time()-t0:.0f}s", flush=True)
    rows = []
    for s in range(0, len(jobs), CHUNK):
        part = jobs[s:s + CHUNK]
        preds, _, _ = tf3lib.predict(model, [j[2] for j in part], horizon=args.h)
        for (d, p, ctx), pr in zip(part, preds):
            pr = np.asarray(pr, dtype=float)
            rows.append(dict(date=d, prod=p, rv_hat=float(np.mean(pr[:args.h])),
                             rv_hat5=float(np.mean(pr[:5])),
                             rv_last=float(ctx[-1]), n_ctx=len(ctx)))
        if len(rows) >= 400:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_parquet(cache, index=False)
            rows.clear()
            print(f"  {s+len(part):,}/{len(jobs):,}  {time.time()-t0:.0f}s", flush=True)
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_parquet(cache, index=False)
    done = done.drop_duplicates(["date", "prod"], keep="last")
    done.to_parquet(cache, index=False)
    print(f"完成 {len(done):,} 行 -> {cache}  用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
