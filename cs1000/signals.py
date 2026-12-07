"""TimesFM 3.0 截面打分：对每期成分股逐只预测 h 日后的价格，做截面排序。

用法（用 .venv 的 Python，需要 timesfm3 + torch）：
    .venv\\Scripts\\python.exe -m cs1000.signals --ctx 512 --h 20 --workers 4
    .venv\\Scripts\\python.exe -m cs1000.signals --workers 4 --from 2025-01-01

产出 cs1000/out/scores/<YYYY-MM-DD>.parquet：
    code, pred_lr（预测 h 日对数收益）, sigma（60日已实现日波动）,
    score（风险调整 pred_lr/(sigma*sqrt(h))）, z（截面标准分）, rank（0~1 分位）
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "hf_cache"))
BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
SC = OUT / "scores"
SC.mkdir(parents=True, exist_ok=True)

_G: dict = {}


def say(*a):
    print(*a, flush=True)


def init(ctx: int, h: int, limit: int = 0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import tf3lib as L
    _G["model"] = L.get_model(local=True)
    px = pd.read_parquet(OUT / "close_hfq.parquet")
    _G["pxf"] = px.ffill()
    _G["rebal"] = pd.read_parquet(OUT / "rebal.parquet")
    _G["ctx"], _G["h"], _G["limit"] = ctx, h, limit
    say(f"[pid {os.getpid()}] 就绪 面板 {px.shape}")


def score_one(datestr: str) -> dict:
    import tf3lib as L
    d = pd.Timestamp(datestr)
    pxf, rebal = _G["pxf"], _G["rebal"]
    ctx, h = _G["ctx"], _G["h"]
    codes_all = rebal.loc[rebal["date"] == d, "code"].tolist()
    if _G.get("limit"):
        codes_all = codes_all[:_G["limit"]]
    if not codes_all:
        return {"date": datestr, "n": 0, "err": "no universe"}
    sub = pxf.loc[pxf.index <= d, [c for c in codes_all if c in pxf.columns]].tail(ctx)
    codes, ctxs = [], []
    for c in sub.columns:
        s = sub[c].values.astype(float)
        if np.isnan(s).any() or s[-1] <= 0 or np.isnan(s[-1]):
            continue
        if np.any(s <= 0):
            continue
        codes.append(c)
        ctxs.append(np.log(s))
    if not ctxs:
        return {"date": datestr, "n": 0, "err": "no valid ctx"}
    say(f"  -> {datestr} {len(ctxs)} 只 开始")
    t0 = time.time()
    preds, _lo, _hi = L.predict(_G["model"], ctxs, horizon=h)
    dt = time.time() - t0
    pred_lr = np.array([p[-1] for p in preds]) - np.array([c[-1] for c in ctxs])
    sig = np.array([np.nanstd(np.diff(c[-61:])) for c in ctxs])
    med = np.nanmedian(sig)
    sig = np.where((sig > 1e-6) & np.isfinite(sig), sig, med)
    score = pred_lr / (sig * np.sqrt(h))
    z = (score - np.nanmean(score)) / (np.nanstd(score) + 1e-12)
    rank = pd.Series(score).rank(pct=True).values
    df = pd.DataFrame({"code": codes, "pred_lr": pred_lr, "sigma": sig,
                       "score": score, "z": z, "rank": rank})
    df["date"] = d
    df.to_parquet(SC / f"{d.strftime('%Y-%m-%d')}.parquet", index=False)
    say(f"  {datestr} {len(codes):4d} 只 {dt:6.1f}s ({dt/max(len(codes),1)*1000:.0f} ms/只) "
        f"pred_lr 均值 {pred_lr.mean()*100:+.2f}%")
    return {"date": datestr, "n": len(codes), "sec": round(dt, 1)}


def work(datestr: str) -> dict:
    try:
        return score_one(datestr)
    except Exception as e:                                       # noqa: BLE001
        return {"date": datestr, "err": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--from", dest="d0", default=None)
    ap.add_argument("--to", dest="d1", default=None)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="每期只算前 N 只（调试用）")
    a = ap.parse_args()

    rebal = pd.read_parquet(OUT / "rebal.parquet")
    dates = sorted(pd.Timestamp(x) for x in rebal["date"].unique())
    todo = [str(d.date()) for d in dates
            if (a.d0 is None or d >= pd.Timestamp(a.d0))
            and (a.d1 is None or d <= pd.Timestamp(a.d1))
            and (a.redo or not (SC / f"{d.date()}.parquet").exists())]
    cached = len(dates) - len(todo)
    say(f"待打分 {len(todo)} 期（ctx={a.ctx} h={a.h} workers={a.workers}），已缓存 {cached} 期")
    if not todo:
        raise SystemExit(0)

    if a.workers <= 1:
        init(a.ctx, a.h, a.limit)
        t0 = time.time()
        for d in todo:
            say(work(d))
        say(f"总计 {(time.time()-t0)/60:.1f} 分钟")
    else:
        import multiprocessing as mp
        with mp.Pool(a.workers, initializer=init, initargs=(a.ctx, a.h, a.limit)) as pool:
            for r in pool.imap_unordered(work, todo):
                say(r)
    say("done")
