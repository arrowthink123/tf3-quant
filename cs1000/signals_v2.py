"""预测口径 v2：输入变换（对数价格 / 对数收益 / 波动标准化对数收益）+ 排序指标。

三种输入变换（都是单变量序列，送进 TimesFM 3.0，h=20）
    logprice : ctx = ln P_t                                  （当前做法）
    logret   : ctx = ln P_t − ln P_{t−1}                     （对数收益）
    zret     : ctx = (ln P_t − ln P_{t−1}) / σ_roll          （波动标准化，用 ctx 内的 σ）

「恢复回来」= 把模型输出换回 **20 日累计对数收益**：
    logprice : pred_lr = path[-1] − ctx[-1]
    logret   : pred_lr = Σ path
    zret     : pred_lr = Σ path × σ

同时保存可用于排序的派生量（都在 20 日收益空间）：
    slope20 : 预测的「累计收益路径」做 OLS 的斜率 × 20（趋势强度）
    curv    : pred_lr − slope20（末段加速/减速）
    mono    : 预测路径中与总方向一致的比例（单调性 0~1）
    iw      : 20 日累计收益的 80% 预测区间宽度（不确定性）
    sigma   : 过去 60 日已实现日波动（风险调整用）

用法（必须用 .venv）
    .venv\\Scripts\\python.exe -m cs1000.signals_v2 --transform zret --periods 24 --sample 300
    .venv\\Scripts\\python.exe -m cs1000.signals_v2 --transform logret --start 2024-11-01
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
BASE2 = OUT / "scores_v2"

_G: dict = {}


def say(*a):
    print(*a, flush=True)


def init(ctx: int, h: int):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import tf3lib as L
    _G["model"] = L.get_model(local=True)
    _G["pxf"] = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    _G["rebal"] = pd.read_parquet(OUT / "rebal.parquet")
    idx = pd.read_parquet(OUT / "index_daily.parquet")["close"]
    _G["idx_lp"] = np.log(idx.reindex(_G["pxf"].index).ffill())
    _G["ctx"], _G["h"] = ctx, h
    say(f"[pid {os.getpid()}] 就绪")


def _ret_path(P: np.ndarray, transform: str, sig: np.ndarray) -> np.ndarray:
    """把模型输出整理成"20 日累计对数收益路径"（相对最后一个观测）。"""
    if transform in ("logprice", "relprice"):
        return P - P[:, :1]                 # 价格路径的增量（= 累计收益路径，差值抵消起点）
    c = np.cumsum(P, axis=1)
    return c if transform == "logret" else c * sig[:, None]


def score_one(datestr: str, transform: str) -> dict:
    import tf3lib as L
    d = pd.Timestamp(datestr)
    pxf, rebal = _G["pxf"], _G["rebal"]
    ctx_n, h = _G["ctx"], _G["h"]
    codes_all = rebal.loc[rebal["date"] == d, "code"].tolist()
    if _G.get("sample"):
        codes_all = codes_all[::max(1, int(round(len(codes_all) / _G["sample"])))]
    sub = pxf.loc[pxf.index <= d, [c for c in codes_all if c in pxf.columns]].tail(ctx_n + 1)
    if len(sub) < ctx_n + 1:
        return {"date": datestr, "err": "ctx too short"}

    codes, ctxs, sig = [], [], []
    for c in sub.columns:
        s = sub[c].values.astype(float)
        if np.isnan(s).any() or np.any(s <= 0):
            continue
        lp = np.log(s)
        r = np.diff(lp)
        sd = float(np.nanstd(r))
        if not np.isfinite(sd) or sd <= 1e-8:
            continue
        if transform == "logprice":
            x = lp[-ctx_n:]
        elif transform == "relprice":
            lpi = _G["idx_lp"].values[-len(lp):]
            if np.isnan(lpi).any():
                continue
            x = (lp - lpi)[-ctx_n:]
        elif transform == "logret":
            x = r[-ctx_n:]
        elif transform == "zret":
            x = r[-ctx_n:] / sd
        else:
            raise SystemExit(transform)
        codes.append(c)
        ctxs.append(x)
        sig.append(sd)
    if not ctxs:
        return {"date": datestr, "err": "no valid ctx"}

    t0 = time.time()
    preds, los, his = L.predict(_G["model"], ctxs, horizon=h)
    dt = time.time() - t0
    P = np.array([np.asarray(p, float) for p in preds])
    sig = np.array(sig)
    R = _ret_path(P, transform, sig)            # 20 日累计对数收益路径
    hh = R.shape[1]
    t = np.arange(1, hh + 1)
    tc = t - t.mean()
    slope20 = (R * tc).sum(axis=1) / (tc ** 2).sum() * hh    # 斜率 × 20 日
    pred_lr = R[:, -1]
    step = np.diff(np.c_[np.zeros(len(R)), R], axis=1)
    mono = (np.sign(step) == np.sign(pred_lr)[:, None]).mean(axis=1)

    if los[0] is not None:
        LO = np.array([np.asarray(x, float) for x in los])
        HI = np.array([np.asarray(x, float) for x in his])
        if transform in ("logprice", "relprice"):
            iw = (HI[:, -1] - LO[:, -1]) - 0.0
        else:
            sc = 1.0 if transform == "logret" else sig
            iw = (HI.sum(axis=1) - LO.sum(axis=1)) * sc
    else:
        iw = np.full(len(R), np.nan)

    df = pd.DataFrame({"code": codes, "pred_lr": pred_lr, "slope20": slope20,
                       "curv": pred_lr - slope20, "mono": mono,
                       "iw": iw, "sigma": sig})
    df["date"] = d
    outdir = BASE2 / transform
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(outdir / f"{d.strftime('%Y-%m-%d')}.parquet", index=False)
    say(f"  {datestr} {len(codes):4d} 只 {dt:6.1f}s ({dt/max(len(codes),1)*1000:.0f} ms/只) "
        f"pred_lr 均值 {pred_lr.mean()*100:+.2f}% iw 中位 {np.nanmedian(iw)*100:.2f}%")
    return {"date": datestr, "n": len(codes), "sec": round(dt, 1)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--transform", default="logret",
                    choices=["logprice", "logret", "zret", "relprice"])
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--periods", type=int, default=0, help="只跑最近 N 期")
    ap.add_argument("--start", default=None)
    ap.add_argument("--sample", type=int, default=0, help="每期抽 N 只（0=全量）")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    rebal = pd.read_parquet(OUT / "rebal.parquet")
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    if a.start:
        dates = [d for d in dates if d >= pd.Timestamp(a.start)]
    if a.periods:
        dates = dates[-a.periods:]
    outdir = BASE2 / a.transform
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [d for d in dates
            if a.redo or not (outdir / f"{d.date()}.parquet").exists()]
    say(f"[{a.transform}] 待跑 {len(todo)} 期（ctx={a.ctx} h={a.h} sample={a.sample or '全量'}）")
    init(a.ctx, a.h)
    _G["sample"] = a.sample
    t0 = time.time()
    for d in todo:
        try:
            say(score_one(str(d.date()), a.transform))
        except Exception as e:                     # noqa: BLE001
            say(f"  [err] {d.date()} {type(e).__name__}: {e}")
    say(f"总计 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
