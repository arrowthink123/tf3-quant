"""TimesFM 3.0 小规模微调（CPU · 多协变量模式）—— 数据与窗口构建。

数据全部来自本机 db（不下载）：
  db/tables/main_close.parquet   → 目标：对数收盘价（IF + 7 个商品）
  db/tables/vrp_daily.parquet    → 5 个协变量：ATM IV、25Δ skew、RV20、期限结构斜率、IV 分位

时间切分（严格按日期，不打乱）：
  train : 窗口结束日 <= 2024-12-31
  val   : 2025-01-01 ~ 2025-12-31
  test  : >= 2026-01-01（训练全程没碰过）
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
# 有期权数据的品种（vrp_daily 里 iv_atm_1 / ts_slope 覆盖 >800 天）；SR 留作「没见过的品种」测试
PRODUCTS = ["CU", "RU", "CF", "AU", "MA", "TA", "RM", "ZC", "AL", "ZN", "SC",
            "OI", "PK", "RB", "AG", "SI", "SR"]
HOLD_OUT = "SR"
COVS = ["iv_atm_1", "skew25_1", "rv20", "ts_slope", "iv_atm_pct252"]
COV_NAME_CN = ["ATM IV", "25Δ skew", "RV20", "期限结构斜率", "IV 历史分位"]

TRAIN_END = "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
TEST_LO = "2026-01-01"


def _norm_prod(df):
    df = df.copy()
    df["_p2"] = df["prod"].astype(str).str.upper()
    return df


def load_panel(products=PRODUCTS):
    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc = _norm_prod(mc)
    px = (mc[mc["_p2"].isin(products)]
          .pivot_table(index="date", columns="_p2", values="price", aggfunc="last"))

    vrp = pd.read_parquet(os.path.join(BASE, "db/tables/vrp_daily.parquet"))
    vrp["date"] = pd.to_datetime(vrp["date"])
    vrp = _norm_prod(vrp)

    frames = []
    for p in products:
        if p not in px.columns:
            continue
        y = px[p].dropna()
        y = y[y > 0]
        v = vrp[vrp["_p2"] == p].set_index("date")
        d = pd.DataFrame({"y": np.log(y)})
        for c in COVS:
            d[c] = v[c].reindex(d.index) if c in v.columns else np.nan
        d["prod"] = p
        d = d.dropna()
        frames.append(d.reset_index().rename(columns={"index": "date"}))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["prod", "date"]).reset_index(drop=True)


def zscore_covs(df, ref_end=TRAIN_END):
    """协变量按「训练期」统计量标准化（只用训练期数据，测试期沿用同一套均值/方差）。"""
    df = df.copy()
    stats = {}
    for p, g in df.groupby("prod"):
        tr = g[g.date <= ref_end]
        mu = tr[COVS].mean()
        sd = tr[COVS].std().replace(0, 1.0)
        stats[p] = (mu.to_dict(), sd.to_dict())
        idx = g.index
        df.loc[idx, COVS] = (g[COVS] - mu) / sd
    return df.dropna(subset=COVS), stats


def make_windows(df, ctx, hor, stride, lo=None, hi=None, per_prod=None, seed=0):
    """按品种滑窗：X (N, ctx) 目标、C (N, k, ctx) 协变量、Y (N, hor) 未来。"""
    X, C, Y, meta = [], [], [], []
    rng = np.random.default_rng(seed)
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        y = g["y"].to_numpy(np.float64)
        c = g[COVS].to_numpy(np.float64).T          # (k, T)
        dates = g["date"].to_numpy()
        starts = []
        for i in range(ctx - 1, len(y) - hor, stride):
            d = pd.Timestamp(dates[i])
            if lo is not None and d < pd.Timestamp(lo):
                continue
            if hi is not None and d > pd.Timestamp(hi):
                continue
            starts.append(i)
        if per_prod is not None and len(starts) > per_prod:
            starts = list(rng.choice(starts, per_prod, replace=False))
        for i in sorted(starts):
            X.append(y[i - ctx + 1:i + 1])
            C.append(c[:, i - ctx + 1:i + 1])
            Y.append(y[i + 1:i + 1 + hor])
            meta.append((p, pd.Timestamp(dates[i])))
    if not X:
        return (np.zeros((0, ctx)), np.zeros((0, len(COVS), ctx)),
                np.zeros((0, hor)), pd.DataFrame(columns=["prod", "date"]))
    return (np.asarray(X, np.float32), np.asarray(C, np.float32),
            np.asarray(Y, np.float32), pd.DataFrame(meta, columns=["prod", "date"]))


if __name__ == "__main__":
    df = load_panel()
    df, st = zscore_covs(df)
    print(df.groupby("prod").agg(n=("y", "size"), d0=("date", "min"), d1=("date", "max")))
    for name, lo, hi in [("train", None, TRAIN_END), ("val", VAL_LO, VAL_HI), ("test", TEST_LO, None)]:
        X, C, Y, M = make_windows(df, 512, 32, 8, lo, hi)
        print(f"{name:5s} windows={len(X)} ctx={X.shape[1]} cov={C.shape[1]} hor={Y.shape[1]}")
