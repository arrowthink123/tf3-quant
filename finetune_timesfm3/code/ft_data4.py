"""第四套数据：**价格路径**（给海龟 CTA 的「预测点位斜率」用）。

和 ft_data3 的两套目标（rv15 / rvD）并列，这里是：

  px —— 日频全品种（86 个）
    来源 db/tables/main_close.parquet（adj_close / oi）
    目标 y = log(adj_close)（原始点位，不做差分）
    协变量（都只用 t 及以前）：rv20 / |日收益| / log 持仓
    切分：train ≤2025-12-31 ｜ val = 2026-01-01~06-30 ｜ test = 2026-07-01~10-31
    留出品种：SR

为什么用 log 价格而不是收益：
    模型是「预测序列本身」的架构；喂 log 价格，它输出的中位数路径就是**点位预测**，
    斜率 = (预测第 h 步点位 − 当前点位) / h，正好是海龟开仓/加仓要的方向信号。
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
SPLITS = {
    "px": ("2025-12-31", "2026-01-01", "2026-06-30", "2026-07-01", "2026-10-31"),
}
TRAIN_END, VAL_LO, VAL_HI = SPLITS["px"][0], SPLITS["px"][1], SPLITS["px"][2]
HOLD_OUT = "SR"

COVS = ["rv20", "absret", "log_oi"]
SPEC = {
    "px": dict(y="y", log_y=False, covs=COVS,
               cn=["20日波动", "|日收益|", "log持仓"]),
}


def load_daily(verbose=False):
    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    out = []
    for p, g in mc.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        px = g["adj_close"].astype(float)
        ret = np.log(px).diff()
        out.append(pd.DataFrame({
            "date": g["date"], "prod": p,
            "rv20": ret.rolling(20, min_periods=20).std(),
            "absret": ret.abs(),
            "log_oi": np.log1p(g["oi"].astype(float)),
            "y": np.log(px.where(px > 0)),
        }))
    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=COVS + ["y"]).reset_index(drop=True)
    if verbose:
        print(f"  [px] {len(df):,} 行 / {df['prod'].nunique()} 品种 / "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}", flush=True)
    return df


def load_target(target, verbose=True):
    if target == "px":
        return load_daily(verbose=verbose)
    raise KeyError(target)


def zscore(df, target, ref_end=TRAIN_END):
    """协变量按品种用训练期均值/标准差标准化；目标 y（log 价格）不动。"""
    covs = SPEC[target]["covs"]
    out = []
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").copy()
        tr = g[g["date"] <= pd.Timestamp(ref_end)]
        mu, sd = tr[covs].mean(), tr[covs].std().replace(0, 1.0)
        g[covs] = ((g[covs] - mu) / sd).clip(-10, 10)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def windows(df, ctx, hor, stride, lo=None, hi=None, per_prod=None, seed=0):
    covs = [c for c in df.columns if c not in ("date", "prod", "y")]
    X, C, Y, meta = [], [], [], []
    rng = np.random.default_rng(seed)
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        y = g["y"].to_numpy(np.float64)
        c = g[covs].to_numpy(np.float64).T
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
            if y[i - ctx + 1:i + 1].std() < 1e-6:
                continue
            X.append(y[i - ctx + 1:i + 1])
            C.append(c[:, i - ctx + 1:i + 1])
            Y.append(y[i + 1:i + 1 + hor])
            meta.append((p, pd.Timestamp(dates[i])))
    return (np.asarray(X, np.float32), np.asarray(C, np.float32),
            np.asarray(Y, np.float32), pd.DataFrame(meta, columns=["prod", "date"]))


if __name__ == "__main__":
    d = load_target("px")
    print(d.head(2).to_string())
    print(d.groupby("prod").size().describe().to_string())
