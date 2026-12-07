"""第五套数据：**中证1000 全成分股日线**（给 A 股股指增强的「点位斜率」用）。

  as —— 2449 只（时点成分并集）× 2020-01 ~ 2026-11
    来源 cs1000/out/as_panel.parquet（预生成）
    目标 y = log(后复权收盘价)
    协变量：rv20 / |日收益| / log成交额 / 换手率
    切分：train ≤2023-12-31 ｜ val = 2024-01-01~06-30（早停）｜ test = 2024-07-01~2026-11-18
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
PANEL = os.path.join(BASE, "cs1000", "out", "as_panel.parquet")
SPLITS = {"as": ("2023-12-31", "2024-01-01", "2024-06-30", "2024-07-01", "2026-11-18")}
TRAIN_END, VAL_LO, VAL_HI = SPLITS["as"][0], SPLITS["as"][1], SPLITS["as"][2]
HOLD_OUT = "__none__"

COVS = ["rv20", "absret", "log_amount", "turnover"]
SPEC = {"as": dict(y="y", log_y=False, covs=COVS,
                   cn=["20日波动", "|日收益|", "log成交额", "换手率"])}


def load_daily(verbose=False):
    df = pd.read_parquet(PANEL)
    df["date"] = pd.to_datetime(df["date"])
    df["prod"] = df["code"].astype(str)
    df = df.dropna(subset=COVS + ["y"]).reset_index(drop=True)
    if verbose:
        print(f"  [as] {len(df):,} 行 / {df['prod'].nunique()} 只 / "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}", flush=True)
    return df


def load_target(target, verbose=True):
    if target == "as":
        return load_daily(verbose=verbose)
    raise KeyError(target)


def zscore(df, target, ref_end=TRAIN_END):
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
    covs = [c for c in df.columns if c not in ("date", "prod", "code", "y")]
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
    d = load_target("as")
    print(d.head(2).to_string())
    print(d.groupby("prod").size().describe().to_string())
