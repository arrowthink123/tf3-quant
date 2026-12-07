"""第二轮微调的数据构建：目标换成「波动率 / 期限结构斜率」（价格已证伪）。

目标
  rv    : log(rv20)          —— 波动率（第一阶段唯一被证明显著可预测的东西）
  slope : ts_slope           —— 期限结构斜率（均值回复，DFA α≈0.40）

协变量（都用 ≤t 的信息，past-only 通道）
  rv    : log rv60 / |日收益| / ATM IV / 期限结构斜率 / log(OI)
  slope : rv20 / ATM IV / 25Δ skew / IV 分位 / log(OI)

切分：train ≤ 2024-12-31 ｜ val 2025 ｜ test ≥ 2026-01-01 ｜ SR 全程留出
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
PRODUCTS = ["CU", "RU", "CF", "AU", "MA", "TA", "RM", "ZC", "AL", "ZN", "SC",
            "OI", "PK", "RB", "AG", "SI", "SR"]
HOLD_OUT = "SR"
TRAIN_END = "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
TEST_LO = "2026-01-01"

SPEC = {
    "rv": dict(y="rv20", log_y=True,
               covs=["rv60", "absret", "iv_atm_1", "ts_slope", "log_oi"],
               cn=["RV60", "|日收益|", "ATM IV", "期限结构斜率", "log 持仓量"]),
    "slope": dict(y="ts_slope", log_y=False,
                  covs=["rv20", "iv_atm_1", "skew25_1", "iv_atm_pct252", "log_oi"],
                  cn=["RV20", "ATM IV", "25Δ skew", "IV 分位", "log 持仓量"]),
}


def _p2(df):
    df = df.copy()
    df["_p2"] = df["prod"].astype(str).str.upper()
    return df


def load_target(target):
    """返回 DataFrame[date, prod, <covs...>, y]。协变量严格只有 SPEC 里那几个（不重复、不含目标本身）。"""
    spec = SPEC[target]
    v = pd.read_parquet(os.path.join(BASE, "db/tables/vrp_daily.parquet"))
    v["date"] = pd.to_datetime(v["date"])
    v = _p2(v)

    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc = _p2(mc)
    ret = mc.pivot_table(index="date", columns="_p2", values="ret", aggfunc="last")
    oi = mc.pivot_table(index="date", columns="_p2", values="oi", aggfunc="last")

    frames = []
    for p in PRODUCTS:
        g = v[v["_p2"] == p].set_index("date").sort_index()
        if not len(g) or spec["y"] not in g.columns:
            continue
        idx = g.index
        helpers = {
            "absret": (ret[p].reindex(idx).abs() if p in ret.columns else pd.Series(np.nan, index=idx)),
            "log_oi": (np.log1p(oi[p].reindex(idx)) if p in oi.columns else pd.Series(np.nan, index=idx)),
        }
        d = pd.DataFrame(index=idx)
        for c in spec["covs"]:
            if c in helpers:
                d[c] = helpers[c]
            elif c in g.columns:
                d[c] = g[c]
            else:
                d[c] = np.nan
        d["_y"] = g[spec["y"]]
        d["prod"] = p
        d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=spec["covs"] + ["_y"])
        if spec["log_y"]:
            d = d[d["_y"] > 1e-8]
        frames.append(d.reset_index()[["date", "prod"] + spec["covs"] + ["_y"]])

    out = pd.concat(frames, ignore_index=True)
    y = out["_y"].to_numpy(float)
    out["y"] = np.log(y) if spec["log_y"] else y
    out = out.drop(columns=["_y"])
    out = out[np.isfinite(out["y"])].reset_index(drop=True)
    lo, hi = np.percentile(out["y"], [0.5, 99.5])
    out = out[(out["y"] > lo) & (out["y"] < hi)].reset_index(drop=True)
    return out.sort_values(["prod", "date"]).reset_index(drop=True)


def zscore(df, target, ref_end=TRAIN_END):
    covs = SPEC[target]["covs"]
    df = df.copy()
    out = []
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").copy()
        tr = g[g.date <= ref_end]
        mu = tr[covs].mean()
        sd = tr[covs].std().replace(0, 1.0)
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
    for t in SPEC:
        df = load_target(t)
        df = zscore(df, t)
        print("==", t, df.shape, "covs", SPEC[t]["covs"])
        print(df.groupby("prod").agg(n=("y", "size"), d0=("date", "min"), d1=("date", "max")).head(4))
        for nm, lo, hi in [("train", None, TRAIN_END), ("val", VAL_LO, VAL_HI), ("test", TEST_LO, None)]:
            X, C, Y, M = windows(df, 512, 32, 4, lo, hi)
            print(f"  {nm:5s} N={len(X)}")
