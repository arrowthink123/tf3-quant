"""第七套数据：期货 15 分钟「全合约」版（2026-12-07 数据补齐之后）。

和 ft_data3.rv15 的区别
    ft_data3: 同一 (品种, 时刻) **只留最活跃的一个合约** → 64 个品种 / 8.95 万行
    ft_data7: **保留每条合约序列**（只要该合约 ≥60 个交易日、日均 ≥8 根）→ 300 条序列 / 39.3 万行
              （训练窗：stride4 7.8 万、stride2 15.6 万、stride1 31.1 万）

目标与协变量与 ft_data3.rv15 **完全一致**（便于和 12-02 那轮对比）
    y      = log(过去 16 根 = 4 小时的已实现波动)
    协变量 = rv64 / |收益| / 相对成交量 / 持仓变化 / 振幅（5 个）
    切分   = train ≤2026-10-31 ｜ val 2026-11-01~11-15 ｜ test 2026-11-16~2026-12-06
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
SPLITS = {"rv15x": ("2026-10-31", "2026-11-01", "2026-11-15", "2026-11-16", "2026-12-06")}
TRAIN_END, VAL_LO, VAL_HI, TEST_LO, TEST_HI = SPLITS["rv15x"]
HOLD_OUT = "__none__"
INTRA_COVS = ["rv64", "absret", "relvol", "doi", "rng"]
SPEC = {"rv15x": dict(y="y", log_y=True, covs=INTRA_COVS,
                      cn=["4小时波动(慢)", "|收益|", "相对成交量", "持仓变化率", "振幅"])}


def load_intraday(min_days=60, min_bpd=8, verbose=False):
    d = pd.read_parquet(os.path.join(BASE, "db/tables/futures_15m.parquet"))
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["day"] = d["datetime"].dt.normalize()
    d["volume"] = d["volume"].fillna(0)
    d = d.drop_duplicates(["symbol", "datetime"]).sort_values(["prod", "symbol", "datetime"])
    g = d.groupby(["prod", "symbol"]).agg(bars=("datetime", "size"), days=("day", "nunique"))
    bpd = g["bars"] / g["days"]
    keep = g.index[(g["days"] >= min_days) & (bpd >= min_bpd)]
    d = d.set_index(["prod", "symbol"]).loc[keep].reset_index()
    out = []
    for (p, s), gg in d.groupby(["prod", "symbol"]):
        gg = gg.sort_values("datetime").reset_index(drop=True)
        close = gg["close"].astype(float)
        ret = np.log(close.where(close > 0)).diff()
        rv = ret.rolling(16, min_periods=16).std()
        rv64 = ret.rolling(64, min_periods=32).std()
        vol = np.log1p(gg["volume"].astype(float))
        relvol = vol - vol.rolling(64, min_periods=16).mean()
        oi = gg["oi"].astype(float)
        doi = oi.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.2, 0.2)
        rng = (gg["high"].astype(float) - gg["low"].astype(float)) / close
        out.append(pd.DataFrame({
            "date": gg["datetime"], "prod": f"{p}", "symbol": s,
            "rv64": rv64, "absret": ret.abs(), "relvol": relvol, "doi": doi, "rng": rng,
            "y": np.log(rv.where(rv > 0)),
        }))
    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=INTRA_COVS + ["y"]).reset_index(drop=True)
    df["prod"] = df["prod"] + "|" + df["symbol"].astype(str)      # 让「一条合约」= 一个序列
    if verbose:
        print(f"  [rv15x] {len(df):,} 行 / {df['prod'].nunique()} 条合约序列 / "
              f"{df['date'].min()} ~ {df['date'].max()}", flush=True)
    return df


def load_target(target, verbose=True):
    if target == "rv15x":
        return load_intraday(verbose=verbose)
    raise KeyError(target)


def zscore(df, target, ref_end=TRAIN_END):
    covs = SPEC[target]["covs"]
    gmu, gsd = df[covs].mean(), df[covs].std().replace(0, 1.0)
    out = []
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").copy()
        tr = g[g["date"] <= pd.Timestamp(ref_end)]
        mu, sd = tr[covs].mean(), tr[covs].std().replace(0, 1.0)
        mu, sd = mu.fillna(gmu), sd.fillna(gsd)
        g[covs] = ((g[covs] - mu) / sd).clip(-10, 10)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def windows(df, ctx, hor, stride, lo=None, hi=None, per_prod=None, seed=0):
    covs = [c for c in df.columns if c not in ("date", "prod", "symbol", "y")]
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
        if per_prod and len(starts) > per_prod:
            starts = list(rng.choice(starts, per_prod, replace=False))
        for i in sorted(starts):
            if y[i - ctx + 1:i + 1].std() < 1e-9:
                continue
            X.append(y[i - ctx + 1:i + 1])
            C.append(c[:, i - ctx + 1:i + 1])
            Y.append(y[i + 1:i + 1 + hor])
            meta.append((p, pd.Timestamp(dates[i])))
    return (np.asarray(X, np.float32), np.asarray(C, np.float32),
            np.asarray(Y, np.float32), pd.DataFrame(meta, columns=["prod", "date"]))


if __name__ == "__main__":
    d = load_target("rv15x", verbose=True)
    print(d.head(2).to_string())
