"""第三轮数据：把训练数据量拉到现有最大。

两套数据（同一套接口，供 ft_lora_train.py --data ft_data3 使用）：

  rv15 —— 15 分钟频（现有最大的日内数据）
    来源 db/tables/futures_15m.parquet（88 品种 / 628,476 行）
    处理：同一品种同一时刻取成交量最大的合约（去重后 128,835 根）、
          保留「≥60 个交易日 且 ≥8 根/日」的品种（58 个 / 92,975 根）
    目标：log(未来波动) —— y = log(过去 16 根 = 4 小时的已实现波动)
    协变量（都只用 t 及以前）：rv64 / |收益| / 相对成交量 / 持仓变化 / 振幅

  rvD —— 日频全品种（把品种从 17 扩到 87）
    来源 db/tables/main_close.parquet（87 品种 / 2005~2026）
    目标：log(rv20)
    协变量：rv60 / |日收益| / log(持仓)

切分（15m 数据只有 2026 年，只能这样切）：
  train ≤ 2026-09-30 ｜ val = 2026-10 ｜ test ≥ 2026-11-01
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
# 切分点：(train_end, val_lo, val_hi, test_lo, test_hi)
SPLITS = {
    "rv15": ("2026-09-30", "2026-10-01", "2026-10-31", "2026-11-01", "2026-11-30"),
    "rvD": ("2025-12-31", "2026-01-01", "2026-06-30", "2026-07-01", "2026-10-31"),
}
TRAIN_END = SPLITS["rv15"][0]
VAL_LO, VAL_HI = SPLITS["rv15"][1], SPLITS["rv15"][2]
TEST_LO, TEST_HI = SPLITS["rv15"][3], SPLITS["rv15"][4]
HOLD_OUT = "SR"

INTRA_COVS = ["rv64", "absret", "relvol", "doi", "rng"]
DAILY_COVS = ["rv60", "absret", "log_oi"]

SPEC = {
    "rv15": dict(y="y", log_y=True, covs=INTRA_COVS,
                 cn=["4小时波动(慢)", "|收益|", "相对成交量", "持仓变化率", "振幅"]),
    "rvD": dict(y="y", log_y=True, covs=DAILY_COVS,
                cn=["RV60", "|日收益|", "log持仓"]),
}


def _dedup_intraday():
    d = pd.read_parquet(os.path.join(BASE, "db/tables/futures_15m.parquet"))
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["volume"] = d["volume"].fillna(0)
    d = d.sort_values(["prod", "datetime", "volume"])
    d = d.groupby(["prod", "datetime"], as_index=False).tail(1)   # 同一时刻只留最活跃合约
    return d.sort_values(["prod", "datetime"]).reset_index(drop=True)


def load_intraday(min_days=60, min_bpd=8, verbose=False):
    d = _dedup_intraday()
    d["day"] = d["datetime"].dt.normalize()
    g = d.groupby("prod").agg(bars=("datetime", "size"), days=("day", "nunique"))
    bpd = g["bars"] / g["days"]
    keep = g.index[(g["days"] >= min_days) & (bpd >= min_bpd)]
    d = d[d["prod"].isin(keep)].copy()

    out = []
    for p, gg in d.groupby("prod"):
        gg = gg.sort_values("datetime").reset_index(drop=True)
        close = gg["close"].astype(float)
        ret = np.log(close).diff()
        rv = ret.rolling(16, min_periods=16).std()             # 4 小时实现波动
        rv64 = ret.rolling(64, min_periods=32).std()           # 16 小时波动
        vol = np.log1p(gg["volume"].astype(float))
        relvol = vol - vol.rolling(64, min_periods=16).mean()
        oi = gg["oi"].astype(float)
        doi = oi.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.2, 0.2)
        rng = (gg["high"].astype(float) - gg["low"].astype(float)) / close
        out.append(pd.DataFrame({
            "date": gg["datetime"], "prod": p,
            "rv64": rv64, "absret": ret.abs(), "relvol": relvol, "doi": doi, "rng": rng,
            "y": np.log(rv.where(rv > 0)),
        }))
    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=INTRA_COVS + ["y"]).reset_index(drop=True)
    if verbose:
        print(f"  [rv15] {len(df):,} 行 / {df['prod'].nunique()} 品种 / "
              f"{df['date'].min()} ~ {df['date'].max()}", flush=True)
    return df


def load_daily(verbose=False):
    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    out = []
    for p, g in mc.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        ret = np.log(g["adj_close"].astype(float)).diff()
        rv20 = ret.rolling(20, min_periods=20).std()
        out.append(pd.DataFrame({
            "date": g["date"], "prod": p,
            "rv60": ret.rolling(60, min_periods=40).std(),
            "absret": ret.abs(),
            "log_oi": np.log1p(g["oi"].astype(float)),
            "y": np.log(rv20.where(rv20 > 0)),
        }))
    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=DAILY_COVS + ["y"]).reset_index(drop=True)
    if verbose:
        print(f"  [rvD]  {len(df):,} 行 / {df['prod'].nunique()} 品种 / "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}", flush=True)
    return df


def load_target(target, verbose=True):
    if target == "rv15":
        return load_intraday(verbose=verbose)
    if target == "rvD":
        return load_daily(verbose=verbose)
    raise KeyError(target)


def zscore(df, target, ref_end=TRAIN_END):
    """协变量按品种用「训练期」均值/标准差标准化（目标 y 不动，只在评估时用 std 归一）。"""
    covs = SPEC[target]["covs"]
    out = []
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").copy()
        tr = g[g["date"] <= pd.Timestamp(ref_end)]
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
    for t in ("rv15", "rvD"):
        d = load_target(t)
        print(d.head(2).to_string())
        print(d.groupby("prod").size().describe().to_string())
