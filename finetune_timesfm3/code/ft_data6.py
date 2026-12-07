"""第六套数据：**A股全宇宙**（5,129 只 × 2000-2026，含退市）—— 大力版。

和 ft_data5 的区别只有数据源
    ft_data5: cs1000/out/as_panel.parquet        2,449 只 × 2020-2026，367k 训练窗
    ft_data6: cs1000/out/as_panel_long.parquet  5,129 只 × 2000-2026，2.79M 训练窗（8.1×）

目标与协变量与 ft_data5 **完全一致**（同一套 y、同一套 4 个协变量、同一套切分），
所以两次微调的差别只来自「数据量」，可以直接对比 IC。

内存控制
    2.79M 窗口装不下 15G 内存，所以按「每只股票最多 per_prod 个窗口」抽样：
        TF3_PER_PROD=100  → 约 50 万窗（与 12-02 的 367k 同量级，但来自 8× 宽的池子）
        TF3_PER_PROD=400  → 约 200 万窗（云上 62G 内存可以）
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
PANEL = os.path.join(BASE, "cs1000", "out", "as_panel_long.parquet")
PER_PROD = int(os.environ.get("TF3_PER_PROD", "100"))
SPLITS = {"asl": ("2023-12-31", "2024-01-01", "2024-06-30", "2024-07-01", "2026-11-18")}
TRAIN_END, VAL_LO, VAL_HI = SPLITS["asl"][0], SPLITS["asl"][1], SPLITS["asl"][2]
HOLD_OUT = "__none__"

COVS = ["rv20", "absret", "log_amount", "turnover"]
SPEC = {"asl": dict(y="y", log_y=False, covs=COVS,
                    cn=["20日波动", "|日收益|", "log成交额", "换手率"])}


def load_daily(verbose=False):
    df = pd.read_parquet(PANEL)
    df["date"] = pd.to_datetime(df["date"])
    df["prod"] = df["code"].astype(str)
    df = df.dropna(subset=COVS + ["y"]).reset_index(drop=True)
    if verbose:
        print(f"  [asl] {len(df):,} 行 / {df['prod'].nunique()} 只 / "
              f"{df['date'].min().date()} ~ {df['date'].max().date()}", flush=True)
    return df


def load_target(target, verbose=True):
    if target == "asl":
        return load_daily(verbose=verbose)
    raise KeyError(target)


def zscore(df, target, ref_end=TRAIN_END):
    """按股票做训练期标准化；训练期没有数据的股票（2024 年后上市）用全表统计量兜底。"""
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
    covs = [c for c in df.columns if c not in ("date", "prod", "code", "y")]
    X, C, Y, meta = [], [], [], []
    rng = np.random.default_rng(seed)
    per_prod = PER_PROD if per_prod is None else per_prod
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
            if y[i - ctx + 1:i + 1].std() < 1e-6:
                continue
            X.append(y[i - ctx + 1:i + 1])
            C.append(c[:, i - ctx + 1:i + 1])
            Y.append(y[i + 1:i + 1 + hor])
            meta.append((p, pd.Timestamp(dates[i])))
    return (np.asarray(X, np.float32), np.asarray(C, np.float32),
            np.asarray(Y, np.float32), pd.DataFrame(meta, columns=["prod", "date"]))


if __name__ == "__main__":
    d = load_target("asl")
    print(d.head(2).to_string())
    print(d.groupby("prod").size().describe().to_string())
