"""用 TimesFM 3.0（零样本 + 5 个协变量）生成月度「波动率 / 期限结构斜率」预测，供组合风控用。

· 预测对象：log(RV20) 和 ts_slope（每品种一条）
· 协变量：与 finetune_timesfm3/code/ft_data2.py 完全一致（RV60 / |日收益| / IV / 斜率 / log OI）
· 因果：协变量用**扩展窗口**（只看当日及以前）标准化；上下文 512 天、horizon 20 天
· 输出：portfolio/out/tf_fc.parquet（date, prod, rv_hat, rv_lo, rv_hi, slope_hat, slope_lo, slope_hi）

用法：python -m portfolio.tf_forecast_db --start 2022-06-30
"""
from __future__ import annotations
from pathlib import Path

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(BASE, "finetune_timesfm3", "code"))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))

import ft_data2 as D2  # noqa: E402

OUT = os.path.join(BASE, "portfolio", "out")
CTX = 512
HOR = 20


def say(m=""):
    print(m, flush=True)


def _expanding_z(df, covs):
    """每个品种的协变量做扩展窗口标准化（因果）。"""
    out = []
    for p, g in df.groupby("prod"):
        g = g.sort_values("date").copy()
        for c in covs:
            mu = g[c].expanding(min_periods=120).mean()
            sd = g[c].expanding(min_periods=120).std().replace(0, np.nan)
            g[c] = ((g[c] - mu) / sd).clip(-10, 10)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def build_panel():
    rv = D2.load_target("rv")
    sl = D2.load_target("slope")
    # 两个目标合并成一张宽表：y_rv / y_sl + 两个目标各自需要的协变量（列名不冲突）
    rv = rv.rename(columns={"y": "y_rv"})
    sl = sl.rename(columns={"y": "y_sl"})
    m = rv.merge(sl, on=["date", "prod"], how="inner", suffixes=("", "_sl"))
    m = m.drop_duplicates(["date", "prod"]).sort_values(["prod", "date"]).reset_index(drop=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-06-30")
    ap.add_argument("--freq", default="ME", help="pandas 频率：ME=月末")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)

    say("数据 ...")
    panel = build_panel()
    cov_rv, cov_sl = D2.SPEC["rv"]["covs"], D2.SPEC["slope"]["covs"]
    say(f"  panel {panel.shape}  品种 {panel['prod'].nunique()}  {panel.date.min().date()} ~ {panel.date.max().date()}")

    # 两个目标各自的协变量窗口（扩展标准化）
    map_sl = {"rv20": "rv20", "iv_atm_1": "iv_atm_1_sl", "skew25_1": "skew25_1",
              "iv_atm_pct252": "iv_atm_pct252", "log_oi": "log_oi_sl"}
    sl_cols = [map_sl[c] for c in cov_sl]
    P_rv = _expanding_z(panel[["date", "prod"] + cov_rv + ["y_rv"]], cov_rv)
    sub = panel[["date", "prod"] + sl_cols + ["y_sl"]].copy()
    sub.columns = ["date", "prod"] + cov_sl + ["y_sl"]
    P_sl = _expanding_z(sub, cov_sl)
    prods = sorted(panel["prod"].unique())

    # 换仓日：每月最后一个交易日
    cal = pd.Series(sorted(panel["date"].unique()))
    cal = pd.Series(pd.to_datetime(cal))
    marks = cal.groupby(cal.dt.to_period("M")).max()
    marks = [d for d in marks if d >= pd.Timestamp(a.start)]
    say(f"  换仓日 {len(marks)} 个：{marks[0].date()} ~ {marks[-1].date()}")

    say("模型 ...")
    from timesfm3 import TimesFM3Forecaster
    fc = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu",
                                            cache_dir=os.environ["HF_HOME"], local_files_only=True)

    rows = []
    t0 = time.time()
    for k, d in enumerate(marks):
        jobs, meta = [], []
        for p in prods:
            for tag, P, ycol in (("rv", P_rv, "y_rv"), ("sl", P_sl, "y_sl")):
                g = P[(P["prod"] == p) & (P.date <= d)]
                if len(g) < CTX + 5:
                    continue
                y = g[ycol].to_numpy(float)[-CTX:]
                if not np.isfinite(y).all() or np.nanstd(y) < 1e-6:
                    continue
                c = g[[c for c in P.columns if c not in ("date", "prod", ycol)]].to_numpy(float)[-CTX:]
                if not np.isfinite(c).all():
                    continue
                jobs.append((y.astype(np.float32), c.T.astype(np.float32)))
                meta.append((p, tag))
        if not jobs:
            continue
        ctxs = [j[0] for j in jobs]
        covs = [j[1] for j in jobs]
        res = list(fc.predict_batch(ctxs, horizon=HOR, past_only_covariates=covs,
                                    return_quantiles=True))
        rec = {}
        for (p, tag), r in zip(meta, res):
            q = np.asarray(r.quantiles, float)
            rec[(p, tag)] = (float(r.forecast[-1]), float(q[-1, 0]), float(q[-1, -1]))
        for p in prods:
            if (p, "rv") in rec and (p, "sl") in rec:
                rv_med, rv_lo, rv_hi = rec[(p, "rv")]
                sl_med, sl_lo, sl_hi = rec[(p, "sl")]
                rows.append(dict(date=d, prod=p,
                                 rv_hat=float(np.exp(rv_med)), rv_lo=float(np.exp(rv_lo)),
                                 rv_hi=float(np.exp(rv_hi)),
                                 slope_hat=sl_med, slope_lo=sl_lo, slope_hi=sl_hi,
                                 slope_band=sl_hi - sl_lo, rv_band=rv_hi - rv_lo))
        if k % 10 == 0 or k == len(marks) - 1:
            say(f"  {k + 1}/{len(marks)}  {pd.Timestamp(d).date()}  {len(jobs)} 次预测"
                f"  {time.time() - t0:.0f}s")

    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "tf_fc.parquet")
    out.to_parquet(p, index=False)
    say(f"-> {p}  {out.shape}")
    say(out.head(3).to_string())


if __name__ == "__main__":
    main()
