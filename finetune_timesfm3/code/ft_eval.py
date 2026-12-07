"""微调前后对照评估（TimesFM 3.0 · CPU）

四个变体 × 三个时段（验证期 2025 / 测试期 2026+ / 没见过的品种 SR）：
  naive      随机游走（上一期值）
  ar1        AR(1)
  zs_nocov   原始模型，不带协变量
  zs_cov     原始模型，带 5 个协变量
  ft_cov     微调后模型，带 5 个协变量

指标：MAE（对数价格）、bias、方向命中、路径相关、以及与零样本的配对 z 检验。
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import ft_data as D

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
OUT = os.path.join(BASE, "finetune_timesfm3")
MODEL_DIR = os.path.join(OUT, "model_ft")
LOG_DIR = os.path.join(OUT, "logs")
HF = os.path.join(BASE, "hf_cache")
PRETRAIN = "google/timesfm-3.0-pytorch"
os.environ.setdefault("HF_HOME", HF)

CTX = 512
HORIZONS = (5, 20)
HMAX = max(HORIZONS)


def say(m=""):
    print(m, flush=True)


def load_forecaster(path):
    """本地目录直接加载；HF repo id 先试离线（缓存里已有），失败再联网。"""
    from timesfm3 import TimesFM3Forecaster
    for offline in (True, False):
        try:
            return TimesFM3Forecaster.from_pretrained(path, device="cpu", cache_dir=HF,
                                                      local_files_only=offline)
        except Exception as e:  # noqa: BLE001
            if not offline:
                raise
            print(f"  [warn] offline 加载失败，重试联网: {type(e).__name__}")
    raise RuntimeError("unreachable")


def predict(fc, X, C, with_cov=True, batch=8):
    po = [C[i] if with_cov else None for i in range(len(X))]
    out = []
    for i in range(0, len(X), batch):
        res = list(fc.predict_batch([X[j] for j in range(i, min(i + batch, len(X)))],
                                    horizon=HMAX,
                                    past_only_covariates=po[i:i + batch] if with_cov else None))
        out.extend([np.asarray(r.forecast, float) for r in res])
    return np.asarray(out)


def ar1_forecast(x, h):
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    coef, *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    v = x[-1]
    o = []
    for _ in range(h):
        v = coef[0] + coef[1] * v
        o.append(v)
    return np.array(o)


def metrics(pred, act, last):
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    dp, da = pred[-1] - last, act[-1] - last
    pc = (float(np.corrcoef(pred, act)[0, 1])
          if np.std(pred) > 0 and np.std(act) > 0 else np.nan)
    return dict(mae=float(np.abs(pred - act).mean()), bias=float((pred - act).mean()),
                dir_hit=float(np.sign(dp) == np.sign(da)), path_corr=pc,
                pred_delta=float(dp), act_delta=float(da))




def make_set(df, lo, hi, per_prod, seed=0):
    X, C, Y, M = D.make_windows(df, CTX, HMAX, 5, lo, hi, per_prod=per_prod, seed=seed)
    return X, C, Y, M


def run_split(split, df, fc_zs, fc_ft, per_prod=12, seed=0):
    lo, hi = {"val": (D.VAL_LO, D.VAL_HI), "test": (D.TEST_LO, None),
              "unseen": (D.TEST_LO, None),
              "train_tail": ("2024-07-01", D.TRAIN_END)}[split]
    X, C, Y, M = make_set(df, lo, hi, per_prod, seed)
    if len(X) == 0:
        return pd.DataFrame(), pd.DataFrame()
    say(f"  [{split}] {len(X)} 个窗口（{M['date'].min().date()} ~ {M['date'].max().date()}）")
    t0 = time.time()
    P = {"zs_cov": predict(fc_zs, X, C, True), "ft_cov": predict(fc_ft, X, C, True)}
    P["zs_nocov"] = predict(fc_zs, X, C, False)
    say(f"    三个模型推理 {time.time() - t0:.0f}s")

    rows = []
    for i in range(len(X)):
        ctx = X[i]
        last = float(ctx[-1])
        for h in HORIZONS:
            act = Y[i][:h]
            base = {"naive": np.full(h, last), "ar1": ar1_forecast(ctx, h)}
            variants = dict(base)
            for k in P:
                variants[k] = P[k][i][:h]
            for k, pr in variants.items():
                m = metrics(pr, act, last)
                m.update(split=split, variant=k, horizon=h, prod=M["prod"].iloc[i],
                         date=M["date"].iloc[i])
                rows.append(m)
    return pd.DataFrame(rows), M


def summarize(R):
    out = []
    for (sp, h), g in R.groupby(["split", "horizon"]):
        base = g[g.variant == "naive"].set_index(g[g.variant == "naive"].index)
        b_mae = g[g.variant == "naive"].mae.mean()
        piv = g.pivot_table(index=["prod", "date"], columns="variant", values="mae")
        for v in ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]:
            q = g[g.variant == v]
            if not len(q):
                continue
            z = np.nan
            if v in piv.columns and "zs_cov" in piv.columns and v != "zs_cov":
                d = (piv["zs_cov"] - piv[v]).dropna()
                if len(d) > 3:
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    z = float(d.mean() / se) if se > 0 else np.nan
            out.append(dict(split=sp, horizon=h, variant=v, mae=q.mae.mean(),
                            bias=q.bias.mean(), vs_naive=(1 - q.mae.mean() / b_mae) * 100,
                            dir_hit=q.dir_hit.mean() * 100,
                            path_corr=q.path_corr.mean(), z_vs_zscov=z, n=len(q)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-prod", type=int, default=12)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(LOG_DIR, exist_ok=True)

    say("数据 ...")
    df = D.load_panel()
    df, _ = D.zscore_covs(df)
    seen = df[df["prod"] != D.HOLD_OUT]
    unseen = df[df["prod"] == D.HOLD_OUT]

    say("模型 ...")
    fc_zs = load_forecaster(PRETRAIN)
    fc_ft = load_forecaster(MODEL_DIR)

    all_rows, metas = [], {}
    for split, d in [("train_tail", seen), ("val", seen), ("test", seen), ("unseen", unseen)]:
        R, M = run_split(split, d, fc_zs, fc_ft, a.per_prod)
        if len(R):
            all_rows.append(R)
    R = pd.concat(all_rows, ignore_index=True)
    R.to_csv(os.path.join(LOG_DIR, "eval_rows.csv"), index=False, encoding="utf-8-sig")
    S = summarize(R)
    S.to_csv(os.path.join(LOG_DIR, "eval_summary.csv"), index=False, encoding="utf-8-sig")

    # 按品种（测试期）
    R[R.split == "test"].groupby(["prod", "horizon", "variant"]).mae.mean().unstack(
        "variant").reset_index().to_csv(
        os.path.join(LOG_DIR, "eval_by_prod.csv"), index=False, encoding="utf-8-sig")

    say("")
    for sp in ["train_tail", "val", "test", "unseen"]:
        for h in HORIZONS:
            g = S[(S.split == sp) & (S.horizon == h)]
            if not len(g):
                continue
            say(f"[{sp}] H={h}   （vs零样本 z>0 表示更好）")
            say(f"{'变体':<12}{'MAE':>10}{'bias':>10}{'vs随机':>9}{'方向%':>7}{'路径corr':>9}{'z vs 零样本':>12}")
            for _, r in g.iterrows():
                say(f"{r.variant:<12}{r.mae:>10.5f}{r.bias:>+10.5f}{r.vs_naive:>8.1f}%"
                    f"{r.dir_hit:>7.0f}{r.path_corr:>+9.3f}"
                    f"{'-' if pd.isna(r.z_vs_zscov) else f'{r.z_vs_zscov:+.2f}':>12}")
            say("")
    say(f"产物 -> {LOG_DIR}")


if __name__ == "__main__":
    main()
