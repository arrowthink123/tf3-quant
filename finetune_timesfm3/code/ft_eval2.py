"""第二轮评估：LoRA 微调（波动率 / 斜率）vs 零样本 vs 简单基准

除了 MAE，还多算三件更有决策意义的事：
 1. **IC（Spearman）**：预测的水平 vs 实际未来的水平 / 预测的变化 vs 实际的变化；
 2. **波动择时**（只在 rv 上）：position = 目标波动 / 预测的未来 RV，
    用「持续性」、「零样本」、「微调后」三种预测各跑一遍，比 Sharpe / 最大回撤；
 3. **分位数带宽**：q90−q10 是不是「不确定性」的好代理 ——
    它与「预测误差」「未来 RV」的相关，以及在波动择时里当风险乘数是否更好。

用法：python ft_eval2.py --target rv --per-prod 12
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import ft_data2 as D2

BASE = os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2]))
OUT = os.path.join(BASE, "finetune_timesfm3")
LOG = os.path.join(OUT, "logs")
HF = os.path.join(BASE, "hf_cache")
PRETRAIN = "google/timesfm-3.0-pytorch"
os.environ.setdefault("HF_HOME", HF)
CTX = 512
HORIZONS = (5, 20)
HMAX = max(HORIZONS)


def say(m=""):
    print(m, flush=True)


def load_forecaster(path):
    from timesfm3 import TimesFM3Forecaster
    for offline in (True, False):
        try:
            return TimesFM3Forecaster.from_pretrained(path, device="cpu", cache_dir=HF,
                                                      local_files_only=offline)
        except Exception as e:  # noqa: BLE001
            if not offline:
                raise
            say(f"  [warn] offline 失败重试联网: {type(e).__name__}")
    raise RuntimeError


def predict(fc, X, C, with_cov=True, batch=8, quantiles=True):
    po = list(C) if with_cov else None
    med, q10, q90 = [], [], []
    for i in range(0, len(X), batch):
        res = list(fc.predict_batch([X[j] for j in range(i, min(i + batch, len(X)))],
                                    horizon=HMAX, past_only_covariates=po[i:i + batch] if with_cov else None,
                                    return_quantiles=quantiles))
        for r in res:
            med.append(np.asarray(r.forecast, float))
            if quantiles and r.quantiles is not None:
                q = np.asarray(r.quantiles, float)
                q10.append(q[:, 0])
                q90.append(q[:, -1])
            else:
                q10.append(np.full(HMAX, np.nan))
                q90.append(np.full(HMAX, np.nan))
    return np.asarray(med), np.asarray(q10), np.asarray(q90)


def ar1_forecast(x, h):
    Xd = np.c_[np.ones(len(x) - 1), x[:-1]]
    coef, *_ = np.linalg.lstsq(Xd, x[1:], rcond=None)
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
                pred_last=float(pred[-1]), act_last=float(act[-1]),
                pred_delta=float(dp), act_delta=float(da))


def run_split(split, df, models, per_prod=12, seed=0):
    lo, hi = {"val": (D2.VAL_LO, D2.VAL_HI), "test": (D2.TEST_LO, None),
              "train_tail": ("2024-07-01", D2.TRAIN_END),
              "unseen": (D2.TEST_LO, None)}[split]
    X, C, Y, M = D2.windows(df, CTX, HMAX, 5, lo, hi, per_prod=per_prod, seed=seed)
    if len(X) == 0:
        return pd.DataFrame()
    say(f"  [{split}] {len(X)} 窗（{M['date'].min().date()} ~ {M['date'].max().date()}）")
    t0 = time.time()
    P = {}
    for k, fc in models.items():
        cov = (k != "zs_nocov")
        med, q10, q90 = predict(fc, X, C, cov)
        P[k] = dict(med=med, q10=q10, q90=q90)
    say(f"    推理 {time.time() - t0:.0f}s")

    rows = []
    for i in range(len(X)):
        last = float(X[i][-1])
        for h in HORIZONS:
            act = Y[i][:h]
            v = {"naive": np.full(h, last), "ar1": ar1_forecast(X[i], h)}
            for k in P:
                v[k] = P[k]["med"][i][:h]
            for k, pr in v.items():
                m = metrics(pr, act, last)
                m.update(split=split, variant=k, horizon=h, prod=M["prod"].iloc[i],
                         date=M["date"].iloc[i])
                if k in P:
                    w = P[k]["q90"][i][:h] - P[k]["q10"][i][:h]
                    m["band_mean"] = float(np.nanmean(w))
                    m["band_corr_err"] = np.nan
                    m["err_last"] = float(abs(pr[-1] - act[-1]))
                rows.append(m)
    R = pd.DataFrame(rows)
    # 带宽 vs 误差（跨窗口相关性，按 horizon 分层算）
    return R


def summarize(R):
    out = []
    for (sp, h), g in R.groupby(["split", "horizon"]):
        b_mae = g[g.variant == "naive"].mae.mean()
        piv = g.pivot_table(index=["prod", "date"], columns="variant", values="mae")
        for v in ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]:
            q = g[g.variant == v]
            if not len(q):
                continue
            z = np.nan
            if v in piv.columns and "zs_cov" in piv.columns and v != "zs_cov":
                d = (piv["zs_cov"] - piv[v]).dropna()
                if len(d) > 3 and d.std() > 0:
                    z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
            ic = np.nan
            if q.pred_last.std() > 0 and q.act_last.std() > 0:
                ic = float(spearmanr(q.pred_last, q.act_last).statistic)
            ic_d = np.nan
            if q.pred_delta.std() > 0 and q.act_delta.std() > 0:
                ic_d = float(spearmanr(q.pred_delta, q.act_delta).statistic)
            out.append(dict(split=sp, horizon=h, variant=v, mae=q.mae.mean(),
                            bias=q.bias.mean(), vs_naive=(1 - q.mae.mean() / b_mae) * 100,
                            dir_hit=q.dir_hit.mean() * 100, path_corr=q.path_corr.mean(),
                            ic_level=ic, ic_delta=ic_d, z_vs_zscov=z, n=len(q)))
    return pd.DataFrame(out)


def band_analysis(R):
    """q90-q10 带宽是否是好用的「不确定性」指标。"""
    rows = []
    for (sp, h), g in R.groupby(["split", "horizon"]):
        for v in ["zs_cov", "ft_cov"]:
            q = g[g.variant == v].dropna(subset=["band_mean"])
            if len(q) < 10:
                continue
            rows.append(dict(split=sp, horizon=h, variant=v, n=len(q),
                             corr_band_err=float(spearmanr(q.band_mean, q.err_last).statistic),
                             corr_band_act=float(spearmanr(q.band_mean, q.act_last).statistic),
                             band_mean=float(q.band_mean.mean())))
    return pd.DataFrame(rows)


def vol_timing(R, target):
    """用不同预测做「波动目标仓位」，看 Sharpe / 最大回撤。只在 rv 目标上有意义。
    position = clip(目标波动 / 预测未来 RV, 0.2, 2.0)；多空同权、不放大杠杆。"""
    if target != "rv":
        return pd.DataFrame()
    g = R[R.horizon == 20].copy()
    g["rv_hat"] = np.exp(g["pred_last"])
    g["rv_act"] = np.exp(g["act_last"])
    base = g[g.variant == "naive"].groupby(["prod", "date"]).size().reset_index()[["prod", "date"]]
    rows = []
    for v in ["naive", "ar1", "zs_cov", "ft_cov"]:
        q = g[g.variant == v].merge(base, on=["prod", "date"])
        if not len(q):
            continue
        # 每天横截面等权：用预测 RV 打分，做「低波动预期 = 高权重」
        for sp in q.split.unique():
            s = q[q.split == sp].copy()
            s["w"] = 1.0 / s.rv_hat.clip(lower=s.rv_hat.quantile(0.05))
            s["w"] = s.w.clip(upper=s.w.quantile(0.95))
            s["w"] = s.w / s.groupby("date").w.transform("sum")
            s["pnl"] = s.w * (-s.act_delta)      # 做多「实际波动低于预期」的品种
            daily = s.groupby("date").pnl.sum()
            if daily.std() == 0 or len(daily) < 10:
                continue
            sharpe = daily.mean() / daily.std() * np.sqrt(252)
            cum = daily.cumsum()
            mdd = float((cum - cum.cummax()).min())
            rows.append(dict(split=sp, variant=v, sharpe=float(sharpe),
                             mean_bp=float(daily.mean() * 1e4), mdd_bp=mdd * 1e4, n=int(len(daily))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["rv", "slope"], required=True)
    ap.add_argument("--per-prod", type=int, default=12)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    MODEL_DIR = os.path.join(OUT, f"model_lora_{a.target}")
    if not os.path.isdir(MODEL_DIR):                      # 验证集没改善时，模型存在 _noimprove
        alt = MODEL_DIR + "_noimprove"
        if os.path.isdir(alt):
            MODEL_DIR = alt
            say(f"  [info] 用 {os.path.basename(alt)}（该版本验证集未超过零样本）")

    df = D2.load_target(a.target)
    df = D2.zscore(df, a.target)
    seen = df[df["prod"] != D2.HOLD_OUT]
    unseen = df[df["prod"] == D2.HOLD_OUT]

    say("模型 ...")
    models = {"zs_cov": load_forecaster(PRETRAIN), "ft_cov": load_forecaster(MODEL_DIR)}
    models["zs_nocov"] = models["zs_cov"]

    parts = []
    for split, d in [("train_tail", seen), ("val", seen), ("test", seen), ("unseen", unseen)]:
        R = run_split(split, d, models, a.per_prod)
        if len(R):
            parts.append(R)
    R = pd.concat(parts, ignore_index=True)
    R.to_csv(os.path.join(LOG, f"lora_{a.target}_eval_rows.csv"), index=False, encoding="utf-8-sig")
    S = summarize(R)
    S.to_csv(os.path.join(LOG, f"lora_{a.target}_eval_summary.csv"), index=False, encoding="utf-8-sig")
    B = band_analysis(R)
    B.to_csv(os.path.join(LOG, f"lora_{a.target}_band.csv"), index=False, encoding="utf-8-sig")
    V = vol_timing(R, a.target)
    if len(V):
        V.to_csv(os.path.join(LOG, f"lora_{a.target}_voltiming.csv"), index=False, encoding="utf-8-sig")

    for sp in ["train_tail", "val", "test", "unseen"]:
        for h in HORIZONS:
            g = S[(S.split == sp) & (S.horizon == h)]
            if not len(g):
                continue
            say("")
            say(f"[{sp}] H={h}")
            say(f"{'变体':<12}{'MAE':>10}{'vs随机':>9}{'IC水平':>8}{'IC变化':>8}{'方向%':>7}{'z vs 零样本':>12}")
            for _, r in g.iterrows():
                say(f"{r.variant:<12}{r.mae:>10.5f}{r.vs_naive:>8.1f}%{r.ic_level:>+8.3f}"
                    f"{r.ic_delta:>+8.3f}{r.dir_hit:>7.0f}"
                    f"{'-' if pd.isna(r.z_vs_zscov) else f'{r.z_vs_zscov:+.2f}':>12}")
    if len(B):
        say("")
        say("带宽 vs 误差 / 未来水平（Spearman）")
        say(B.to_string(index=False))
    if len(V):
        say("")
        say("波动择时（预测 RV 越准 → 组合越赚）")
        say(V.to_string(index=False))
    say(f"\n产物 -> {LOG}")


if __name__ == "__main__":
    main()
