"""实验 2：多协变量在**波动率**上的预测能力（同一套数据）。

目标：年化已实现波动率 RV10（用截至 t 的过去 10 日收益滚动计算，因果）
协变量：IV30、25d skew、持仓、振幅、成交量（past-only）
对照：persistence（上一日 RV）、AR(1)、单变量、单变量+协变量、多变量+协变量
"""

import json
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))
sys.path.insert(0, BASE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import backtest_covariates as bt  # noqa: E402

OUT = os.path.join(BASE, "outputs")
HORIZONS = [5, 20]
CTX = 480
CHUNK = 8
PO = ["iv30_pct", "skew_pct", "log_hold", "hl_range", "log_vol", "abs_ret"]
MV = ["rv10", "iv30_pct", "hl_range"]


def say(m=""):
    print(m, flush=True)


def build(df):
    r = df["close"].pct_change()
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df = df.dropna(subset=["rv10", "abs_ret"]).reset_index(drop=True)
    return df


def main():
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    df = build(bt.load_panel())
    Y = df["rv10"].to_numpy(np.float64)
    n = len(df)
    max_h = max(HORIZONS)
    origins = [i for i in range(n - max_h - 10 * 94, n - max_h, 10) if i - CTX + 1 >= 0]

    say("=" * 78)
    say("TimesFM 3.0 — realized volatility forecast with covariates")
    say("=" * 78)
    say(f"target rv10 (annualized %), {df.date.iloc[origins[0]].date()} -> "
        f"{df.date.iloc[origins[-1]].date()}, origins={len(origins)}")
    say(f"rv10 stats: mean {Y.mean():.1f}%  min {Y.min():.1f}  max {Y.max():.1f}")

    model = TimesFM3Evaluator(ModelConfig(per_core_batch_size=CHUNK, device="cpu",
                                          cache_dir=os.path.join(BASE, "hf_cache")))
    POa = df[PO].to_numpy(np.float32)
    MVa = df[MV].to_numpy(np.float32)

    VAR = [("persist", "A persistence"), ("ar1", "B AR(1)"),
           ("uni", "C TimesFM uni"), ("uni_po", "D TimesFM uni + cov"),
           ("multi_all", "E TimesFM multi + cov")]
    rows = []
    for h in HORIZONS:
        truth = {i: Y[i + 1:i + 1 + h] for i in origins}
        last = {i: Y[i] for i in origins}
        for vkey, vname in VAR:
            t0 = time.time()
            if vkey == "persist":
                preds = [np.full(h, last[i]) for i in origins]
                los = his = [None] * len(origins)
            elif vkey == "ar1":
                preds = [bt.ar1_forecast(Y[i - CTX + 1:i + 1], h) for i in origins]
                los = his = [None] * len(origins)
            else:
                ctxs, po, _ = [], [], []
                for i in origins:
                    s = i - CTX + 1
                    ctxs.append((MVa[s:i + 1].T.copy() if vkey == "multi_all"
                                 else Y[s:i + 1].astype(np.float32)))
                    po.append(POa[s:i + 1].T.copy() if vkey == "uni_po" else None)
                preds, los, his = bt.run_model(model, ctxs, po, [None] * len(origins), h)
            for k, i in enumerate(origins):
                p = np.clip(np.asarray(preds[k], np.float64), 0, None)
                t = truth[i]
                ae = p - t
                cov = float("nan")
                if los[k] is not None and not np.any(np.isnan(los[k])):
                    cov = float(np.mean((t >= los[k]) & (t <= his[k])))
                rows.append(dict(horizon=h, variant=vkey, name=vname,
                                 origin=str(df.date.iloc[i].date()),
                                 mae=float(np.abs(ae).mean()),
                                 bias=float(ae.mean()),
                                 rmse=float(np.sqrt((ae ** 2).mean())),
                                 mape=float((np.abs(ae) / t).mean() * 100),
                                 cov80=cov,
                                 corr_path=float(np.corrcoef(p, t)[0, 1])
                                 if p.std() > 1e-9 and t.std() > 1e-9 else float("nan")))
            say(f"  h={h:<3} {vkey:<10} {time.time() - t0:6.1f}s")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "vol_origins.csv"), index=False, encoding="utf-8")
    S = []
    for h in HORIZONS:
        g = R[R.horizon == h]
        base = g[g.variant == "persist"].mae.mean()
        for vkey, vname in VAR:
            q = g[g.variant == vkey]
            S.append(dict(horizon=h, variant=vkey, name=vname,
                          mae=q.mae.mean(), bias=q.bias.mean(), mape=q.mape.mean(),
                          vs_persist=(1 - q.mae.mean() / base) * 100,
                          cov80=q.cov80.mean() * 100, corr_path=q.corr_path.mean()))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(OUT, "vol_summary.csv"), index=False, encoding="utf-8")

    say("")
    for h in HORIZONS:
        say("-" * 78)
        say(f"HORIZON {h}d   volatility level forecast")
        say(f"{'variant':<26}{'MAE(vol pt)':>13}{'bias':>8}{'MAPE%':>8}{'vs persist':>12}{'cov80':>7}{'pathCorr':>9}")
        for _, r in S[S.horizon == h].iterrows():
            say(f"{r['name']:<26}{r.mae:>13.2f}{r.bias:>+8.2f}{r.mape:>8.1f}"
                f"{r.vs_persist:>11.0f}%{r.cov80:>6.0f}%{r.corr_path:>+9.2f}")

    say("")
    say("paired per-origin MAE diff vs persistence (positive = model better)")
    for h in HORIZONS:
        piv = R[R.horizon == h].pivot_table(index="origin", columns="variant", values="mae")
        for v in ["uni", "uni_po", "multi_all"]:
            d = (piv["persist"] - piv[v]).dropna()
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"  h={h:<3} {v:<10} {d.mean():+7.2f} vol pts  z {d.mean()/se:+6.2f}"
                f"   ({(d>0).mean()*100:.0f}% of origins better)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
