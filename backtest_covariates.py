"""TimesFM 3.0 多协变量金融回测（IF 股指期货，滚动起点）

数据（本地已有，来自 D:\\gamma_quant\\data）:
  if_main_daily.parquet   IF 主连日线 2017-01-17 ~ 2026-10-16 (OHLCV + 持仓)
  index_300_daily.parquet 沪深300 现货
  iv30_daily.parquet      30 日隐含波动率
  iv_panel.parquet        期权曲面（近月 ATM IV / 25d skew / curvature / DTE）

对标的：IF 收盘价，滚动起点做 H 日 ahead 预测，比较变体：
  A naive      上一日收盘平移（= 零收益）
  B ar1        上下文内最小二乘 AR(1) 递推
  C uni        TimesFM 单变量
  D uni_po     TimesFM 单变量 + past-only 协变量（量/持仓/振幅/基差/IV/偏斜）
  E multi      TimesFM 多变量（收盘、持仓、IV30 联合）
  F multi_all  TimesFM 多变量 + past-only + past-future（日历：星期、到期日）
  G uni_nodet  TimesFM 单变量，关闭线性去趋势（诊断：模型是否被趋势外推带偏）

指标：MAE(点)、MAPE(%)、bias、RMSE、方向命中率、80% 区间覆盖率，
      以及 H 日收益空间：预测收益 vs 实际收益的 MAE(bp)、相关系数、方向命中。
"""

import argparse
import json
import os
import time

BASE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf_cache"))
DATA = r"D:\gamma_quant\data"
OUT = os.path.join(BASE, "outputs")
CTX = 512          # 默认上下文长度（交易日）
CHUNK = 8          # 一次批量推理的 origin 数
LOCAL_SAFETENSORS = os.path.join(
    BASE, "hf_cache", "models--google--timesfm-3.0-pytorch", "snapshots",
    "43046b85ec22d584a13f8098c2ed39c889e129c2", "model.safetensors",
)


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def load_panel():
    import numpy as np
    import pandas as pd

    def rd(n):
        df = pd.read_parquet(os.path.join(DATA, n + ".parquet"))
        if "date" in df:
            df["date"] = pd.to_datetime(df["date"])
        return df

    ifd = rd("if_main_daily").sort_values("date").reset_index(drop=True)
    idx = rd("index_300_daily").sort_values("date")
    iv30 = rd("iv30_daily").sort_values("date")
    try:                      # 用 tf3lib 清洗过的 IV 面板（原始面板有负 IV / 单日跳 100+ 的脏点）
        import tf3lib as _L
        ivp = _L.load_iv_panel().dropna(subset=["iv_atm"])
    except Exception:
        ivp = rd("iv_panel")
    near = ivp.sort_values(["date", "dte"]).groupby("date").first()

    df = (
        ifd.merge(idx[["date", "close"]].rename(columns={"close": "spot"}), on="date", how="left")
        .merge(iv30, on="date", how="left")
        .merge(near[["iv_atm", "skew25", "curv", "dte"]], on="date", how="left")
    )
    for c in ["spot", "iv30", "iv_atm", "skew25", "curv", "dte"]:
        df[c] = df[c].ffill()          # 只前向填充，不偷看未来
    df = df.dropna(subset=["close", "hold", "volume", "spot", "iv30"]).reset_index(drop=True)

    close = df["close"].to_numpy(np.float64)
    df["log_vol"] = np.log1p(df["volume"].to_numpy(np.float64))
    df["log_hold"] = np.log1p(df["hold"].to_numpy(np.float64))
    df["hl_range"] = (df["high"] - df["low"]) / close * 100
    df["basis"] = (close / df["spot"].to_numpy(np.float64) - 1) * 100
    df["iv30_pct"] = df["iv30"].to_numpy(np.float64) * 100
    df["skew_pct"] = df["skew25"].to_numpy(np.float64) * 100

    dow = df["date"].dt.dayofweek.to_numpy(np.float64)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5) * 10
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5) * 10
    df["dte_d"] = df["dte"].to_numpy(np.float64) / 30.0
    df["expiry_flag"] = (
        (df["date"].dt.dayofweek == 4) & (df["date"].dt.day >= 15) & (df["date"].dt.day <= 21)
    ).astype(np.float64)
    return df


PO_COLS = ["log_vol", "log_hold", "hl_range", "basis", "iv30_pct", "skew_pct"]
PF_COLS = ["dow_sin", "dow_cos", "dte_d", "expiry_flag"]
MV_COLS = ["close", "hold", "iv30_pct"]

VARIANTS = [
    # key, 展示名, 输入类型, 配置覆盖, 上下文长度, 是否用本地权重(能改 flag)
    ("naive",     "A naive (last close)",              "base",      {},                                   None, False),
    ("ar1",       "B AR(1) in-sample",                 "base",      {},                                   None, False),
    ("uni",       "C TimesFM uni",                     "uni",       {},                                   None, False),
    ("uni_po",    "D TimesFM uni + past cov",          "uni_po",    {},                                   None, False),
    ("multi",     "E TimesFM multi (close/OI/IV)",     "multi",     {},                                   None, False),
    ("multi_all", "F TimesFM multi + past&future cov", "multi_all", {},                                   None, False),
    ("uni_c256",  "G TimesFM uni, ctx=256",            "uni",       {},                                   256,  False),
    ("uni_nodet", "H TimesFM uni, no detrending",      "uni",       {"use_linear_detrending": False},     None, True),
]


def ar1_forecast(ctx, horizon):
    import numpy as np

    x = np.asarray(ctx, np.float64)
    X = np.c_[np.ones(len(x) - 1), x[:-1]]
    coef, *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    v = x[-1]
    out = []
    for _ in range(horizon):
        v = coef[0] + coef[1] * v
        out.append(v)
    return np.array(out)


def build_inputs(df, origins, horizon, kind, ctx_len=CTX):
    import numpy as np

    C = df["close"].to_numpy(np.float64)
    PO = df[PO_COLS].to_numpy(np.float32)
    PF = df[PF_COLS].to_numpy(np.float32)
    MV = df[MV_COLS].to_numpy(np.float32)

    ctxs, po_list, pf_list = [], [], []
    for i in origins:
        s = i - ctx_len + 1
        if kind.startswith("multi"):
            ctxs.append(MV[s:i + 1].T.copy())
        else:
            ctxs.append(C[s:i + 1].astype(np.float32))
        po_list.append(PO[s:i + 1].T.copy() if kind in ("uni_po", "multi_all") else None)
        pf_list.append(PF[s:i + horizon + 1].T.copy() if kind == "multi_all" else None)
    return ctxs, po_list, pf_list


def run_model(model, ctxs, po_list, pf_list, horizon):
    import numpy as np

    outs = []
    n = len(ctxs)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        po = None if po_list[s] is None else po_list[s:e]
        pf = None if pf_list[s] is None else pf_list[s:e]
        outs.extend(
            model.predict_batch(
                ctxs[s:e], horizon=horizon,
                past_only_covariates=po, past_future_covariates=pf,
                return_quantiles=True,
            )
        )
    preds, los, his = [], [], []
    for o in outs:
        f = np.asarray(o.forecast, dtype=np.float64)
        preds.append(f[0] if f.ndim > 1 else f)
        q = o.quantiles
        if q is not None:
            q = np.asarray(q, dtype=np.float64)
            los.append(q[0][:, 0] if q.ndim == 3 else q[:, 0])
            his.append(q[0][:, -1] if q.ndim == 3 else q[:, -1])
        else:
            los.append(None)
            his.append(None)
    return preds, los, his


def main():
    import numpy as np
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--origins", type=int, default=96)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--horizons", default="5,10,20")
    args = ap.parse_args()

    horizons = [int(x) for x in args.horizons.split(",")]
    os.makedirs(OUT, exist_ok=True)

    df = load_panel()
    C = df["close"].to_numpy(np.float64)
    n = len(df)
    max_h = max(horizons)
    origins = list(range(n - max_h - args.step * (args.origins - 1), n - max_h, args.step))
    origins = [i for i in origins if i - CTX + 1 >= 0]

    say("=" * 78)
    say("TimesFM 3.0 covariate backtest — IF index futures (CSI300)")
    say("=" * 78)
    say(f"data      : {df['date'].iloc[0].date()} -> {df['date'].iloc[-1].date()}  ({n} bars)")
    say(f"test span : {df['date'].iloc[origins[0]].date()} -> {df['date'].iloc[origins[-1]].date()}"
        f"   origins={len(origins)} step={args.step}d")
    say(f"target    : IF close, horizons {horizons}, context={CTX} bars")
    say(f"past-only : {PO_COLS}")
    say(f"future    : {PF_COLS}")
    say(f"variates  : {MV_COLS}")

    from timesfm3 import ModelConfig, TimesFM3Evaluator

    models = {}
    t0 = time.time()
    for vkey, _, kind, over, _ctx, local in VARIANTS:
        if kind == "base":
            continue
        sig = json.dumps(over, sort_keys=True)
        if sig in models:
            continue
        models[sig] = TimesFM3Evaluator(
            ModelConfig(checkpoint_path=LOCAL_SAFETENSORS if local else "google/timesfm-3.0-pytorch",
                        per_core_batch_size=CHUNK, device="cpu",
                        cache_dir=os.path.join(BASE, "hf_cache"), **over)
        )
    say(f"model     : {len(models)} config(s) loaded in {time.time() - t0:.1f}s")

    rows = []
    for horizon in horizons:
        truth = {i: C[i + 1:i + 1 + horizon] for i in origins}
        last = {i: C[i] for i in origins}
        for vkey, vname, kind, over, vctx, _local in VARIANTS:
            t1 = time.time()
            if kind == "base":
                if vkey == "naive":
                    preds = [np.full(horizon, last[i]) for i in origins]
                else:
                    preds = [ar1_forecast(C[i - CTX + 1:i + 1], horizon) for i in origins]
                los = [None] * len(origins)
                his = [None] * len(origins)
            else:
                ctxs, po, pf = build_inputs(df, origins, horizon, kind, vctx or CTX)
                preds, los, his = run_model(models[json.dumps(over, sort_keys=True)], ctxs, po, pf, horizon)
            dt = time.time() - t1

            for k, i in enumerate(origins):
                t = truth[i]
                p = np.asarray(preds[k], np.float64)
                ae = p - t
                pred_end, true_end, lc = p[-1], t[-1], last[i]
                cov = float("nan")
                if los[k] is not None and not np.any(np.isnan(los[k])):
                    cov = float(np.mean((t >= los[k]) & (t <= his[k])))
                rows.append(dict(
                    horizon=horizon, variant=vkey, name=vname,
                    origin=str(df["date"].iloc[i].date()), last=lc,
                    mae=float(np.abs(ae).mean()),
                    bias=float(ae.mean()),
                    rmse=float(np.sqrt((ae ** 2).mean())),
                    mape=float((np.abs(ae) / t).mean() * 100),
                    dir_hit=(int(np.sign(pred_end - lc) == np.sign(true_end - lc))
                             if abs(pred_end - lc) > 1e-9 else -1),
                    cov80=cov,
                    pred_end=float(pred_end), true_end=float(true_end),
                    pred_ret_bp=float((pred_end / lc - 1) * 1e4),
                    true_ret_bp=float((true_end / lc - 1) * 1e4),
                    pred_path_mae=float(np.abs(np.diff(np.r_[lc, p])).mean()),
                    true_path_mae=float(np.abs(np.diff(np.r_[lc, t])).mean()),
                ))
            say(f"  h={horizon:<3} {vkey:<10} {dt:6.1f}s")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "backtest_origins.csv"), index=False, encoding="utf-8")

    summ = []
    for horizon in horizons:
        h = res[res.horizon == horizon]
        base = h[h.variant == "naive"]
        b_mae, b_mape = base.mae.mean(), base.mape.mean()
        for vkey, vname, _k, _o, _c, _l in VARIANTS:
            g = h[h.variant == vkey]
            dh = g.dir_hit[g.dir_hit >= 0]
            ret_corr = np.corrcoef(g.pred_ret_bp, g.true_ret_bp)[0, 1]
            summ.append(dict(
                horizon=horizon, variant=vkey, name=vname,
                mae=g.mae.mean(), mape=g.mape.mean(), bias=g.bias.mean(), rmse=g.rmse.mean(),
                vs_naive=(1 - g.mae.mean() / b_mae) * 100,
                dir_acc=dh.mean() * 100 if len(dh) else float("nan"),
                dir_n=len(dh),
                cov80=g.cov80.mean() * 100,
                ret_mae_bp=(g.pred_ret_bp - g.true_ret_bp).abs().mean(),
                ret_corr=ret_corr,
                mae_up=g[g.true_ret_bp > 0].mae.mean(),
                mae_dn=g[g.true_ret_bp <= 0].mae.mean(),
                n_up=int((g.true_ret_bp > 0).sum()),
            ))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUT, "backtest_summary.csv"), index=False, encoding="utf-8")

    say("")
    for horizon in horizons:
        say("-" * 78)
        say(f"HORIZON {horizon}d   (mean over {len(origins)} origins)")
        say(f"{'variant':<34}{'MAE':>7}{'bias':>7}{'MAPE%':>7}{'vsNaive':>9}{'dir%':>6}{'cov80':>7}{'corrRet':>8}{'MAE_up':>8}{'MAE_dn':>8}")
        for _, r in S[S.horizon == horizon].iterrows():
            say(f"{r['name']:<34}{r.mae:>7.1f}{r.bias:>+7.1f}{r.mape:>7.2f}"
                f"{r.vs_naive:>8.0f}%{r.dir_acc:>5.0f}%{r.cov80:>6.0f}%{r.ret_corr:>+8.3f}"
                f"{r.mae_up:>8.1f}{r.mae_dn:>8.1f}")

    say("")
    say("-" * 78)
    say("paired per-origin MAE diff vs naive (positive = model better)")
    for horizon in horizons:
        h = res[res.horizon == horizon].pivot(index="origin", columns="variant", values="mae")
        for v in ["uni", "uni_po", "multi", "multi_all", "uni_c256", "uni_nodet"]:
            d = (h["naive"] - h[v]).dropna()
            if len(d) < 3:
                continue
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"  h={horizon:<3} {v:<10} {d.mean():+8.2f} pts  se {se:5.2f}  z {d.mean()/se:+6.2f}")

    # 协变量增益（同一模型内比较）
    say("")
    say("-" * 78)
    say("covariate gain (model vs same model without covariates)")
    for horizon in horizons:
        h = res[res.horizon == horizon].pivot(index="origin", columns="variant", values="mae")
        for a, b in [("uni_po", "uni"), ("multi", "uni"), ("multi_all", "multi"), ("multi_all", "uni")]:
            d = (h[b] - h[a]).dropna()
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"  h={horizon:<3} {a:<10} vs {b:<10} {d.mean():+8.2f} pts  z {d.mean()/se:+6.2f}")

    with open(os.path.join(OUT, "backtest_meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(origins=len(origins), step=args.step, ctx=CTX, horizons=horizons,
                       test_start=str(df["date"].iloc[origins[0]].date()),
                       test_end=str(df["date"].iloc[origins[-1]].date()),
                       n_bars=n, rows=len(res)), f, indent=2)
    say("")
    say(f"saved -> {OUT}\\backtest_summary.csv / backtest_origins.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
