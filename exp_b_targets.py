"""实验 B：换成「有稳态结构」的目标 —— 三个均值回复型序列。

B1  IF 基差            basis = (IF 收盘 / 沪深300 现货 - 1) * 100
B2  IV 期限结构斜率    slope = (次近月 ATM IV - 最近月 ATM IV) * 100（波动率点）
B3  商品跨期价差       ts_slope = (前月 / 次月 - 1) * 100（%，取 au / MA）

对照：persistence（明天=今天）/ 滚动 60 日均值 / AR(1) / TimesFM 单变量 / TimesFM + 协变量
指标：MAE（原始单位）、相对基准改善、80% 区间覆盖、路径相关、**变化方向命中**
      （mean-reverting 序列最有价值的是「预测往哪边回归」，所以额外报 delta 相关和变化命中率）
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

HORIZONS = [5, 20]
CTX = 480
ORIGINS = 70
STEP = 12


# ------------------------------------------------------------------ 目标构造
def case_basis():
    import backtest_covariates as bt
    df = bt.load_panel()
    df = df.dropna(subset=["basis"]).reset_index(drop=True)
    r = df["close"].pct_change()
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df = df.dropna(subset=["rv10"]).reset_index(drop=True)
    po = ["iv30_pct", "skew_pct", "curv", "log_hold", "hl_range", "log_vol",
          "rv10", "abs_ret", "dte_d"]
    return dict(name="B1 IF basis (%)", df=df, target="basis", po=po, unit="pct")


def case_iv_slope():
    ivp = L.load_iv_panel().dropna(subset=["iv_atm"])       # 清洗后可用的点
    ivp = ivp.sort_values(["date", "dte"])
    ivp["rank"] = ivp.groupby("date", observed=True).cumcount()
    piv = ivp.pivot_table(index="date", columns="rank", values="iv_atm", aggfunc="first")
    dte = ivp.pivot_table(index="date", columns="rank", values="dte", aggfunc="first")
    piv, dte = piv.dropna(axis=1, how="all"), dte.dropna(axis=1, how="all")
    keep = list(piv.columns)
    L.say(f"  [B2] expiry ranks: {keep}  -> dte mean "
          + ", ".join(f"{c}:{dte[c].mean():.0f}" for c in keep))
    out = pd.DataFrame(index=piv.index)
    out["iv1"] = piv[keep[0]] * 100
    out["iv2"] = piv[keep[1]] * 100
    out["iv3"] = piv[keep[2]] * 100 if len(keep) > 2 else out["iv2"]
    out["dte1"] = dte[keep[0]].astype(float)
    out["dte2"] = dte[keep[1]].astype(float)
    out["slope"] = out.iv2 - out.iv1                       # 近端斜率（波动率点）
    out["slope3"] = out.iv3 - out.iv1
    sk = ivp.groupby("date").agg(skew=("skew25", "mean"), curv=("curv", "mean"))
    idx = pd.read_parquet(os.path.join(L.GQ, "index_300_daily.parquet"))
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.sort_values("date")
    r = idx["close"].pct_change()
    idx["rv20"] = np.sqrt((r ** 2).rolling(20).mean()) * np.sqrt(252) * 100
    idx["abs_ret"] = r.abs() * 100
    out = (out.join(sk).join(idx.set_index("date")[["rv20", "abs_ret"]]).reset_index())
    out["skew_pct"] = out["skew"] * 100
    out["vrp"] = out.iv1 - out.rv20
    out = out.dropna(subset=["slope", "rv20"]).reset_index(drop=True)
    po = ["iv1", "iv2", "slope3", "skew_pct", "vrp", "rv20", "abs_ret", "dte1"]
    return dict(name="B2 IV term-structure slope (vol pts)", df=out, target="slope", po=po,
                unit="vol pt")


def case_ts_spread(prod="au"):
    C = L.add_comm_features(L.load_commodity_chain())
    g = C[C["prod"] == prod].sort_values("date").reset_index(drop=True)
    po = ["iv_pct", "skew25", "rv20", "abs_ret", "mom20", "log_oi", "log_vol", "dte1"]
    g[po] = g[po].ffill().fillna(0.0)
    g = g.dropna(subset=["ts_slope"]).reset_index(drop=True)
    return dict(name=f"B3 {prod} calendar spread (%)", df=g, target="ts_slope", po=po, unit="pct")


# ------------------------------------------------------------------ 通用回测
def run_case(cs, horizons=HORIZONS, ctx=CTX, origins_n=ORIGINS, step=STEP):
    df = cs["df"]
    Y = df[cs["target"]].to_numpy(np.float64)
    PO = df[cs["po"]].to_numpy(np.float32)
    n = len(df)
    rows = []
    for h in horizons:
        origins = L.origins_from(n, ctx, h, origins_n, step)
        if len(origins) < 10:
            L.say(f"  !! {cs['name']} h={h}: only {len(origins)} origins")
            continue
        for vk in ["persist", "rollmean", "ar1", "uni", "uni_po"]:
            t0 = time.time()
            if vk == "persist":
                preds = [np.full(h, Y[i]) for i in origins]
                los = his = [None] * len(origins)
            elif vk == "rollmean":
                preds = [np.full(h, Y[max(0, i - 59):i + 1].mean()) for i in origins]
                los = his = [None] * len(origins)
            elif vk == "ar1":
                preds = [L.ar1_forecast(Y[i - ctx + 1:i + 1], h) for i in origins]
                los = his = [None] * len(origins)
            else:
                model = L.get_model()
                ctxs = L.build_ctx(Y, origins, ctx)
                po = L.build_cov(PO, origins, ctx) if vk == "uni_po" else None
                preds, los, his = L.predict(model, ctxs, po, None, h)
            for k, i in enumerate(origins):
                t = Y[i + 1:i + 1 + h]
                p = np.asarray(preds[k], np.float64)
                ae = p - t
                last = Y[i]
                cov = float("nan")
                if los[k] is not None and not np.any(np.isnan(los[k])):
                    cov = float(np.mean((t >= los[k]) & (t <= his[k])))
                dp, dt_ = (p[-1] - last), (t[-1] - last)
                rows.append(dict(
                    case=cs["name"], horizon=h, variant=vk, origin=str(df.date.iloc[i].date()),
                    unit=cs["unit"], last=float(last),
                    mae=float(np.abs(ae).mean()), bias=float(ae.mean()),
                    mape=float((np.abs(ae) / abs(t.mean())).mean() * 100),
                    cov80=cov, path_corr=float(np.corrcoef(p, t)[0, 1])
                    if p.std() > 1e-9 and t.std() > 1e-9 else float("nan"),
                    delta_hit=int(np.sign(dp) == np.sign(dt_)),
                    pred_delta=float(dp), true_delta=float(dt_),
                ))
            if vk in ("uni", "uni_po"):
                L.say(f"    {cs['name']:<24} h={h:<3} {vk:<8} {time.time() - t0:6.1f}s")
    return rows


def main():
    L.say("=" * 100)
    L.say("EXPERIMENT B — mean-reverting targets (basis / IV slope / calendar spread)")
    L.say("=" * 100)
    cases = [case_basis(), case_iv_slope(), case_ts_spread("au"), case_ts_spread("MA")]
    rows = []
    for cs in cases:
        df = cs["df"]
        L.say(f"\n>>> {cs['name']}: {len(df)} bars "
              f"{df.date.iloc[0].date()} -> {df.date.iloc[-1].date()}, "
              f"target sd {df[cs['target']].std():.3f}, mean {df[cs['target']].mean():.3f}")
        rows.extend(run_case(cs))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(L.OUT, "expB_origins.csv"), index=False, encoding="utf-8")

    S = []
    for (case, h, vk), g in R.groupby(["case", "horizon", "variant"]):
        base = R[(R.case == case) & (R.horizon == h) & (R.variant == "persist")].mae.mean()
        rm = R[(R.case == case) & (R.horizon == h) & (R.variant == "rollmean")].mae.mean()
        S.append(dict(case=case, horizon=h, variant=vk, unit=g.unit.iloc[0],
                      mae=g.mae.mean(), bias=g.bias.mean(), mape=g.mape.mean(),
                      vs_persist=(1 - g.mae.mean() / base) * 100,
                      vs_rollmean=(1 - g.mae.mean() / rm) * 100,
                      cov80=g.cov80.mean() * 100, path_corr=g.path_corr.mean(),
                      delta_corr=(float(np.corrcoef(g.pred_delta, g.true_delta)[0, 1])
                                  if g.pred_delta.std() > 1e-12 and g.true_delta.std() > 1e-12
                                  else np.nan),
                      delta_hit=g.delta_hit.mean() * 100))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(L.OUT, "expB_summary.csv"), index=False, encoding="utf-8")

    L.say("")
    L.say("=" * 100)
    for case in S.case.unique():
        for h in HORIZONS:
            q = S[(S.case == case) & (S.horizon == h)]
            if not len(q):
                continue
            unit = q.unit.iloc[0]
            L.say("-" * 100)
            L.say(f"{case}   h={h}d   (unit = {unit})")
            L.say(f"{'variant':<14}{'MAE':>9}{'bias':>9}{'MAPE%':>8}{'vs persist':>12}"
                  f"{'vs rollmean':>13}{'cov80':>7}{'pathCorr':>10}{'Δcorr':>8}{'Δhit%':>8}")
            for _, r in q.iterrows():
                L.say(f"{r['variant']:<14}{r.mae:>9.3f}{r.bias:>+9.3f}{r.mape:>8.1f}"
                      f"{r.vs_persist:>11.0f}%{r.vs_rollmean:>12.0f}%{r.cov80:>6.0f}%"
                      f"{r.path_corr:>+10.2f}{r.delta_corr:>+8.2f}{r.delta_hit:>8.0f}")
    L.say("")
    L.say("paired z vs persistence (positive = model better)")
    for (case, h), g in R.groupby(["case", "horizon"]):
        piv = g.pivot_table(index="origin", columns="variant", values="mae")
        for vk in ["rollmean", "ar1", "uni", "uni_po"]:
            if vk not in piv:
                continue
            d = (piv["persist"] - piv[vk]).dropna()
            se = d.std(ddof=1) / np.sqrt(len(d))
            L.say(f"  {case:<34} h={h:<3} {vk:<9} {d.mean():+8.4f}  z {d.mean() / se:+6.2f}"
                  f"  ({(d > 0).mean() * 100:.0f}% of {len(d)} better)")
    L.say("")
    L.say("saved -> outputs/expB_origins.csv / expB_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
