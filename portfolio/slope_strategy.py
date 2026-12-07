"""期限结构斜率（ts_slope）能不能进策略：诊断 + 多腿 overlay 实测。

三层结论要一次性测清楚：
 1) 模型对斜率的**预测**准不准（横截面排序 IC）；
 2) 斜率本身对**收益**有没有预测力（真实 / 预测 / 条件化）；
 3) 接进四腿组合后，**风险预算类**用法能带来多少改善（含滞后与参数稳健性）。

产物：portfolio/out/slope_diag.csv、slope_overlay.csv、slope_yearly.csv、slope_equity.csv
"""
from __future__ import annotations
from pathlib import Path

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = str(Path(__file__).resolve().parents[1])
OUT = os.path.join(BASE, "portfolio", "out")
W = {"sv": 0.55, "fut": 0.05, "arb": 0.30, "cs": 0.10}


def say(m=""):
    print(m, flush=True)


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return dict(cagr=np.nan, vol=np.nan, mdd=np.nan, calmar=np.nan, sharpe=np.nan)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=float(cagr) * 100, vol=float(vol) * 100, mdd=mdd * 100,
                calmar=float(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan)


def load():
    v = pd.read_parquet(os.path.join(BASE, "db/tables/vrp_daily.parquet"))
    v["date"] = pd.to_datetime(v["date"])
    v["p2"] = v["prod"].astype(str).str.upper()
    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="price", aggfunc="last")
    fc = pd.read_parquet(os.path.join(OUT, "tf_fc.parquet"))
    fc["date"] = pd.to_datetime(fc["date"])
    legs = pd.read_parquet(os.path.join(OUT, "legs4_all_db.parquet"))
    legs.index = pd.to_datetime(legs.index)
    act = v.pivot_table(index="date", columns="p2", values="ts_slope", aggfunc="last")
    return fc, legs, px, act


def diag(fc, px, act):
    dates = sorted(fc["date"].unique())
    rows = []
    for i, d in enumerate(dates[:-1]):
        d, nxt = pd.Timestamp(d), pd.Timestamp(dates[i + 1])
        g = fc[fc.date == d].set_index("prod")
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        j = g.join(ret.rename("ret"), how="inner")
        j["ts_act"] = [act.at[d, p] if (p in act.columns and d in act.index) else np.nan
                       for p in j.index]
        j = j.dropna(subset=["ret", "ts_act"])
        if len(j) < 6:
            continue
        rv_med = g.rv_hat.median()
        rows.append(dict(date=nxt, n=len(j), rv_med=rv_med,
                         ic_pred_ret=spearmanr(j.slope_hat, j.ret).statistic,
                         ic_act_ret=spearmanr(j.ts_act, j.ret).statistic,
                         ic_pred_act=spearmanr(j.slope_hat, j.ts_act).statistic))
    D = pd.DataFrame(rows).dropna()
    # 条件化：低波月 / 高波月
    med = D.rv_med.median()
    D["regime"] = np.where(D.rv_med >= med, "高波动预期", "低波动预期")
    D.to_csv(os.path.join(OUT, "slope_diag.csv"), index=False, encoding="utf-8-sig")
    say("")
    say("【诊断 1】横截面排序能力（月度，%d 期）" % len(D))
    say(f"  预测斜率 vs 真实斜率     IC 均值 {D.ic_pred_act.mean():+.3f}  胜率 {(D.ic_pred_act > 0).mean() * 100:.0f}%")
    say(f"  真实斜率 → 下月收益      IC 均值 {D.ic_act_ret.mean():+.3f}  胜率 {(D.ic_act_ret > 0).mean() * 100:.0f}%")
    say(f"  预测斜率 → 下月收益      IC 均值 {D.ic_pred_ret.mean():+.3f}  胜率 {(D.ic_pred_ret > 0).mean() * 100:.0f}%")
    say("")
    say("【诊断 2】分波动环境看「斜率→收益」有没有用")
    for reg, gg in D.groupby("regime"):
        say(f"  {reg}（n={len(gg)}）：真实斜率 IC {gg.ic_act_ret.mean():+.3f}，"
            f"预测斜率 IC {gg.ic_pred_ret.mean():+.3f}")
    return D


def overlay(fc, legs, band_k=0.5, lag=1):
    idx = legs.index
    base = sum(legs[k] * w for k, w in W.items())
    band = fc.groupby("date").slope_band.median().sort_index()
    band_d = band.reindex(idx, method="ffill").shift(lag)
    pct = band_d.rolling(252, min_periods=120).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else 0.5, raw=True).fillna(0.5)
    m_arb = (1 - band_k * pct).clip(0.3, 1.0)
    rest = base - legs["arb"] * W["arb"]
    return base, rest + legs["arb"] * m_arb * W["arb"], m_arb


def main():
    fc, legs, px, act = load()
    D = diag(fc, px, act)

    base, band_fix, m_arb = overlay(fc, legs, 0.5, 1)
    say("")
    say("【诊断 3】接进四腿组合（55/5/30/10）")
    rows = []
    for k in (0.3, 0.5, 0.8):
        for lag in (1, 5, 10):
            _, r, _ = overlay(fc, legs, k, lag)
            p = perf(r)
            p.update(name=f"带宽降套利 k={k} lag={lag}")
            rows.append(p)
    p0 = perf(base)
    p0.update(name="baseline")
    rows.insert(0, p0)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "slope_overlay.csv"), index=False, encoding="utf-8-sig")
    say(f"{'方案':<24}{'年化%':>9}{'波动%':>9}{'MDD%':>9}{'Calmar':>8}{'Sharpe':>8}")
    for _, r in S.iterrows():
        say(f"{r['name']:<24}{r.cagr:>9.2f}{r.vol:>9.2f}{r.mdd:>9.2f}{r.calmar:>8.2f}{r.sharpe:>8.2f}")

    # 分年
    yr = []
    for nm, r in (("baseline", base), ("带宽降套利 k=0.5 lag=1", band_fix)):
        g = r.groupby(r.index.year)
        for y, s in g:
            p = perf(s)
            p.update(year=int(y), name=nm)
            yr.append(p)
    Y = pd.DataFrame(yr)
    Y.to_csv(os.path.join(OUT, "slope_yearly.csv"), index=False, encoding="utf-8-sig")
    say("")
    say("【分年】")
    piv = Y.pivot_table(index="year", columns="name", values=["cagr", "mdd", "calmar"])
    say(piv.round(2).to_string())

    eq = pd.DataFrame({"baseline": (1 + base.fillna(0)).cumprod(),
                       "带宽降套利": (1 + band_fix.fillna(0)).cumprod()})
    eq.to_csv(os.path.join(OUT, "slope_equity.csv"), encoding="utf-8-sig")
    say(f"\n-> {OUT}/slope_diag.csv、slope_overlay.csv、slope_yearly.csv、slope_equity.csv")


if __name__ == "__main__":
    main()
