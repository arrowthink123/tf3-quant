"""把 TimesFM 的波动率 / 斜率预测接进组合：三个 overlay + 多腿组合复算。

三个用法（都是因果的：只用当日及以前的预测）
  A. RV 水位：预测的下月波动（横截面中位）相对自己的近一年中位 → 调全身杠杆
  B. 斜率带宽：模型对斜率的 90% 分位带宽，越宽说明「越看不清」→ 给套利腿降权
  C. 斜率预测：按预测斜率排序做多 back（近月贵）/ 空 contango，月度换仓的 carry 小sleeve

输出：portfolio/out/tf_overlay.csv（各方案指标）+ figs + 净值曲线
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json
import os

import numpy as np
import pandas as pd

BASE = str(Path(__file__).resolve().parents[1])
OUT = os.path.join(BASE, "portfolio", "out")
W_BASE = {"sv": 0.55, "fut": 0.05, "arb": 0.30, "cs": 0.10}


def say(m=""):
    print(m, flush=True)


def perf(r: pd.Series, name="") -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1)
    mdd = float(dd.min())
    return dict(name=name, cagr=float(cagr) * 100, vol=float(vol) * 100,
                mdd=mdd * 100, calmar=float(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
                n=int(len(r)))


def monthly_marks(dates):
    s = pd.Series(pd.to_datetime(dates))
    return s.groupby(s.dt.to_period("M")).max()


def load_prices():
    mc = pd.read_parquet(os.path.join(BASE, "db/tables/main_close.parquet"))
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="price", aggfunc="last")
    return px


def carry_sleeve(fc: pd.DataFrame, px: pd.DataFrame, top_n=3, min_abs=0.0):
    """按预测斜率排序：做多预测斜率最高（近月升水/back）的 top_n，空最低的 top_n。"""
    dates = sorted(fc["date"].unique())
    recs = []
    for i, d in enumerate(dates[:-1]):
        d = pd.Timestamp(d)
        nxt = pd.Timestamp(dates[i + 1])
        g = fc[fc.date == d].set_index("prod")["slope_hat"].dropna()
        g = g[g.abs() >= min_abs]
        if len(g) < 2 * top_n:
            continue
        g = g.sort_values()
        longs, shorts = list(g.index[-top_n:]), list(g.index[:top_n])
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        l = ret.reindex(longs).mean()
        s = ret.reindex(shorts).mean()
        if not np.isfinite(l) or not np.isfinite(s):
            continue
        recs.append(dict(date=nxt, ret=(l - s) / 2, n=len(g)))
    if not recs:
        return pd.Series(dtype=float)
    s = pd.DataFrame(recs).set_index("date")["ret"]
    # 月度收益 → 摊到交易日（简单平均），便于和日频腿合并
    daily = []
    for d, v in s.items():
        prev = max([x for x in s.index if x < d], default=None)
        seg = px.index[(px.index > (prev if prev is not None else d - pd.Timedelta(days=31)))
                       & (px.index <= d)]
        if len(seg) == 0:
            continue
        for dd in seg:
            daily.append((dd, v / len(seg)))
    return pd.Series(dict(daily)).sort_index()


def diag_ic(fc: pd.DataFrame, px: pd.DataFrame):
    """预测 vs 下个月实际：斜率→期货收益、波动→|收益|、带宽→|收益| 的 Spearman IC。"""
    from scipy.stats import spearmanr
    dates = sorted(fc["date"].unique())
    rows = []
    for i, d in enumerate(dates[:-1]):
        d, nxt = pd.Timestamp(d), pd.Timestamp(dates[i + 1])
        g = fc[fc.date == d].set_index("prod")
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        j = g.join(ret.rename("ret"), how="inner").dropna(subset=["ret"])
        if len(j) < 6:
            continue
        rows.append(dict(
            date=nxt, n=len(j),
            ic_slope_ret=spearmanr(j.slope_hat, j.ret).statistic,
            ic_rv_absret=spearmanr(j.rv_hat, j.ret.abs()).statistic,
            ic_band_absret=spearmanr(j.slope_band, j.ret.abs()).statistic,
            ic_rvband_absret=spearmanr(j.rv_band, j.ret.abs()).statistic))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "tf_forecast_ic.csv"), index=False, encoding="utf-8-sig")
    say("")
    say("预测力诊断（月度，Spearman IC）：")
    say(f"  斜率 → 期货收益     均值 {D.ic_slope_ret.mean():+.3f}  胜率 {(D.ic_slope_ret > 0).mean() * 100:.0f}%")
    say(f"  波动 → |期货收益|   均值 {D.ic_rv_absret.mean():+.3f}  胜率 {(D.ic_rv_absret > 0).mean() * 100:.0f}%")
    say(f"  斜率带宽 → |收益|   均值 {D.ic_band_absret.mean():+.3f}")
    say(f"  波动带宽 → |收益|   均值 {D.ic_rvband_absret.mean():+.3f}")
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc", default=os.path.join(OUT, "tf_fc.parquet"))
    ap.add_argument("--carry-weight", type=float, default=0.10)
    a = ap.parse_args()

    legs = pd.read_parquet(os.path.join(OUT, "legs4_all_db.parquet"))
    legs.index = pd.to_datetime(legs.index)
    fc = pd.read_parquet(a.fc)
    fc["date"] = pd.to_datetime(fc["date"])
    px = load_prices()

    base = sum(legs[k] * w for k, w in W_BASE.items())
    idx = base.index

    # ---------- A. RV 水位（月度 → 日频，滞后 1 天）
    agg = fc.groupby("date").rv_hat.median().sort_index()
    agg_d = agg.reindex(idx, method="ffill").shift(1)
    ref = agg_d.rolling(252, min_periods=120).median()
    m_rv = (ref / agg_d) ** 0.5
    m_rv = m_rv.clip(0.5, 1.25).fillna(1.0)

    # ---------- B. 斜率带宽（越宽 → 套利腿降权）
    band = fc.groupby("date").slope_band.median().sort_index()
    band_d = band.reindex(idx, method="ffill").shift(1)
    band_pct = band_d.rolling(252, min_periods=120).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else 0.5, raw=True).fillna(0.5)
    k_arb = (1 - 0.5 * band_pct)

    # ---------- 诊断：预测对「下个月」的 IC（斜率 → 期货收益；波动 → |收益|）
    diag = diag_ic(fc, px)

    # ---------- C. carry sleeve（用预测斜率排序做期货 carry）
    carry = carry_sleeve(fc, px)

    # ---------- 组合各方案
    arb_scaled = legs["arb"] * k_arb
    rest = base - legs["arb"] * W_BASE["arb"]
    port = {
        "baseline": base,
        "A_RV水位(全仓)": base * m_rv,
        "A_RV仅卖方腿": sum(legs[k] * w for k, w in W_BASE.items() if k != "sv")
                     + legs["sv"] * W_BASE["sv"] * m_rv,
        "A_RV卖方+趋势": sum(legs[k] * w for k, w in W_BASE.items() if k not in ("sv", "fut"))
                     + (legs["sv"] * W_BASE["sv"] + legs["fut"] * W_BASE["fut"]) * m_rv,
        "B_带宽降套利": rest + arb_scaled * W_BASE["arb"],
    }
    for kk in (0.3, 0.8):
        kb = (1 - kk * band_pct)
        port[f"B_带宽(k={kk})"] = rest + legs["arb"] * kb * W_BASE["arb"]
    port["A(仅卖方)+B"] = (sum(legs[k] * w for k, w in W_BASE.items() if k != "sv")
                        + legs["sv"] * W_BASE["sv"] * m_rv
                        - legs["arb"] * W_BASE["arb"]) + arb_scaled * W_BASE["arb"]
    if len(carry) and a.carry_weight > 0:
        c = carry.reindex(idx).fillna(0.0)
        wc = a.carry_weight
        port["A(仅卖方)+B+C"] = (1 - wc) * port["A(仅卖方)+B"] + wc * c
    if len(carry):
        port["C_斜率排序做carry(单独)"] = carry.reindex(idx).fillna(0.0)
        say(f"  carry sleeve：{int((carry != 0).sum())} 个交易日有仓，"
            f"与 baseline 相关 {carry.reindex(idx).fillna(0).corr(base):+.3f}")

    rows = [perf(v, k) for k, v in port.items()]
    df = pd.DataFrame([r for r in rows if r])
    df.to_csv(os.path.join(OUT, "tf_overlay.csv"), index=False, encoding="utf-8-sig")

    say("")
    say(f"{'方案':<18}{'年化%':>9}{'波动%':>9}{'最大回撤%':>11}{'Calmar':>9}{'Sharpe':>8}")
    for _, r in df.iterrows():
        say(f"{r['name']:<18}{r.cagr:>9.2f}{r.vol:>9.2f}{r.mdd:>11.2f}{r.calmar:>9.2f}{r.sharpe:>8.2f}")

    # 净值曲线
    eq = pd.DataFrame({k: (1 + v.reindex(idx).fillna(0)).cumprod() for k, v in port.items()})
    eq.to_csv(os.path.join(OUT, "tf_overlay_equity.csv"), encoding="utf-8-sig")

    meta = dict(weights=W_BASE, carry_weight=a.carry_weight,
                rv_mult_range=[float(m_rv.min()), float(m_rv.max())],
                band_pct_mean=float(band_pct.mean()),
                n_carry_days=int((carry != 0).sum()) if len(carry) else 0)
    with open(os.path.join(OUT, "tf_overlay_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    say(f"\n-> {os.path.join(OUT, 'tf_overlay.csv')}")


if __name__ == "__main__":
    main()
