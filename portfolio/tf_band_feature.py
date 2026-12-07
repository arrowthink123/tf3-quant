"""D1：把 TimesFM 的「预测区间宽度」当不确定性特征用（2026-12-01）。

背景：微调报告（§11.172~11.176）已经证明「预测价格打不过随机游走」，
但模型输出的**分位数带宽**（q90−q10）可能是可用的：它衡量「模型自己有多不确定」。
这一节只测三件事，不追 MAE：
1. rv_hat（波动率预测）对「未来 20 日实际波动」有没有预测力？和「直接拿过去 20 日波动」比。
2. rv_band（区间宽度）能不能预测「自己会错多少」（|预测 − 实际|）？
3. 把带宽当权重调节器：趋势腿里「越不确定的品种给越小仓」，比等风险配权好吗？

数据：`portfolio/out/tf_fc.parquet`（16 品种 × 54 个月）、`db/tables/main_close.parquet`、
     `portfolio/out/turtle_products_pnl.parquet`
产出：out/tf_band.json、figs/fig_d1_*、报告 05
用法：python -m portfolio.tf_band_feature
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_bars, plot_lines, say

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
DB = BASE / "db" / "tables"
TARGET_VOL = 0.10


def spearman(a, b) -> float:
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    if ok.sum() < 5:
        return np.nan
    return float(a[ok].rank().corr(b[ok].rank()))


def main():
    say("D1 带宽（分位数宽度）能不能当不确定性特征")
    fc = pd.read_parquet(OUT / "tf_fc.parquet")
    fc["date"] = pd.to_datetime(fc["date"])
    mc = pd.read_parquet(DB / "main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last")
    lr = np.log(px).diff()
    rv20 = lr.rolling(20).std() * np.sqrt(252)
    fwd = (lr.rolling(20).std() * np.sqrt(252)).shift(-20)
    say(f"价格面板 {px.shape[1]} 品种，{px.index.min().date()} ~ {px.index.max().date()}")

    rows = []
    for r in fc.itertuples():
        d, p = r.date, r.prod
        if p not in px.columns:
            continue
        base = px.index[px.index <= d]
        if len(base) == 0:
            continue
        t = base.max()
        rows.append(dict(date=d, prod=p, rv_hat=r.rv_hat, rv_band=r.rv_band,
                         rv20=rv20.at[t, p] if t in rv20.index else np.nan,
                         fwd=fwd.at[t, p] if t in fwd.index else np.nan))
    D = pd.DataFrame(rows).dropna()
    say(f"可对齐样本 {len(D)} 条（{D['date'].nunique()} 个月 × {D['prod'].nunique()} 品种）")

    # ---------- 1) 谁更会预测未来波动
    ic_hat = D.groupby("date").apply(lambda d: spearman(d["rv_hat"], d["fwd"]))
    ic_raw = D.groupby("date").apply(lambda d: spearman(d["rv20"], d["fwd"]))
    say(f"\n预测未来 20 日波动（横截面秩相关，均值）：")
    say(f"  TimesFM rv_hat  IC {ic_hat.mean():+.3f}（T={ic_hat.mean() / ic_hat.std() * np.sqrt(len(ic_hat)):.1f}，"
        f"正的比例 {(ic_hat > 0).mean() * 100:.0f}%）")
    say(f"  直接拿过去 20 日 IC {ic_raw.mean():+.3f}（T={ic_raw.mean() / ic_raw.std() * np.sqrt(len(ic_raw)):.1f}，"
        f"正的比例 {(ic_raw > 0).mean() * 100:.0f}%）")
    # 时间序列内（同品种）也有没有
    ts_ic = D.groupby("prod").apply(lambda d: spearman(d["rv_hat"], d["fwd"]))
    say(f"  同品种时序 IC {ts_ic.mean():+.3f}（{len(ts_ic)} 个品种）")

    # ---------- 2) 带宽能不能预测「自己会错多少」
    D["err"] = (D["rv_hat"] - D["fwd"]).abs()
    D["band_rel"] = D["rv_band"]
    e_rho = spearman(D["band_rel"], D["err"])
    e_rho_c = D.groupby("date").apply(lambda d: spearman(d["band_rel"], d["err"]))
    say(f"\n带宽 vs 误差(|预测−实际|)：整体秩相关 {e_rho:+.3f}，"
        f"横截面均值 {e_rho_c.mean():+.3f}（正的比例 {(e_rho_c > 0).mean() * 100:.0f}%）")
    q = pd.qcut(D["band_rel"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    band_tab = D.groupby(q, observed=True).agg(带宽=("band_rel", "mean"),
                                               误差=("err", "mean"),
                                               实际波动=("fwd", "mean")).round(3)
    say("\n按带宽分 5 档（越高的档模型越不确定）：")
    say(band_tab.to_string())
    D.to_parquet(OUT / "tf_band_panel.parquet")

    # ---------- 3) 当权重调节器：趋势腿里「不确定的少给仓」
    pnl = pd.read_parquet(OUT / "turtle_products_pnl.parquet")
    pnl.index = pd.to_datetime(pnl.index)
    prods = [p for p in D["prod"].unique() if p in pnl.columns]
    dates = sorted(D["date"].unique())
    dates = [d for d in dates if d >= pnl.index.min()]

    def build(tilt: bool, strength: float = 1.0):
        segs = []
        for i, d in enumerate(dates[:-1]):
            nxt = dates[i + 1]
            sub = D[D["date"] == d].set_index("prod")
            sel = [p for p in sub.index if p in prods]
            if len(sel) < 5:
                continue
            hist = pnl[sel].loc[:d].tail(126)
            sd = hist.std()
            sd = sd[(sd > 0) & np.isfinite(sd)]
            if len(sd) < 5:
                continue
            w = pd.Series(1.0, index=sd.index)            # 等风险（每个品种先除以自己的波动）
            if tilt:
                b = sub.loc[sd.index, "band_rel"]
                bp = b.rank(pct=True)                     # 0~1，越高越不确定
                w = (1 - strength * bp.clip(0, 0.9)).clip(lower=0.1)
            w = w / w.sum()
            seg = pnl[list(sd.index)].loc[(pnl.index > d) & (pnl.index <= nxt)]
            z = seg.div(sd, axis=1)                       # 换算成「风险单位」
            segs.append(z.mul(w, axis=1).sum(axis=1))
        raw = pd.concat(segs).sort_index()
        vol = raw.rolling(252, min_periods=120).std() * np.sqrt(252)
        g = (TARGET_VOL / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0).clip(1e-3, 1e4)
        return (raw * g).dropna(), raw

    legs = {}
    for nm, tilt, st in [("等风险（现状）", False, 0), ("按带宽减仓 50%", True, 0.5),
                         ("按带宽减仓 100%", True, 1.0)]:
        s, raw = build(tilt, st)
        p = perf(s)
        legs[nm] = (s, p)
        say(f"\n{nm}：年化 {p['cagr']:.2f}%  波动 {p['vol']:.2f}%  MDD {p['mdd']:.2f}%  Calmar {p['calmar']:.2f}")

    f1 = plot_bars(list(band_tab.index.astype(str)),
                   band_tab["误差"].tolist() * 100,
                   FIG / "fig_d1_band_err.png", "带宽越高，TimesFM 自己错得越多（分 5 档）",
                   ylabel="平均绝对误差 ×100", color="#7c3aed")
    f2 = plot_lines({k: (1 + v[0]).cumprod() for k, v in legs.items()},
                    FIG / "fig_d1_tilt.png", "用带宽调节仓位：趋势腿（16 品种子集）净值对比")

    res = dict(n=len(D), months=int(D["date"].nunique()),
               ic=dict(hat=float(ic_hat.mean()), hat_t=float(ic_hat.mean() / ic_hat.std() * np.sqrt(len(ic_hat))),
                       raw=float(ic_raw.mean()), raw_t=float(ic_raw.mean() / ic_raw.std() * np.sqrt(len(ic_raw))),
                       ts=float(ts_ic.mean())),
               band_error=dict(pooled=float(e_rho), cs=float(e_rho_c.mean()),
                               pos_share=float((e_rho_c > 0).mean() * 100)),
               band_tab=band_tab.reset_index(drop=True).to_dict("records"),
               legs={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                         for kk, vv in v[1].items()} for k, v in legs.items()},
               figs=[str(f1), str(f2)])
    (OUT / "tf_band.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                 default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "tf_band.json"))
    return res


if __name__ == "__main__":
    main()
