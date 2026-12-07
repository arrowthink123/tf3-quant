"""5 组 × 前 3 的完整策略 + TimesFM 结合测试（2026-12-06）。

⚠ 本脚本在修完 `equity()` 的日期错位 bug 之后重算（原来用「品种内索引」当全局日历位置，
会让跨品种的净值错位、把回撤/年化算得过于乐观）。**交易层面的统计（胜率/盈亏比/期望）不受影响。**

产出
    portfolio/out/stx/final5_{summary.json, daily.csv, trades.csv}
用法
    python -X utf8 -m portfolio.st_final5
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.st_trend_stops import load  # noqa: E402
from portfolio.st_long_filter import build, trades_mask  # noqa: E402
from portfolio.st_sector_granularity import G5, build_memb  # noqa: E402
from portfolio.st_round2 import equity, perf  # noqa: E402
from portfolio.st_top20 import filter_trades  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
ANN = 252
SECTOR_OF = {p: g for g, pools in G5.items() for p in pools.split()}


def say(*a):
    print(*a, flush=True)


def pack(T, dates, label, target=0.10):
    R = pd.Series([x["r"] for x in T])
    wins, losses = R[R > 0], R[R <= 0]
    pnl, taken = equity(T, dates)
    vol = pnl.rolling(120, min_periods=60).std() * np.sqrt(ANN)
    kk = (target / vol).shift(1).clip(0.05, 8).fillna(0)
    leg = (pnl * kk).dropna()
    p = perf(leg)
    d = dict(label=label, trades=int(len(T)), taken=int(taken),
             prods=int(pd.Series([x["prod"] for x in T]).nunique()),
             win=round(float((R > 0).mean() * 100), 1),
             payoff=round(float(wins.mean() / abs(losses.mean())), 2),
             pf=round(float(wins.sum() / abs(losses.sum())), 2),
             exp=round(float(R.mean()), 3), sumR=round(float(R.sum()), 1),
             avg_days=round(float(np.mean([x["days"] for x in T])), 1),
             cagr=round(p["cagr"], 2), vol=round(p["vol"], 2), mdd=round(p["mdd"], 2),
             sharpe=round(p["sharpe"], 2), calmar=round(p["calmar"], 2),
             win_year=round(p["win_year"], 0), yearly=p["yearly"],
             why=pd.Series([x["why"] for x in T]).value_counts(normalize=True).mul(100).round(1).to_dict())
    say(f"[{label:22s}] 笔 {d['trades']:5d}(取 {d['taken']:4d}) 品种 {d['prods']:3d} 胜 {d['win']:5.1f}% "
        f"盈亏比 {d['payoff']:.2f} PF {d['pf']:.2f} 期望 {d['exp']:+.3f}R | 年化 {d['cagr']:5.2f}% "
        f"波动 {d['vol']:5.2f}% MDD {d['mdd']:6.2f}% Sharpe {d['sharpe']:.2f} 赢年 {d['win_year']:.0f}%")
    return d, leg


def main() -> None:
    data = load()
    SIGL, _ = build(data)
    dates = pd.DatetimeIndex(sorted(set().union(*[a["idx"] for a in data.values()])))
    px = pd.DataFrame({p: pd.Series(a["c"], index=a["idx"]) for p, a in data.items()}).sort_index()
    oi = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "oi"])
    oi["date"] = pd.to_datetime(oi["date"])
    oi["prod"] = oi["prod"].astype(str).str.upper()
    O = oi.pivot_table(index="date", columns="prod", values="oi", aggfunc="last").sort_index()
    O = O.reindex(columns=px.columns).reindex(px.index).ffill()
    liq = O.rolling(60, min_periods=30).mean()
    marks = pd.Series(px.index).groupby(pd.Series(px.index).dt.to_period("M")).max().tolist()

    T = trades_mask(data, SIGL, "T6", k=1.0, m=3.0, H=20)
    res = {}
    res["all80"], leg_all = pack(T, dates, "全部 80（对照）")
    for k in (2, 3, 4):
        m = build_memb(data, liq, marks, G5, k)
        TT = filter_trades(T, m, dates)
        res[f"g5x{k}"], leg = pack(TT, dates, f"5 组 × 前 {k}")
        if k == 3:
            leg.to_frame("ret").to_csv(OUT / "final5_daily.csv", encoding="utf-8-sig")
            pd.DataFrame([{kk: v for kk, v in x.items() if kk != "path"} for x in TT]) \
                .to_csv(OUT / "final5_trades.csv", index=False, encoding="utf-8-sig")
            m.to_csv(OUT / "final5_membership.csv", encoding="utf-8-sig")
            leg5 = leg

    # ---- TimesFM 结合（fc_panel 只覆盖 2026，所以只看 2026 年内）
    fc = pd.read_parquet(BASE / "tf_leg_lab/out/fc_panel.parquet")
    fc["date"] = pd.to_datetime(fc["date"])
    T26 = [x for x in T if pd.Timestamp(x["d0"]).year == 2026]
    res["y26_base"], _ = pack(T26, dates, "2026 基线")
    combos = {}
    for mdl in ("ft", "base"):
        for kind in ("dir5", "dir20", "vol_dn", "vol_low"):
            TT = []
            for t in T26:
                g = fc[(fc.model == mdl) & (fc["prod"] == t["prod"]) & (fc.date <= pd.Timestamp(t["d0"])) ]
                if g.empty:
                    continue
                r = g.iloc[-1]
                pred5, pred20 = r["h5"] - r["now"], r["h20"] - r["now"]
                ratio = r["rv_hat5"] / r["rv_now"] if r["rv_now"] > 0 else np.nan
                ok = {"dir5": pred5 > 0, "dir20": pred20 > 0,
                      "vol_dn": np.isfinite(ratio) and ratio < 1.0,
                      "vol_low": r["rv_hat5"] < r["rv_now"]}[kind]
                if ok:
                    TT.append(t)
            if len(TT) < 15:
                continue
            d, _ = pack(TT, dates, f"2026 + {mdl}·{kind}")
            combos[f"{mdl}_{kind}"] = d
    res["tf_combo"] = combos

    # 方向预测的 IC（周频、84 品种、2026）
    rows = []
    from scipy.stats import spearmanr
    for mdl in ("base", "ft"):
        x = fc[fc.model == mdl]
        for d, g in x.groupby("date"):
            fut = px.loc[d:].iloc[1:6]
            if len(fut) < 5:
                continue
            fwd = np.log(fut.iloc[-1] / px.loc[d])
            j = pd.DataFrame({"pred": g.set_index("prod")["h5"] - g.set_index("prod")["now"],
                              "fwd": fwd.reindex(g["prod"].values)}).dropna()
            if len(j) < 20:
                continue
            rows.append(dict(model=mdl, date=d, ic=spearmanr(j["pred"], j["fwd"]).statistic,
                             hit=float((np.sign(j["pred"]) == np.sign(j["fwd"])).mean() * 100)))
    D = pd.DataFrame(rows)
    res["tf_ic"] = {m: dict(n=int(len(g)), ic=round(float(g.ic.mean()), 4),
                            t=round(float(g.ic.mean() / g.ic.std(ddof=1) * np.sqrt(len(g))), 2),
                            hit=round(float(g.hit.mean()), 1)) for m, g in D.groupby("model")}
    say(f"[TimesFM 方向 IC] {res['tf_ic']}")

    (OUT / "final5_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT/'final5_summary.json'}")


if __name__ == "__main__":
    main()
