"""只用「流动性 + 趋势度」最好的 20 个品种，重跑短线策略（2026-12-06）。

怎么选（**全部用当时能看到的数据**，每月末重选一次）
    流动性  = 过去 60 日平均持仓量（OI）在 80 个品种里的排名
    趋势度  = 过去 250 日「效率比」ER = |净涨跌| ÷ 每日涨跌绝对值之和（越接近 1 越「走得直」）
    综合    = 两个排名相加，取最小的 20 个 → 下一个月只做这 20 个

对比口径
    A 全部 80 个（原版）
    B 滚动 top20（无未来信息）
    C 静态 top20（用全样本流动性+趋势度选，**有未来信息，只作上界参考**）

用法
    python -X utf8 -m portfolio.st_top20
产出
    portfolio/out/stx/top20.json / top20_daily.csv / membership.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.st_trend_stops import load, signals  # noqa: E402
from portfolio.st_long_filter import build, trades_mask  # noqa: E402
from portfolio.st_round2 import equity, perf, add_short_pullback, trades_for  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
ANN = 252


def say(*a):
    print(*a, flush=True)


def membership(data: dict) -> pd.DataFrame:
    """月末的 top20 名单（用当时可见的数据）。"""
    px = pd.DataFrame({p: pd.Series(a["c"], index=a["idx"]) for p, a in data.items()}).sort_index()
    oi = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "oi"])
    oi["date"] = pd.to_datetime(oi["date"])
    oi["prod"] = oi["prod"].astype(str).str.upper()
    O = oi.pivot_table(index="date", columns="prod", values="oi", aggfunc="last").sort_index()
    O = O.reindex(columns=px.columns).reindex(px.index).ffill()
    liq = O.rolling(60, min_periods=30).mean()
    net = (px / px.shift(250) - 1).abs()
    path = px.diff().abs().rolling(250, min_periods=120).sum()
    er = (net * px.shift(250) / px) / (path / px)          # 净变动/累计路径（都用比例）
    er = (net / (path / px)).replace([np.inf, -np.inf], np.nan)
    marks = pd.Series(px.index).groupby(pd.Series(px.index).dt.to_period("M")).max().tolist()
    rows = {}
    for d in marks:
        l = liq.loc[d].rank(ascending=False)
        e = er.loc[d].rank(ascending=False)
        sc = (l + e).dropna()
        if len(sc) < 25:
            continue
        rows[d] = list(sc.nsmallest(20).index)
    return pd.DataFrame({d: pd.Series(True, index=v) for d, v in rows.items()}).T.fillna(False)


def filter_trades(T: list, memb: pd.DataFrame, dates=None) -> list:
    """只保留「进场日在该品种的当期名单里」的交易（用交易自带的 d0，不再用 i_in）。"""
    md = memb.index
    out = []
    for t in T:
        d = pd.Timestamp(t["d0"])
        prior = md[md <= d]
        if not len(prior):
            continue
        if t["prod"] in memb.columns and bool(memb.loc[prior[-1], t["prod"]]):
            out.append(t)
    return out


def stats_block(T: list, dates, label: str) -> dict:
    R = pd.Series([x["r"] for x in T])
    wins, losses = R[R > 0], R[R <= 0]
    pnl, taken = equity(T, dates)
    vol = pnl.rolling(120, min_periods=60).std() * np.sqrt(ANN)
    kk = (0.10 / vol).shift(1).clip(0.05, 8).fillna(0)
    p = perf((pnl * kk).dropna())
    byp = pd.DataFrame([{"prod": x["prod"], "r": x["r"]} for x in T]).groupby("prod")["r"].mean()
    d = dict(label=label, trades=len(T), prods=int(pd.DataFrame([{"p": x["prod"]} for x in T])["p"].nunique()),
             win=round(float((R > 0).mean() * 100), 1),
             payoff=round(float(wins.mean() / abs(losses.mean())), 2),
             pf=round(float(wins.sum() / abs(losses.sum())), 2),
             exp=round(float(R.mean()), 3),
             cagr=round(p["cagr"], 2), vol=round(p["vol"], 2), mdd=round(p["mdd"], 2),
             sharpe=round(p["sharpe"], 2), calmar=round(p["calmar"], 2) if p["calmar"] == p["calmar"] else None,
             win_year=round(p["win_year"], 0), yearly=p["yearly"])
    d["neg_prods"] = int((byp < 0).sum())
    if len(T):
        df = pd.DataFrame([{k: v for k, v in x.items() if k != "path"} for x in T])
        d["avg_days"] = round(float(df["days"].mean()), 1)
        d["why"] = df["why"].value_counts(normalize=True).mul(100).round(1).to_dict()
    say(f"[{label:16s}] 笔 {d['trades']:5d} 品种 {d['prods']:3d} 胜 {d['win']:5.1f}% 盈亏比 {d['payoff']:.2f} "
        f"PF {d['pf']:.2f} 期望 {d['exp']:+.3f}R | 年化 {d['cagr']:5.2f}% 波动 {d['vol']:5.2f}% "
        f"MDD {d['mdd']:6.2f}% Sharpe {d['sharpe']:.2f} 赢年 {d['win_year']:.0f}% 负品种 {d['neg_prods']}")
    return d


def main() -> None:
    data = load()
    SIG = {p: add_short_pullback(signals(a, p), a) for p, a in data.items()}
    SIGL, _ = build(data)
    for p in SIG:
        SIGL[p]["pb_s"] = SIG[p]["pb_s"]
    dates = pd.DatetimeIndex(sorted(set().union(*[a["idx"] for a in data.values()])))
    memb = membership(data)
    memb.to_csv(OUT / "membership.csv", encoding="utf-8-sig")
    say(f"[名单] {memb.shape[0]} 个月 × 20 只；最后一个月：{list(memb.iloc[-1][memb.iloc[-1]].index)}")

    res = {}
    # T6 多单
    T = trades_mask(data, SIGL, "T6", k=1.0, m=3.0, H=20)
    res["T6_全部"] = stats_block(T, dates, "T6 全部80")
    res["T6_top20"] = stats_block(filter_trades(T, memb, dates), dates, "T6 滚动top20")
    # E 双向（k=1.0 m=2.0 H=10）
    TE = trades_for(data, SIG, ("pb", "pb_s"), 1.0, 2.0, 10)
    res["E_全部"] = stats_block(TE, dates, "E 全部80")
    res["E_top20"] = stats_block(filter_trades(TE, memb, dates), dates, "E 滚动top20")
    # 上界参考：静态 top20（全样本）
    liq = pd.DataFrame({p: pd.Series(a["v"], index=a["idx"]) for p, a in data.items()}).rolling(60).mean().iloc[-1]
    px = pd.DataFrame({p: pd.Series(a["c"], index=a["idx"]) for p, a in data.items()})
    er_full = ((px.iloc[-1] / px.shift(250).iloc[-1] - 1).abs() / (px.diff().abs().rolling(250).sum().iloc[-1] / px.iloc[-1]))
    sc = liq.rank(ascending=False) + er_full.rank(ascending=False)
    top20 = list(sc.dropna().nsmallest(20).index)
    say(f"[静态 top20] {top20}")
    Tm = [t for t in T if t["prod"] in top20]
    res["T6_static"] = stats_block(Tm, dates, "T6 静态top20*")
    (OUT / "top20.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")

    # 净值（对比）
    for key, TT in (("T6_all", T), ("T6_top20", filter_trades(T, memb, dates)),
                    ("E_top20", filter_trades(TE, memb, dates))):
        pnl, _ = equity(TT, dates)
        vol = pnl.rolling(120, min_periods=60).std() * np.sqrt(ANN)
        kk = (0.10 / vol).shift(1).clip(0.05, 8).fillna(0)
        (pnl * kk).dropna().to_frame("ret").to_csv(OUT / f"{key}_daily.csv", encoding="utf-8-sig")
    say(f"-> {OUT/'top20.json'}")


if __name__ == "__main__":
    main()
