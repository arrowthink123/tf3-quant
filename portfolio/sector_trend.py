"""商品趋势腿：分板块（2026-12-05）。

为什么要拆
    现在 27 个品种「一锅炒」、等风险配权：单品种 1/27，但板块之间极不对称
    （农产品 8 个品种共享 30% 风险，贵金属 2 个品种只有 7%）。
    板块轮动时（黑色崩、农产涨），这种配权既没有板块判断，也没有板块风险预算。

做法
    · 板块等风险：每个板块先拿 1/S 的风险预算，板块内部按 1/σ 等风险；
    · 对照：现行「产品级等风险」（27 个品种各 1/27）；
    · 两条都缩放到 10% 年化波动，比较 4 年（2022-08~2026-11）与 20 年（2005-2026）。

产出
    portfolio/out/sector_trend.json / sector_legs.parquet
用法
    python -X utf8 -m portfolio.sector_trend
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.trend_top10 import load, marks_of  # noqa: E402

OUT = BASE / "portfolio" / "out"
ANN = 252
TARGET_VOL = 0.10
SECTORS = {
    "黑色建材": ["RB", "HC", "J", "SA"],
    "有色": ["CU", "AL", "ZN", "AO"],
    "贵金属": ["AU", "AG"],
    "能化": ["SC", "TA", "MA", "RU", "BR", "BZ", "PL"],
    "农产品": ["Y", "P", "OI", "RM", "CF", "SR", "PK", "LH"],
    "新能源": ["LC"],
    "航运": ["EC"],
}


def say(*a):
    print(*a, flush=True)


def perf(r) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 30:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(cagr=round(cagr * 100, 2), vol=round(float(r.std() * np.sqrt(ANN)) * 100, 2),
                mdd=round(mdd * 100, 2),
                calmar=round(cagr * 100 / abs(mdd * 100), 2) if mdd < 0 else np.nan,
                worst_yr=round(float(yr.min() * 100), 2), days=len(r))


def build(pnl, px, marks, mode="product", min_live=60):
    rows = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        keep, sds = [], {}
        for c in pnl.columns:
            if c not in px.columns:
                continue
            live = px[c].loc[:d].dropna()
            if len(live) < max(1, min_live):
                continue
            sd = float(pnl[c].reindex(live.index).tail(126).std())
            if sd > 0 and np.isfinite(sd):
                keep.append(c)
                sds[c] = sd
        if not keep:
            continue
        if mode == "product":
            w = pd.Series(1.0, index=keep) / len(keep)
        else:
            # 板块等风险：板块先各占 1/S，板块内等风险
            sec = {}
            for c in keep:
                s = next((k for k, v in SECTORS.items() if c in v), "其他")
                sec.setdefault(s, []).append(c)
            w = pd.Series(0.0, index=keep)
            for s, cs in sec.items():
                w[cs] = 1.0 / len(sec) / len(cs)
        seg = pnl[keep].loc[(pnl.index > d) & (pnl.index <= nxt)]
        if len(seg) == 0:
            continue
        z = seg.div(pd.Series(sds), axis=1).fillna(0.0)
        rows.append(z.mul(w, axis=1).sum(axis=1))
    raw = pd.concat(rows).sort_index()
    vol = raw.rolling(252, min_periods=120).std() * np.sqrt(ANN)
    k = (TARGET_VOL / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(1e-4, 1e4)
    return (raw * k).dropna()


def sector_legs(pnl, px, marks, min_live=60):
    """每个板块单独做一条腿（板块内等风险 + 10% 波动目标），用于看相关性。"""
    out = {}
    for s, cs in SECTORS.items():
        cols = [c for c in cs if c in pnl.columns and c in px.columns]
        if len(cols) < 1:
            continue
        sub = pnl[cols]
        out[s] = build(sub, px, marks, mode="product", min_live=min_live)
    return out


def main() -> None:
    pnl, px, legs = load()
    idx = legs.index
    marks_4y = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2022-01-01")]
    marks_20y = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2005-06-01")]

    row = {}
    for mode, nm in (("product", "产品级等风险（现行）"), ("sector", "板块等风险（新）")):
        for tag, marks in (("4y", marks_4y), ("20y", marks_20y)):
            leg = build(pnl, px, marks, mode=mode)
            if tag == "4y":
                leg = leg.reindex(idx).dropna()
            row[f"{nm} · {tag}"] = perf(leg)
            if tag == "4y":
                row[f"{nm} · leg"] = leg
            say(f"[{nm} · {tag}] {row[f'{nm} · {tag}']}")

    S = sector_legs(pnl, px, marks_4y)
    Sdf = pd.DataFrame({k: v.reindex(idx) for k, v in S.items()})
    Sdf.to_parquet(OUT / "sector_legs.parquet")
    stats = {k: perf(Sdf[k]) for k in Sdf.columns}
    say("\n=== 各板块腿（2022-08~2026-11，10% 波动目标）===")
    for k, v in stats.items():
        say(f"  {k:5s} {v}")
    C = Sdf.corr()
    say("\n板块间相关性：")
    say(C.round(2).to_string())

    # ---------- 组合影响
    L = pd.read_parquet(OUT / "legs5_all_volfull.parquet")
    L.index = pd.to_datetime(L.index)
    sp = pd.read_parquet(OUT / "spread_legs.parquet")["T-TS"].reindex(L.index).fillna(0.0)
    cur = row["产品级等风险（现行） · leg"].reindex(L.index).fillna(0.0)
    new = row["板块等风险（新） · leg"].reindex(L.index).fillna(0.0)
    MARG = dict(sv=0.25, arb=0.29, cs=1.14, trend=0.12, volL=0.0, spread=0.05)
    VOLCAP, TARGET, HARD, SVCAP, ARBCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.65, 0.015

    def combo(nm, trend_leg, w):
        X = L.copy()
        X["trend"] = trend_leg
        X["spread"] = sp
        r = sum(X[k] * w[k] for k in w)
        vol = float(r.std() * np.sqrt(ANN))
        occ = sum(w[k] * MARG.get(k, 0.15) for k in w)
        k_sv = SVCAP / (w["sv"] * MARG["sv"]) if w.get("sv", 0) > 0 else np.inf
        k_arb = ARBCAP / (w["arb"] * MARG["arb"]) if w.get("arb", 0) > 0 else np.inf
        k = min(VOLCAP / vol, TARGET / occ, k_sv, k_arb, HARD / occ)
        rr = r * k + (1 - min(k * occ, 1)) * CASH / ANN
        p = perf(rr)
        p.update(k=round(k, 2), occ=round(occ * k * 100, 1))
        say(f"[{nm}] k={p['k']:.2f} 占用 {p['occ']}% 年化 {p['cagr']}% 波动 {p['vol']}% "
            f"MDD {p['mdd']}% Calmar {p['calmar']}")
        return p

    W0 = {"sv": .55, "arb": .10, "cs": .10, "trend": .10, "volL": .10, "spread": .05}
    W1 = {"sv": .55, "arb": .10, "cs": .10, "trend": .15, "volL": .10, "spread": .05}
    out = {}
    out["现行为产品级趋势（推荐档 B+价差）"] = combo("现有组合", cur, W0)
    out["趋势腿换成板块等风险"] = combo("板块等风险 trend", new, W0)
    out["板块等风险 + 趋势 15%"] = combo("板块等风险 trend15", new, W1)

    (OUT / "sector_trend.json").write_text(json.dumps(
        dict(compare={k: v for k, v in row.items() if not k.endswith(" · leg")},
             sectors=stats, corr=C.round(3).to_dict(), portfolio=out), ensure_ascii=False, indent=1), "utf-8")
    say(f"\n-> {OUT/'sector_trend.json'}")


if __name__ == "__main__":
    main()
