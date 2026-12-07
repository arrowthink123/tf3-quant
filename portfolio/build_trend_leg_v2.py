"""P1：趋势腿「新品种半仓」+ 单腿风险上限 45%（2026-12-05）。

问题
    ① 27 个品种里 9 个是 2019 年后上市，2023 年的超额几乎全靠它们（上市 <2 年）；
    ② 趋势腿在组合里只占 15% 权重，却贡献 **58%** 的风险 —— 风险预算严重失衡。

做法
    ① 新品种（在价格表里 < 504 个交易日）**权重减半**，其余等风险；
    ② 组合层面加一条「单腿风险贡献 ≤ 45%」的约束：超了就按比例降该腿权重（不再加杠杆，
       把腾出来的权重按原有相对比例分给其它腿）。

产出
    portfolio/out/legs_trend_half.parquet   半仓趋势腿
    portfolio/out/legs5_half.parquet        五腿（sv/arb/cs/trend/volL，volL 用全历史重算版）
    portfolio/out/trend_half_stats.json     4 年/20 年 + 风险贡献 + 组合结果
用法
    python -X utf8 -m portfolio.build_trend_leg_v2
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
NEW_DAYS = 504          # 上市不足 2 年 → 半仓
NEW_SCALE = 0.5


def say(*a):
    print(*a, flush=True)


def build(px, pnl, marks, min_live=60, new_days=NEW_DAYS, new_scale=NEW_SCALE):
    """月度选品 + 等风险配权；新品种（上市 < new_days）权重 × new_scale。"""
    rows = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        keep, sds, live_n = [], {}, {}
        for c in pnl.columns:
            if c not in px.columns:
                continue
            live = px[c].loc[:d].dropna()
            if len(live) < max(1, min_live):
                continue
            h = pnl[c].reindex(live.index).tail(126)
            sd = float(h.std())
            if sd > 0 and np.isfinite(sd):
                keep.append(c)
                sds[c] = sd
                live_n[c] = len(live)
        if not keep:
            continue
        w = pd.Series(1.0, index=keep)
        newm = pd.Series([live_n[c] < new_days for c in keep], index=keep)
        w[newm] = new_scale
        w = w / w.sum()
        seg = pnl[keep].loc[(pnl.index > d) & (pnl.index <= nxt)]
        if len(seg) == 0:
            continue
        z = seg.div(pd.Series(sds), axis=1).fillna(0.0)
        rows.append(z.mul(w, axis=1).sum(axis=1))
    raw = pd.concat(rows).sort_index()
    vol = raw.rolling(252, min_periods=120).std() * np.sqrt(ANN)
    k = (TARGET_VOL / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(1e-4, 1e4)
    return (raw * k).dropna()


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
                worst_yr=round(float(yr.min() * 100), 2))


def risk_share(R: pd.DataFrame, w: dict) -> pd.Series:
    r = sum(R[k] * w[k] for k in w)
    contrib = {k: float(np.cov(R[k], r)[0, 1] * w[k]) for k in w}
    tot = sum(contrib.values())
    return pd.Series({k: v / tot * 100 for k, v in contrib.items()}).sort_values(ascending=False)


def cap_risk(R: pd.DataFrame, w: dict, cap=0.45, iters=40) -> dict:
    """单腿风险贡献 ≤ cap：超了就降该腿权重，腾出的按比例分给其余腿。"""
    w = dict(w)
    for _ in range(iters):
        rs = risk_share(R, w)
        worst, share = rs.index[0], rs.iloc[0]
        if share <= cap * 100 + 1e-6:
            break
        cut = w[worst] * (1 - (cap * 100) / share) * 1.05
        w[worst] -= cut
        rest = [k for k in w if k != worst]
        tot = sum(w[k] for k in rest)
        for k in rest:
            w[k] += cut * w[k] / tot if tot > 0 else cut / len(rest)
    return w


def main() -> None:
    pnl, px, legs = load()
    idx = legs.index
    marks_4y = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2022-01-01")]
    marks_20y = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2005-06-01")]

    old = legs["trend"] if "trend" in legs.columns else pd.read_parquet(OUT / "legs_trend.parquet")["trend"]
    old.index = pd.to_datetime(old.index)
    half = build(px, pnl, marks_4y).reindex(idx)
    if half.isna().any():
        raise SystemExit(f"半仓趋势腿缺 {int(half.isna().sum())} 天")
    half.to_frame("trend").to_parquet(OUT / "legs_trend_half.parquet")

    st = {"4y": {"old": perf(old.reindex(idx)), "half": perf(half)},
          "20y": {"old": perf(build(px, pnl, marks_20y, new_scale=1.0)),
                  "half": perf(build(px, pnl, marks_20y))}}
    say("=== 趋势腿 4 年（2022-08~2026-11）===")
    say(json.dumps(st["4y"], ensure_ascii=False, indent=1))
    say("=== 趋势腿 20 年（2005-07~2026-11）===")
    say(json.dumps(st["20y"], ensure_ascii=False, indent=1))

    # ---------- 五腿（volL 用全历史重算版）
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    D = pd.read_parquet(OUT / "vol_long_full_daily.parquet")
    volL = D["iv09"].reindex(L.index).fillna(0.0)
    volL = volL * (L["volL"].std() / volL.std())        # 与旧 volL 同波动，权重可比
    L5 = pd.DataFrame({"sv": L["sv"], "arb": L["arb"], "cs": L["cs"],
                       "trend": half.reindex(L.index), "volL": volL})
    L5.to_parquet(OUT / "legs5_half.parquet")

    MARG = dict(sv=0.25, arb=0.29, cs=1.14, trend=0.12, volL=0.0)
    VOLCAP, TARGET, HARD, SVCAP, ARBCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.65, 0.015

    def capital(nm, w):
        r = sum(L5[k] * w[k] for k in w)
        vol = float(r.std() * np.sqrt(ANN))
        occ = sum(w[k] * MARG[k] for k in w)
        k = min(VOLCAP / vol, TARGET / occ, SVCAP / (w.get("sv", 0) * MARG["sv"]),
                ARBCAP / (w.get("arb", 0) * MARG["arb"]), HARD / occ)
        rr = r * k + (1 - min(k * occ, 1)) * CASH / ANN
        p = perf(rr)
        p.update(k=round(k, 2), occ=round(occ * k * 100, 1))
        rs = risk_share(L5[w.keys()], w)
        p["risk"] = {kk: round(v, 1) for kk, v in rs.items()}
        say(f"[{nm}] 权重 {({k2: round(v, 3) for k2, v in w.items()})}")
        say(f"     k={p['k']} 占用 {p['occ']}% 年化 {p['cagr']}% 波动 {p['vol']}% "
            f"MDD {p['mdd']}% Calmar {p['calmar']}  风险贡献 {p['risk']}")
        return p

    base_w = {"sv": .60, "arb": .15, "cs": .10, "trend": .15}
    mix_w = {"sv": .55, "arb": .15, "cs": .10, "trend": .10, "volL": .10}
    res = {}
    res["现行 60/15/10/15（旧趋势腿）"] = capital("现行（旧 trend）",
                                                {**{k: v for k, v in base_w.items()}})
    # 用旧趋势腿替换回去做对照
    L5_old = L5.copy()
    L5_old["trend"] = old.reindex(L.index)
    L5_save, L5 = L5, L5_old
    res["现行 60/15/10/15（旧趋势腿）"] = capital("现行（旧 trend）", base_w)
    L5 = L5_save
    res["60/15/10/15（半仓趋势）"] = capital("半仓 trend", base_w)
    res["55/15/10/10/10（半仓 + 买跨 10%）"] = capital("半仓 + 买跨10%", mix_w)
    w_cap = cap_risk(L5[list(base_w)], base_w, cap=0.45)
    res["风险上限 45%（半仓趋势）"] = capital("风险上限45%", w_cap)
    (OUT / "trend_half_stats.json").write_text(
        json.dumps(dict(legs=st, portfolio=res), ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT/'trend_half_stats.json'}  {OUT/'legs5_half.parquet'}")


if __name__ == "__main__":
    main()
