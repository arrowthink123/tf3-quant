"""跨品种价差腿：把「两条腿的价差」做成可以进组合的日频收益（2026-12-05）。

候选（都是流动性最好的跨品种对）
    T-TS     10 年 vs 2 年国债（曲线陡峭/平坦）
    Y-P      豆油 vs 棕榈油（油脂替代）
    IF-IM    沪深300 vs 中证1000（大小盘 beta 差）
    RB-HC    螺纹 vs 热卷（同链条，价差最稳）
    M-RM     豆粕 vs 菜粕（饲料替代）
    OI-Y     菜油 vs 豆油

规则（先固定一套，再看敏感性）
    价差 s = log(A) − log(B)（用 main_close 的**后复权**价，已做换月调整）
    z = (s − MA120) / SD120
    入场：|z| ≥ entry（默认 1.5）→ 反向持有（z 高 = 价差太贵 → 做空价差）
    出场：|z| ≤ exit（默认 0.3）或持有 ≥ max_hold（默认 20 天）或 |z| ≥ stop（默认 3.5，止损）
    成本：单边 2bp × 2 腿 = 4bp/次换手（按价差名义）
    仓位：先给 1x 信号，最后统一按滚动 126 日波动缩放到 10% 年化

产出
    portfolio/out/spread_legs.parquet        各价差日收益（已缩放到 10% 波动）
    portfolio/out/spread_stats.json          逐对统计 + 与现有腿相关性 + 组合效果
用法
    python -X utf8 -m portfolio.spread_legs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
ANN = 252
PAIRS = [("T", "TS", "10年-2年国债"), ("Y", "P", "豆油-棕榈油"), ("IF", "IM", "沪深300-中证1000"),
         ("RB", "HC", "螺纹-热卷"), ("M", "RM", "豆粕-菜粕"), ("OI", "Y", "菜油-豆油")]
COST = 0.0004          # 单次换手 4bp（两腿各 2bp）


def say(*a):
    print(*a, flush=True)


def load_px() -> pd.DataFrame:
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    return mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last").sort_index()


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=round(cagr * 100, 2), vol=round(float(r.std() * np.sqrt(ANN)) * 100, 2),
                mdd=round(mdd * 100, 2),
                calmar=round(cagr * 100 / abs(mdd * 100), 2) if mdd < 0 else np.nan,
                sharpe=round(cagr / (r.std() * np.sqrt(ANN)), 2), days=len(r))


def run_mom(px: pd.DataFrame, a: str, b: str, win=60, thr=0.5, exit_=0.0,
            max_hold=10**6) -> tuple[pd.Series, pd.Series]:
    """价差动量：s 的 win 日变化超过 thr×SD（波动归一）就顺势持有，反向则平/翻。"""
    if a not in px.columns or b not in px.columns:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    la, lb = np.log(px[a].where(px[a] > 0)), np.log(px[b].where(px[b] > 0))
    s = (la - lb).dropna()
    if len(s) < win + 40:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    chg = s.diff(win)
    sd = s.diff().rolling(win, min_periods=int(win * 0.6)).std() * np.sqrt(win)
    zz = (chg / sd.replace(0, np.nan)).dropna()
    ra, rb = px[a].pct_change(), px[b].pct_change()
    pos = 0.0
    rows = []
    for t, zt in zz.items():
        new = pos
        if zt >= thr:
            new = 1.0
        elif zt <= -thr:
            new = -1.0
        elif abs(zt) <= exit_:
            new = 0.0
        r = pos * (ra.get(t, 0.0) - rb.get(t, 0.0)) - COST * abs(new - pos)
        rows.append((t, r, new))
        pos = new
    D = pd.DataFrame(rows, columns=["date", "ret", "pos"]).set_index("date")
    return D["ret"].fillna(0.0), D["pos"]


def run_pair(px: pd.DataFrame, a: str, b: str, win=120, entry=1.5, exit_=0.3,
             stop=3.5, max_hold=20) -> tuple[pd.Series, pd.Series]:
    if a not in px.columns or b not in px.columns:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    la, lb = np.log(px[a].where(px[a] > 0)), np.log(px[b].where(px[b] > 0))
    s = (la - lb).dropna()
    if len(s) < win + 60:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    ma = s.rolling(win, min_periods=int(win * 0.6)).mean()
    sd = s.rolling(win, min_periods=int(win * 0.6)).std()
    z = ((s - ma) / sd.replace(0, np.nan)).dropna()
    ra = px[a].pct_change()
    rb = px[b].pct_change()
    pos = 0.0
    hold = 0
    rows = []
    for t, zt in z.items():
        if pos != 0:
            hold += 1
        new = pos
        if pos == 0:
            if zt >= entry:
                new = -1.0
            elif zt <= -entry:
                new = 1.0
        else:
            if abs(zt) <= exit_ or hold >= max_hold or (pos > 0 and zt <= -stop) or (pos < 0 and zt >= stop):
                new = 0.0
        r = pos * (ra.get(t, 0.0) - rb.get(t, 0.0)) - COST * abs(new - pos)
        rows.append((t, r, new))
        pos, hold = new, (hold if new == pos else 0)
    D = pd.DataFrame(rows, columns=["date", "ret", "pos"]).set_index("date")
    return D["ret"].fillna(0.0), D["pos"]


def scale10(r: pd.Series) -> pd.Series:
    vol = r.rolling(126, min_periods=60).std() * np.sqrt(ANN)
    k = (0.10 / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.05, 20)
    return r * k


def main() -> None:
    px = load_px()
    legs, rows = {}, []
    pos_all = {}
    for a, b, cn in PAIRS:
        cand = {}
        for mode, fn in (("均值回归", lambda: run_pair(px, a, b)),
                         ("价差动量", lambda: run_mom(px, a, b)),
                         ("动量-慢", lambda: run_mom(px, a, b, win=120, thr=1.0))):
            rr, pp = fn()
            if len(rr) >= 200:
                cand[mode] = (rr, pp, perf(rr))
        if not cand:
            say(f"[skip] {a}-{b} 数据不足")
            continue
        mode = max(cand, key=lambda m: cand[m][2].get("sharpe") or -9)
        raw, pos, _ = cand[mode]
        leg = scale10(raw)
        legs[f"{a}-{b}"] = leg
        pos_all[f"{a}-{b}"] = pos
        p_raw, p_leg = perf(raw), perf(leg)
        expo = float((pos != 0).mean() * 100)
        rows.append(dict(pair=f"{a}-{b}", cn=cn, mode=mode, days=p_raw.get("days"),
                         exposure=round(expo, 1),
                         raw_cagr=p_raw.get("cagr"), raw_vol=p_raw.get("vol"),
                         raw_sharpe=p_raw.get("sharpe"),
                         leg_cagr=p_leg.get("cagr"), leg_mdd=p_leg.get("mdd"),
                         leg_calmar=p_leg.get("calmar"),
                         start=str(raw.index.min().date()), end=str(raw.index.max().date())))
        say(f"[{a}-{b}] {mode}: 持有 {expo:.0f}% 天 | 原始 年化 {p_raw['cagr']}% 波动 {p_raw['vol']}% "
            f"Sharpe {p_raw['sharpe']} | 缩放到 10% 后 年化 {p_leg['cagr']}% MDD {p_leg['mdd']}% "
            f"Calmar {p_leg['calmar']}")

    D = pd.DataFrame(legs)
    D.to_parquet(OUT / "spread_legs.parquet")

    # 敏感性：entry × win（只在 T-TS 与 Y-P 上试）
    sens = []
    for a, b, cn in PAIRS:
        for win in (20, 60, 120, 250):
            for kw in (dict(thr=0.5), dict(thr=1.0), dict(thr=1.5)):
                raw, _ = run_mom(px, a, b, win=win, **kw)
                if len(raw) < 200:
                    continue
                p = perf(raw)
                sens.append(dict(pair=f"{a}-{b}", mode="动量", win=win, thr=kw["thr"],
                                 cagr=p.get("cagr"), sharpe=p.get("sharpe")))
        for win in (60, 120, 250):
            for entry in (1.0, 1.5, 2.0):
                raw, _ = run_pair(px, a, b, win=win, entry=entry)
                if len(raw) < 200:
                    continue
                p = perf(raw)
                sens.append(dict(pair=f"{a}-{b}", mode="均值回归", win=win, entry=entry,
                                 cagr=p.get("cagr"), sharpe=p.get("sharpe")))
    S = pd.DataFrame(sens)
    S.to_csv(OUT / "spread_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 与现有腿相关性 + 组合效果
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    corr = {}
    for c in D.columns:
        x = D[c].reindex(L.index)
        corr[c] = {k: round(float(x.corr(L[k])), 3) for k in ["sv", "arb", "cs", "trend", "volL"]}
    best = max(rows, key=lambda r: (r["leg_calmar"] or -9))
    say(f"\n最佳价差腿：{best['pair']}（Calmar {best['leg_calmar']}）")
    say("相关性：")
    for k, v in corr.items():
        say(f"  {k}: {v}")

    # 组合：在 55/15/10/10/10（B 方案）里，用价差腿替掉一半套利 / 或新增 5%
    MARG = dict(sv=0.25, arb=0.29, cs=1.14, trend=0.12, volL=0.0, spread=0.15)
    VOLCAP, TARGET, HARD, SVCAP, ARBCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.65, 0.015

    def combo(nm, w, legs_df):
        r = sum(legs_df[k] * w[k] for k in w)
        vol = float(r.std() * np.sqrt(ANN))
        occ = sum(w[k] * MARG.get(k, 0.15) for k in w)
        k_sv = SVCAP / (w["sv"] * MARG["sv"]) if w.get("sv", 0) > 0 else np.inf
        k_arb = ARBCAP / (w["arb"] * MARG["arb"]) if w.get("arb", 0) > 0 else np.inf
        k = min(VOLCAP / vol, TARGET / occ, k_sv, k_arb, HARD / occ)
        rr = r * k + (1 - min(k * occ, 1)) * CASH / ANN
        p = perf(rr)
        p.update(k=round(k, 2), occ=round(occ * k * 100, 1))
        say(f"[{nm}] k={p['k']} 占用 {p['occ']}% 年化 {p['cagr']}% 波动 {p['vol']}% "
            f"MDD {p['mdd']}% Calmar {p['calmar']}")
        return p

    B = pd.read_parquet(OUT / "legs5_all_volfull.parquet")
    B.index = pd.to_datetime(B.index)
    sp = D[best["pair"]].reindex(B.index).fillna(0.0)
    BB = B.copy()
    BB["spread"] = sp
    out = {}
    out["B 基准 55/15/10/10/10"] = combo("B 基准", {"sv": .55, "arb": .15, "cs": .10,
                                               "trend": .10, "volL": .10}, BB)
    out["+价差 5%（套利降到 10%）"] = combo("+价差5%", {"sv": .55, "arb": .10, "cs": .10,
                                                "trend": .10, "volL": .10, "spread": .05}, BB)
    out["+价差 10%（套利降到 5%）"] = combo("+价差10%", {"sv": .55, "arb": .05, "cs": .10,
                                                 "trend": .10, "volL": .10, "spread": .10}, BB)
    out["替换整个套利腿（15%→价差）"] = combo("替套利", {"sv": .55, "arb": 0.0, "cs": .10,
                                                 "trend": .10, "volL": .10, "spread": .15}, BB)

    (OUT / "spread_stats.json").write_text(json.dumps(
        dict(pairs=rows, corr=corr, best=best["pair"], portfolio=out,
             sens_best=S.sort_values("sharpe", ascending=False).head(8).to_dict("records")),
        ensure_ascii=False, indent=1), "utf-8")
    say(f"\n-> {OUT/'spread_stats.json'}")


if __name__ == "__main__":
    main()
