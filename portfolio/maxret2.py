"""资金使用率优化：保证金上限约束下最大化收益（含闲置资金利息）。

模型
    e_i    = 各腿名义敞口 / 总资金（e 可以 >1，即加杠杆；Σ e_i 不必 =1）
    m_i    = 每 1 元名义占用的资金（卖方 0.25、趋势 0.12、套利 0.29、国债 0.03、cs 1.14）
    占用    = Σ m_i e_i   ≤ cap（保证金 + cs 的全额股票）
    闲置    = 1 − 占用 → 吃现金收益 y（逆回购/货基，默认 1.5%/年）
    日收益  = Σ e_i r_i + y/244 × 闲置
    Calmar  = 年化 / |最大回撤|（现金收益不增加波动 → 提高使用率会略微改善 Calmar）

用法：python -m portfolio.maxret2
产出：portfolio/out/maxret2.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"

CH = ["sv", "fut", "arb", "cs", "bond"]
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14, "bond": 0.03}
CASH_YIELD = 0.015


def say(*a):
    print(*a, flush=True)


def stat(r: pd.Series) -> dict:
    r = pd.Series(np.asarray(r, float))
    nav = (1 + r).cumprod()
    tot = nav.iloc[-1] - 1
    yrs = len(r) / 244
    ann = (1 + tot) ** (1 / yrs) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    return {"annual": float(ann), "vol": float(r.std() * np.sqrt(244)), "mdd": mdd,
            "calmar": float(ann / abs(mdd)), "sharpe": float(r.mean() / r.std() * np.sqrt(244))}


def ret_series(legs: pd.DataFrame, e, y: float = CASH_YIELD) -> pd.Series:
    e = np.asarray(e, float)
    risky = legs.values @ e
    margin = float(sum(MARGIN[k] * e[i] for i, k in enumerate(CH)))
    idle = max(0.0, 1.0 - margin)
    return pd.Series(risky + y / 244 * idle, index=legs.index), margin


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    legs = pd.read_parquet(OUT / "legs5.parquet")
    res = {"cash_yield": CASH_YIELD, "margin": MARGIN,
           "period": {"start": str(legs.index.min().date()), "end": str(legs.index.max().date()),
                      "days": int(len(legs))}}

    # ---- 1) 固定 mix × 保证金上限（看"能吃满多少敞口"）----
    mixes = {
        "Calmar≥2.0 档": [0.35, 0.40, 0.00, 0.20, 0.05],
        "Calmar≥2.2 档": [0.55, 0.30, 0.00, 0.10, 0.05],
        "Calmar≥2.5 档": [0.70, 0.15, 0.00, 0.10, 0.05],
        "Calmar≥3.0 档": [0.80, 0.05, 0.00, 0.10, 0.05],
        "ERC": None,
    }
    f = json.loads((OUT / "combine5.json").read_text(encoding="utf-8"))
    mixes["ERC"] = f["forms"]["ERC 等风险贡献"]["w"]

    say("=== 1) 固定 mix，按保证金上限放大敞口（含 1.5% 闲钱收益）===")
    tbl = {}
    for name, w in mixes.items():
        w = np.asarray(w, float)
        row = {}
        base = stat(ret_series(legs, w)[0])
        row["x1"] = {**base, "margin": float(sum(MARGIN[k] * w[i] for i, k in enumerate(CH)))}
        for cap in (0.60, 0.80, 0.95):
            m0 = row["x1"]["margin"]
            k = cap / m0
            r, mg = ret_series(legs, w * k)
            s = stat(r)
            row[f"cap{int(cap*100)}"] = {**s, "margin": float(mg), "k": float(k)}
            say(f"  {name:12s} cap{int(cap*100)}%: 敞口×{k:4.2f}  年化 {s['annual']*100:6.2f}%  "
                f"回撤 {s['mdd']*100:6.2f}%  Calmar {s['calmar']:4.2f}  占用 {mg*100:3.0f}%")
        tbl[name] = row
    res["by_cap"] = tbl

    # ---- 2) 全局优化：保证金 ≤ cap、Calmar ≥ 2 下的最大年化 ----
    say("\n=== 2) 自由优化（敞口 5% 网格，保证金 ≤ cap，Calmar ≥ 2）===")
    step = 0.05
    grid = np.arange(0, 3.01, step)          # 单腿敞口最多 3 倍
    best = {}
    for cap in (0.60, 0.80, 0.95):
        best[cap] = None
        for e_sv in grid:
            m_sv = e_sv * MARGIN["sv"]
            if m_sv > cap:
                continue
            for e_fut in grid:
                m_f = m_sv + e_fut * MARGIN["fut"]
                if m_f > cap:
                    continue
                for e_bond in grid:
                    m_b = m_f + e_bond * MARGIN["bond"]
                    if m_b > cap:
                        continue
                    for e_cs in np.arange(0, 1.51, step):
                        m_c = m_b + e_cs * MARGIN["cs"]
                        if m_c > cap:
                            continue
                        e_arb = 0.0        # 套利腿 Calmar 最差、占用最高，优化里基本不会被选
                        m_tot = m_c + e_arb * MARGIN["arb"]
                        if m_tot > cap:
                            continue
                        e = np.array([e_sv, e_fut, e_arb, e_cs, e_bond])
                        r, mg = ret_series(legs, e)
                        s = stat(r)
                        if s["calmar"] < 2.0:
                            continue
                        if best[cap] is None or s["annual"] > best[cap]["annual"]:
                            best[cap] = {**s, "e": e.tolist(), "margin": float(mg)}
        b = best[cap]
        if b:
            say(f"  cap{int(cap*100)}%: 年化 {b['annual']*100:6.2f}% 回撤 {b['mdd']*100:6.2f}% "
                f"Calmar {b['calmar']:4.2f} Sharpe {b['sharpe']:4.2f} 占用 {b['margin']*100:3.0f}% | "
                f"敞口 sv {b['e'][0]:.2f} fut {b['e'][1]:.2f} cs {b['e'][3]:.2f} bond {b['e'][4]:.2f}")
    res["optimized"] = {str(k): v for k, v in best.items() if v}

    # ---- 3) 闲钱收益的贡献 ----
    say("\n=== 3) 闲钱收益的贡献（Calmar≥2.5 档 × 保证金 80%）===")
    w = np.asarray(mixes["Calmar≥2.5 档"], float)
    k = 0.80 / float(sum(MARGIN[c] * w[i] for i, c in enumerate(CH)))
    for y in (0.0, 0.015, 0.025):
        r, mg = ret_series(legs, w * k, y)
        s = stat(r)
        say(f"  现金收益 {y*100:.1f}%: 年化 {s['annual']*100:6.2f}% 波动 {s['vol']*100:5.2f}% "
            f"回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:4.2f}")
        res.setdefault("cash_effect", {})[f"{y:.3f}"] = {**s, "k": float(k), "margin": float(mg)}

    # ---- 4) 同一敞口下"只放大低保证金腿" vs "等比放大" ----
    say("\n=== 4) 放大方式对比（总保证金都压到 80%）===")
    # (a) 等比放大 Calmar≥2.5 档
    s_a = res["by_cap"]["Calmar≥2.5 档"]["cap80"]
    say(f"  等比放大      : 年化 {s_a['annual']*100:6.2f}% 回撤 {s_a['mdd']*100:6.2f}% Calmar {s_a['calmar']:4.2f}")
    # (b) 只放大卖方/国债（低保证金），趋势/cs 不动
    e_b = np.array([0.70, 0.15, 0.0, 0.10, 0.05]) * 1.0
    for _ in range(200):                      # 逐步抬 sv 与 bond 直到保证金 80%
        trial = e_b.copy()
        trial[0] *= 1.02
        trial[4] *= 1.04
        if float(sum(MARGIN[c] * trial[i] for i, c in enumerate(CH))) > 0.80:
            break
        e_b = trial
    r_b, mg_b = ret_series(legs, e_b)
    s_b = stat(r_b)
    say(f"  只放大低保证金腿: 年化 {s_b['annual']*100:6.2f}% 回撤 {s_b['mdd']*100:6.2f}% "
        f"Calmar {s_b['calmar']:4.2f} 占用 {mg_b*100:3.0f}% | 敞口 sv {e_b[0]:.2f} bond {e_b[4]:.2f}")
    res["scale_method"] = {"proportional": s_a, "cheap_margin_only": {**s_b, "e": e_b.tolist(),
                                                                     "margin": float(mg_b)}}

    (OUT / "maxret2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    say("\n->", OUT / "maxret2.json")


if __name__ == "__main__":
    main()
