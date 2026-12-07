"""C 方案 · 资金饱满版：定义、测算与资金阶梯。

配置（按保证金占用 85% 校准，cs 敞口 5%）
    卖方 e=2.45 / 趋势 e=1.40 / 套利 0 / cs e=0.05 / 国债 e=0.40
小资金版（总资金 1 亿，cs 必须 ≥2400 万 → e=0.24）：卖方 1.65 / 趋势 1.30 / 国债 0.25

用法：python -m portfolio.plan_c
产出：portfolio/out/plan_c.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"

CH = ["sv", "fut", "arb", "cs", "bond"]
NAME = {"sv": "期权卖方", "fut": "期货趋势", "arb": "期权套利",
        "cs": "中证1000 选股+IM对冲", "bond": "国债趋势"}
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14, "bond": 0.03}
CASH_YIELD = 0.015

PLANS = {
    "C-饱满版（85% 占用，总资金 ≥5 亿）": {
        "e": {"sv": 2.45, "fut": 1.40, "arb": 0.0, "cs": 0.05, "bond": 0.40}},
    "C-饱满版·1 亿资金（cs 顶格 2400 万）": {
        "e": {"sv": 1.65, "fut": 1.30, "arb": 0.0, "cs": 0.24, "bond": 0.25}},
    "A-均衡饱满（83% 占用）": {
        "e": {"sv": 2.60, "fut": 0.90, "arb": 0.0, "cs": 0.05, "bond": 0.60}},
    "A2-均衡饱满（92% 占用，主推）": {
        "e": {"sv": 2.90, "fut": 1.00, "arb": 0.0, "cs": 0.05, "bond": 0.65}},
    "C-适中版（70% 占用）": {
        "e": {"sv": 2.00, "fut": 1.15, "arb": 0.0, "cs": 0.05, "bond": 0.35}},
    "对照：目前 30% 占用版": {
        "e": {"sv": 0.70, "fut": 0.15, "arb": 0.0, "cs": 0.10, "bond": 0.05}},
}


def say(*a):
    print(*a, flush=True)


def stat(r: pd.Series) -> dict:
    r = pd.Series(np.asarray(r, float), index=getattr(r, "index", None))
    nav = (1 + r).cumprod()
    tot = nav.iloc[-1] - 1
    yrs = len(r) / 244
    ann = (1 + tot) ** (1 / yrs) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {"total": float(tot), "annual": float(ann), "vol": float(r.std() * np.sqrt(244)),
            "mdd": mdd, "calmar": float(ann / abs(mdd)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)),
            "worst_day": float(r.min()), "worst_month": float(m.min()),
            "best_month": float(m.max()), "pct_pos_month": float((m > 0).mean())}


def series(legs: pd.DataFrame, e: dict, y: float = CASH_YIELD):
    ex = np.array([e[c] for c in CH], float)
    mg = float(sum(MARGIN[c] * e[c] for c in CH))
    r = legs.values @ ex + y / 244 * max(0.0, 1 - mg)
    return pd.Series(r, index=legs.index), ex, mg


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    legs = pd.read_parquet(OUT / "legs5.parquet")
    leg_stat = {c: stat(legs[c]) for c in CH}
    res = {"period": {"start": str(legs.index.min().date()), "end": str(legs.index.max().date()),
                      "days": int(len(legs))},
           "legs": leg_stat, "margin": MARGIN, "cash_yield": CASH_YIELD, "plans": {}}

    rng = np.random.default_rng(13)
    for name, cfg in PLANS.items():
        r, ex, mg = series(legs, cfg["e"])
        s = stat(r)
        # 收益贡献与风险贡献（含相关）
        contrib, risk_c = {}, {}
        cov = legs.cov().values * 244
        w = ex
        port_var = float(w @ cov @ w) if hasattr(w, "__matmul__") else 0.0
        for i, c in enumerate(CH):
            contrib[c] = float(ex[i] * leg_stat[c]["annual"])
            risk_c[c] = float(w[i] * (cov @ w)[i] / port_var) if port_var > 0 else 0.0
        # bootstrap
        arr = r.values
        n, blk = len(arr), 21
        kk = int(np.ceil(n / blk))
        cs = []
        for _ in range(1500):
            idx = rng.integers(0, n - blk, size=kk)
            smp = np.concatenate([arr[i:i + blk] for i in idx])[:n]
            nav = np.cumprod(1 + smp)
            ann = nav[-1] ** (244 / n) - 1
            mdd = float((nav / np.maximum.accumulate(nav) - 1).min())
            if mdd < 0:
                cs.append(ann / abs(mdd))
        cs = np.array(cs)
        yearly = {str(k): float(v) for k, v in
                  pd.Series(r, index=legs.index).groupby(legs.index.year).apply(
                      lambda x: (1 + x).prod() - 1).items()}
        res["plans"][name] = {
            "e": cfg["e"], "exposure": float(sum(cfg["e"].values())),
            "margin": mg, "margin_per_leg": {c: MARGIN[c] * cfg["e"][c] for c in CH},
            "notional_per_leg": {c: cfg["e"][c] for c in CH},
            "perf": s, "contrib": contrib, "risk_contrib": risk_c,
            "yearly": yearly,
            "bootstrap": {"p5": float(np.percentile(cs, 5)), "p50": float(np.percentile(cs, 50)),
                          "p95": float(np.percentile(cs, 95)),
                          "p_gt2": float((cs > 2).mean())},
        }
        say(f"\n[{name}] 占用 {mg*100:.0f}% 名义 {sum(cfg['e'].values()):.2f}×")
        say(f"  年化 {s['annual']*100:6.2f}%  波动 {s['vol']*100:5.2f}%  最大回撤 {s['mdd']*100:6.2f}%  "
            f"Calmar {s['calmar']:.2f}  Sharpe {s['sharpe']:.2f}")
        say(f"  最差单月 {s['worst_month']*100:.2f}%  月胜率 {s['pct_pos_month']*100:.0f}%  "
            f"bootstrap P5 {res['plans'][name]['bootstrap']['p5']:.2f}")
        say("  收益贡献：" + "  ".join(f"{NAME[c]} {contrib[c]*100:+.2f}pp" for c in CH if cfg["e"][c] > 0))
        say("  风险贡献：" + "  ".join(f"{NAME[c]} {risk_c[c]*100:+.0f}%" for c in CH if cfg["e"][c] > 0))

    # 资金阶梯（按饱满版）
    base = res["plans"]["A2-均衡饱满（92% 占用，主推）"]
    ladder = {}
    for C in (2e8, 5e8, 1e9, 2e9):
        rows = {}
        for c in CH:
            cap = C * base["e"][c]
            rows[c] = {"notional": cap, "margin": cap * MARGIN[c],
                       "expected_pnl": cap * leg_stat[c]["annual"]}
        mg = sum(v["margin"] for v in rows.values())
        rows["total"] = {"capital": C, "notional": sum(v["notional"] for v in rows.values()),
                         "margin": mg, "margin_usage": mg / C,
                         "expected_pnl": sum(v["expected_pnl"] for v in rows.values())}
        ladder[int(C)] = rows
    res["capital_ladder"] = ladder
    (OUT / "plan_c.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                     encoding="utf-8")
    say("\n->", OUT / "plan_c.json")


if __name__ == "__main__":
    main()
