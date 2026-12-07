"""刹车参数扫描：在「日频 + 杠杆」口径下，找真正改善收益/回撤的刹车（2026-12-01）。

为什么还要扫：月度口径算出「A 方案 ＋ 刹车 Calmar 3.54」，但换成日频记账后
A@2.03x 只有 2.38，比现行 2.88 还差 —— 说明月度的乐观（回撤被低估）必须用日频重算。
这里做三件事：
1. 三个配比 × 两个杠杆 × 一组刹车阈值（含不刹车），全部按日频记账；
2. 刹车同时作用在趋势腿和选股腿（两条高波动腿）上，看能不能真的压住回撤；
3. 找出「年化 ≥14% 时 Calmar 最高」的那一组。

产出：out/brake_sweep.csv、out/brake_sweep.json、figs/fig_sweep_*
用法：python -m portfolio.sweep_brake
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_bars, plot_lines, say
from portfolio.shadow import apply_brake

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"

W = {
    "现行 45/20/10/25": {"sv": .45, "arb": .20, "cs": .10, "trend": .25, "volL": 0.0},
    "A 30/10/10/45/5": {"sv": .30, "arb": .10, "cs": .10, "trend": .45, "volL": .05},
    "B 20/10/10/55/5": {"sv": .20, "arb": .10, "cs": .10, "trend": .55, "volL": .05},
}


def run(L: pd.DataFrame, w: dict, lev: float, thr: float | None, hold: int = 21,
        brake_cs: float | None = None) -> tuple[pd.Series, dict]:
    R = L.copy()
    info = {}
    if thr is not None:
        R["trend"], g = apply_brake(R["trend"], "dd", thr, 0.5, hold)
        info["trend"] = {"trigger_days": int((g < 1).sum())}
    if brake_cs is not None:
        R["cs"], g = apply_brake(R["cs"], "dd", brake_cs, 0.5, hold)
        info["cs"] = {"trigger_days": int((g < 1).sum())}
    r = (R[list(w)] @ np.array([w[k] for k in list(w)])) * lev
    return r, info


def main():
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    rows = []
    for nm, w in W.items():
        for lev in (1.5, 2.03):
            for thr in (None, -0.03, -0.04, -0.05, -0.06, -0.08):
                for hold in ((21,) if thr is None else (10, 21)):
                    for cs in (None, -0.05):
                        r, info = run(L, w, lev, thr, hold, cs)
                        p = perf(r)
                        rows.append({"配比": nm, "杠杆": lev,
                                     "趋势刹车": "无" if thr is None else f"{thr * 100:.0f}%",
                                     "回补天数": hold,
                                     "选股刹车": "无" if cs is None else f"{cs * 100:.0f}%",
                                     **p,
                                     "触发天数": info.get("trend", {}).get("trigger_days", 0)})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "brake_sweep.csv", index=False, encoding="utf-8-sig")

    say("全部结果按 Calmar 排前 12：")
    cols = ["配比", "杠杆", "趋势刹车", "回补天数", "选股刹车", "cagr", "vol", "mdd", "calmar",
            "sharpe", "worst1", "触发天数"]
    say(S.sort_values("calmar", ascending=False).head(12)[cols].round(2).to_string(index=False))

    hi = S[S["cagr"] >= 14].sort_values("calmar", ascending=False)
    say("\n年化 ≥14% 里 Calmar 最高：")
    say(hi.head(8)[cols].round(2).to_string(index=False))

    base = S[(S["配比"] == "现行 45/20/10/25") & (S["杠杆"] == 2.03) &
             (S["趋势刹车"] == "无") & (S["选股刹车"] == "无")].iloc[0]
    say(f"\n基线（现行 2.03x）：年化 {base['cagr']:.2f}%  MDD {base['mdd']:.2f}%  Calmar {base['calmar']:.2f}")

    # 图：同一配比下，刹车阈值 vs 年化/回撤
    sub = S[(S["配比"] == "A 30/10/10/45/5") & (S["杠杆"] == 2.03) & (S["选股刹车"] == "无")]
    sub = sub.sort_values("趋势刹车")
    f1 = plot_bars([f"{r['趋势刹车']}({r['回补天数']}d)" for _, r in sub.iterrows()],
                   sub["mdd"].tolist(), FIG / "fig_sweep_mdd.png",
                   "A 方案 2.03x：趋势刹车阈值 vs 最大回撤（%）", ylabel="最大回撤 %",
                   color="#dc2626")
    f2 = plot_lines({f"{r['趋势刹车']}/{r['回补天数']}d": None for _, r in sub.head(0).iterrows()} or
                    {"占位": pd.Series([1.0])}, FIG / "fig_sweep_placeholder.png", "占位")

    eqs = {}
    for lbl, (nm, lev, thr, hold, cs) in {
        "现行 2.03x（基线）": ("现行 45/20/10/25", 2.03, None, 21, None),
        "A 2.03x 无刹车": ("A 30/10/10/45/5", 2.03, None, 21, None),
        "A 2.03x 刹车5%/21d": ("A 30/10/10/45/5", 2.03, -0.05, 21, None),
        "A 2.03x 刹车5%/21d+选股5%": ("A 30/10/10/45/5", 2.03, -0.05, 21, -0.05),
    }.items():
        r, _ = run(L, W[nm], lev, thr, hold, cs)
        eqs[lbl] = (1 + r).cumprod()
    f3 = plot_lines(eqs, FIG / "fig_sweep_equity.png",
                    "同样 2.03x：现行 vs A 方案（含刹车）净值")

    res = dict(best_by_calmar=S.sort_values("calmar", ascending=False).head(10).round(3).to_dict("records"),
               best_hi=hi.head(10).round(3).to_dict("records"),
               base={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                     for k, v in base.items()},
               figs=[str(f1), str(f3)])
    (OUT / "brake_sweep.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                     default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "brake_sweep.json"))


if __name__ == "__main__":
    main()
