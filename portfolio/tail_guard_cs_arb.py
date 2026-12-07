"""B1：选股腿 / 套利腿的尾部保护（2026-12-01）。

背景：11-29 复验的结论是「组合尾部来自选股/套利，不是卖方」——但那是在
卖方 50% / 套利 30% 的旧配比下。11-29 晚把趋势腿加到 25%，权重结构变了，
所以这里**两套配比都算一遍**，看尾部到底归谁，再决定刹车往哪装。

做法（全部因果，只用 t-1 及之前信息）
1. 尾部归因：组合最差 1% 的交易日里，各腿平均贡献多少。
2. 三把刹车：波动目标（VT）/ 回撤刹车（DD）/ 连亏刹车（STREAK）。
3. 网格：cs 与 arb 各 4~6 种设置，看组合 Calmar / CVaR99 / 最差 5 日。

产出：out/tail_guard_grid.csv、figs/fig_b1_*、报告归档_20261201_下一步全流程/01_尾部保护.{md,html,pdf}
用法：python -m portfolio.tail_guard_cs_arb
"""
from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_bars, plot_lines, say

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"
PORTS = {
    "趋势加强版 45/20/10/25": {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25},
    "低趋势对照 50/30/10/10": {"sv": 0.50, "arb": 0.30, "cs": 0.10, "trend": 0.10},
}
LEGS = ["sv", "arb", "cs", "trend"]


def load():
    legs = pd.read_parquet(OUT / "legs_trend.parquet")
    legs.index = pd.to_datetime(legs.index)
    return legs[LEGS]


def overlay(r: pd.Series, kind: str, thr: float, scale=0.5, hold=21, win=126,
            target=None) -> tuple[pd.Series, pd.Series]:
    """返回 (调整后的腿收益, 仓位系数 g)。g 用 t-1 及之前的信息。"""
    r = r.astype(float)
    if kind == "none":
        return r, pd.Series(1.0, index=r.index)
    eq = (1 + r).cumprod()
    if kind == "vt":
        vol = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        g = (target / vol).clip(upper=1.0).fillna(1.0).shift(1).fillna(1.0)
        return r * g, g
    if kind == "dd":
        dd = eq / eq.rolling(win, min_periods=60).max() - 1
        trig = (dd < thr).shift(1).fillna(False).to_numpy()
    elif kind == "streak":
        trig = (r.rolling(5).sum().shift(1).fillna(0.0) < thr).to_numpy()
    else:
        raise SystemExit(kind)
    active = np.zeros(len(r), dtype=bool)
    left = 0
    for i in range(len(r)):
        if trig[i]:
            left = hold
        if left > 0:
            active[i] = True
            left -= 1
    g = pd.Series(np.where(active, scale, 1.0), index=r.index)
    return r * g, g


def tail_attr(R: pd.DataFrame, w: dict) -> pd.DataFrame:
    port = R @ np.array([w[k] for k in LEGS])
    k = max(1, int(len(port) * 0.01))
    worst = port.nsmallest(k).index
    contrib = R.loc[worst].mul([w[k] for k in LEGS], axis=1)
    return pd.DataFrame({"最差1%日均贡献(%)": contrib.mean() * 100,
                         "占负贡献比例(%)": contrib.mean() / contrib.mean().sum() * 100})


def grid_eval(R0: pd.DataFrame, w: dict):
    cs_opts = {
        "cs 不动": None,
        "cs 波动目标 8%": ("vt", 0.0, dict(target=0.08)),
        "cs 波动目标 10%": ("vt", 0.0, dict(target=0.10)),
        "cs 回撤刹车 −4%": ("dd", -0.04, dict(scale=0.5)),
        "cs 回撤刹车 −6%": ("dd", -0.06, dict(scale=0.5)),
        "cs 连亏刹车 −3%": ("streak", -0.03, dict(scale=0.5)),
    }
    arb_opts = {
        "arb 不动": None,
        "arb 波动目标 5%": ("vt", 0.0, dict(target=0.05)),
        "arb 波动目标 7%": ("vt", 0.0, dict(target=0.07)),
        "arb 连亏刹车 −1%": ("streak", -0.01, dict(scale=0.5)),
        "arb 回撤刹车 −2%": ("dd", -0.02, dict(scale=0.5)),
        "arb 回撤刹车 −3%": ("dd", -0.03, dict(scale=0.5)),
    }
    rows = []
    for cn, ck in cs_opts.items():
        for an, ak in arb_opts.items():
            R = R0.copy()
            if ck:
                R["cs"], _ = overlay(R0["cs"], ck[0], ck[1], **ck[2])
            if ak:
                R["arb"], _ = overlay(R0["arb"], ak[0], ak[1], **ak[2])
            m = perf(R @ np.array([w[k] for k in LEGS]))
            rows.append({"cs": cn, "arb": an, **m})
    return pd.DataFrame(rows)


def main():
    say("B1 尾部保护：先看清尾部归谁，再决定往哪装刹车")
    R0 = load()
    out = {}
    for pname, w in PORTS.items():
        base = R0 @ np.array([w[k] for k in LEGS])
        pb = perf(base)
        attr = tail_attr(R0, w)
        G = grid_eval(R0, w)
        say("")
        say("=== " + pname)
        say(f"基线：年化 {pb['cagr']:.2f}%  MDD {pb['mdd']:.2f}%  Calmar {pb['calmar']:.2f}  "
            f"CVaR99 {pb['cvar99']:.2f}%  最差5日 {pb['worst5']:.2f}%")
        say(attr.round(2).to_string())
        say("按 Calmar 前 4：")
        say(G.sort_values("calmar", ascending=False).head(4)[
            ["cs", "arb", "cagr", "mdd", "calmar", "cvar99", "worst5"]].round(3).to_string(index=False))
        say("按尾部(CVaR99)前 4：")
        say(G.sort_values("cvar99", ascending=False).head(4)[
            ["cs", "arb", "cagr", "mdd", "calmar", "cvar99", "worst5"]].round(3).to_string(index=False))
        out[pname] = dict(base=pb, attr=attr.round(3).to_dict(),
                          grid=G.round(4).to_dict("records"), w=w)

    f1 = plot_bars(list(out.keys()),
                   [out[k]["attr"]["占负贡献比例(%)"]["trend"] for k in out],
                   FIG / "fig_b1_attr.png",
                   "组合最差 1% 的日子里，「趋势腿」占全部负贡献的比例",
                   ylabel="占负贡献比例 %", color="#dc2626")
    lo = pd.DataFrame(out["低趋势对照 50/30/10/10"]["grid"]).sort_values("cvar99", ascending=False)
    f2 = plot_bars(["基线"] + lo["cs"].head(3).tolist(),
                   [out["低趋势对照 50/30/10/10"]["base"]["cvar99"]] + lo["cvar99"].head(3).tolist(),
                   FIG / "fig_b1_cvar.png", "低趋势档：加刹车后最差 1% 日子的平均亏损（%）",
                   ylabel="CVaR99 %", color="#b45309")
    res = dict(ports=out, figs=[str(f1), str(f2)])
    (OUT / "b1_tail_guard.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    say("")
    say("-> " + str(OUT / "b1_tail_guard.json"))
    return res


if __name__ == "__main__":
    main()
