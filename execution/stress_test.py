"""卖方结构的压力测试：裸卖 vs 价差 vs 铁鹰，在不同行情/IV/时间下的盈亏。

回答的问题是「大行情来了尾部损失怎么控」——用 Black-76 把
"标的移动 × IV 变化 × 时间流逝" 三维情景全部算出来，看最大亏损出现在哪。

用法
----
    .venv\\Scripts\\python.exe -m execution.stress_test --prod MO --yyyymm 202611
    .venv\\Scripts\\python.exe -m execution.stress_test --prod IO --yyyymm 202612 --dte-exit 5
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C


def norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs76(F, K, T, sig, cp):
    """Black-76（期货期权，r=0）。"""
    if T <= 0 or sig <= 0:
        return max(0.0, (F - K) if cp == "C" else (K - F))
    v = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if cp == "C":
        return F * norm_cdf(d1) - K * norm_cdf(d2)
    return K * norm_cdf(-d2) - F * norm_cdf(-d1)


def bs_delta(F, K, T, sig, cp):
    if T <= 0 or sig <= 0:
        return 0.0
    v = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return norm_cdf(d1) if cp == "C" else norm_cdf(d1) - 1.0


def load_chain(prod: str, yyyymm: int) -> pd.DataFrame:
    d = pd.read_parquet(
        C.DB / "options_daily.parquet",
        columns=["date", "prod", "yyyymm", "strike", "cp", "F", "iv", "delta", "dte"],
        filters=[("prod", "in", [prod]), ("yyyymm", "in", [yyyymm])],
    )
    if d.empty:
        raise SystemExit(f"没有 {prod} {yyyymm} 的数据")
    last = d["date"].max()
    g = d[d["date"] == last].dropna(subset=["iv"]).copy()
    return g


def pick_by_delta(g: pd.DataFrame, cp: str, target: float) -> pd.Series:
    sub = g[g["cp"] == cp].copy()
    sub["gap"] = (sub["delta"].abs() - abs(target)).abs()
    return sub.sort_values("gap").iloc[0]


def build_structs(g: pd.DataFrame, mult: float) -> dict:
    c25 = pick_by_delta(g, "C", 0.25)
    p25 = pick_by_delta(g, "P", 0.25)
    c10 = pick_by_delta(g, "C", 0.10)
    p10 = pick_by_delta(g, "P", 0.10)
    c15 = pick_by_delta(g, "C", 0.15)
    p15 = pick_by_delta(g, "P", 0.15)
    c_atm = pick_by_delta(g, "C", 0.50)
    p_atm = pick_by_delta(g, "P", 0.50)

    def leg(row, cp, qty):
        return {"K": float(row["strike"]), "cp": cp, "qty": qty,
                "iv": float(row["iv"]), "delta": float(row["delta"])}

    return {
        "裸卖平值跨式（1 组）": [leg(c_atm, "C", -1), leg(p_atm, "P", -1)],
        "裸卖 25Δ 宽跨（1 组）": [leg(c25, "C", -1), leg(p25, "P", -1)],
        "25Δ 卖出 + 10Δ 买入（铁鹰，1 组）": [
            leg(c25, "C", -1), leg(c10, "C", +1),
            leg(p25, "P", -1), leg(p10, "P", +1)],
        "25Δ 卖出 + 15Δ 买入（窄铁鹰）": [
            leg(c25, "C", -1), leg(c15, "C", +1),
            leg(p25, "P", -1), leg(p15, "P", +1)],
        "25Δ 卖出 + 10Δ 买入（2:1 宽铁鹰）": [
            leg(c25, "C", -2), leg(c10, "C", +2),
            leg(p25, "P", -2), leg(p10, "P", +2)],
    }


def payoff(legs, F0, mult, move, iv_shift, held_days, dte0):
    T0 = dte0 / 365.0
    T1 = max(dte0 - held_days, 0) / 365.0
    F1 = F0 * (1 + move)
    open_px = sum(-l["qty"] * bs76(F0, l["K"], T0, l["iv"], l["cp"]) for l in legs) * mult
    close_px = sum(
        -l["qty"] * bs76(F1, l["K"], T1, max(l["iv"] + iv_shift, 0.01), l["cp"])
        for l in legs) * mult
    return open_px - close_px          # 正=盈利


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", default="MO")
    ap.add_argument("--yyyymm", type=int, default=202612)
    ap.add_argument("--mult", type=float, default=100)
    ap.add_argument("--dte-exit", type=int, default=7, help="持有到剩余多少天")
    ap.add_argument("--moves", default="-0.25,-0.20,-0.15,-0.10,-0.05,0,0.05,0.10,0.15,0.20,0.25")
    ap.add_argument("--held", type=int, default=None, help="强制持有天数（默认 dte0-dte_exit）")
    args = ap.parse_args()

    g = load_chain(args.prod, args.yyyymm)
    F0 = float(g["F"].iloc[0])
    dte0 = int(g["dte"].iloc[0])
    asof = str(pd.Timestamp(g["date"].iloc[0]).date())
    print(f"[stress] {args.prod}{args.yyyymm}  标的 F={F0:.1f}  DTE={dte0}  asof={asof}")
    print(f"[stress] 假设持有到剩余 {args.dte_exit} 天（held={dte0 - args.dte_exit} 天）\n")

    structs = build_structs(g, args.mult)
    moves = [float(x) for x in args.moves.split(",")]
    held = args.held if args.held is not None else dte0 - args.dte_exit

    for name, legs in structs.items():
        net_credit = sum(-l["qty"] * bs76(F0, l["K"], dte0 / 365, l["iv"], l["cp"])
                         for l in legs) * args.mult
        deltas = sum(l["qty"] * bs_delta(F0, l["K"], dte0 / 365, l["iv"], l["cp"])
                     for l in legs)
        print(f"=== {name} ===")
        print(f"  卖权收入(净) = {net_credit:,.0f}  净Delta = {deltas:+.2f}  "
              f"腿: " + ", ".join(f"{l['cp']}{l['K']:.0f}x{l['qty']:+d}" for l in legs))
        hdr = "  ".join(f"{m:+.0%}" for m in moves)
        print(f"  {'IV不变':<10} {hdr}")
        for shift, tag in [(0.0, "IV不变"), (0.10, "IV+10vol"), (0.20, "IV+20vol")]:
            vals = [payoff(legs, F0, args.mult, m, shift, held, dte0) for m in moves]
            print(f"  {tag:<10} " + "  ".join(f"{v:>9,.0f}" for v in vals))
        worst = min(payoff(legs, F0, args.mult, m, 0.20, held, dte0) for m in moves)
        print(f"  → 表中最大亏损 {worst:,.0f} 元；卖权收入 {net_credit:,.0f} 元；"
              f"损失/收入 = {abs(worst) / max(net_credit, 1):.1f}×\n")


if __name__ == "__main__":
    main()
