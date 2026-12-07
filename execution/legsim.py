"""CTP 逐腿成交 / 腿间不同步压力测试（无 CTP 环境下的蒙特卡洛）。

背景：CTP 没有原生期权组合单，套利包必须逐腿报。若期权先成交、期货后成交（或反之），
腿间价格会漂移；只要漂移超过 edge，套利就变成亏损。本模块用历史逐笔套利包 + 可配置的
腿间基差冲击/滑点/单腿失败概率，估计 edge 的存活率和尾部损失。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

OUT = C.OUT / "legsim"
OUT.mkdir(parents=True, exist_ok=True)

TICK = 0.2
MULT = {"IO": 100, "HO": 100, "MO": 100}
FMULT = {"IF": 300, "IH": 300, "IM": 200}
UNDER = {"IO": "IF", "HO": "IH", "MO": "IM"}


def simulate(trades: pd.DataFrame, n_sim: int = 400, seed: int = 7,
             sigma_basis: float = 1.0, extra_slip_ticks: float = 1.0,
             p_fail: float = 0.02) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for r in trades.itertuples(index=False):
        mult = MULT[r.prod]
        fmult = FMULT[UNDER[r.prod]]
        # 组合面值：n 张期权 × 100 = 1 张期货
        notional_pts = r.n * mult
        base = float(r.net)  # 已含基准成本（1 tick + 缓冲）
        # 逐腿额外滑点（期权两腿 + 期货一腿）
        slip = (rng.uniform(0, extra_slip_ticks, size=(n_sim, 3)) * TICK
                * np.array([mult, mult, fmult]))
        # 腿间基差冲击（指数点），对整包
        basis = rng.normal(0, sigma_basis, size=n_sim) * notional_pts
        # 单腿失败：任一腿失败 -> 已成交腿回滚，损失 2 tick + 半个基差
        fail = rng.random((n_sim, 3)) < p_fail
        unwind = fail.any(axis=1) * (2 * TICK * np.array([mult, mult, fmult]).sum()
                                     + np.abs(basis) * 0.5)
        pnl = base - slip.sum(axis=1) - basis - unwind
        rows.append(dict(tid=r.tid, prod=r.prod, kind=r.kind, edge=r.edge, base=base,
                         mean=float(pnl.mean()), p5=float(np.percentile(pnl, 5)),
                         p1=float(np.percentile(pnl, 1)), min=float(pnl.min()),
                         loss_prob=float((pnl < 0).mean()),
                         surv=float((pnl > 0).mean())))
    detail = pd.DataFrame(rows)
    summary = {
        "n_trades": int(len(detail)),
        "base_total": float(detail["base"].sum()),
        "stress_mean_total": float(detail["mean"].sum()),
        "stress_p5_total": float(detail["p5"].sum()),
        "stress_p1_total": float(detail["p1"].sum()),
        "loss_prob_avg": float(detail["loss_prob"].mean()),
        "surv_avg": float(detail["surv"].mean()),
        "sigma_basis": sigma_basis,
        "extra_slip_ticks": extra_slip_ticks,
        "p_fail": p_fail,
        "n_sim": n_sim,
    }
    return detail, summary


def main() -> None:
    t = pd.read_csv(C.ROOT / "arb" / "out" / "trades_cr.csv")
    grids = []
    for sb in (0.5, 1.0, 2.0, 4.0):
        for es in (0.5, 1.0, 2.0):
            for pf in (0.0, 0.01, 0.03, 0.05):
                d, s = simulate(t, sigma_basis=sb, extra_slip_ticks=es, p_fail=pf)
                s.update(dict(scenario=f"basis{sb:g}_slip{es:g}_fail{pf:g}"))
                grids.append(s)
    g = pd.DataFrame(grids)
    g.to_csv(OUT / "grid.csv", index=False, encoding="utf-8-sig")
    d, s = simulate(t, sigma_basis=1.0, extra_slip_ticks=1.0, p_fail=0.02)
    d.to_csv(OUT / "trades_stress.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2,
                                                 default=float), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=2, default=float))
    print(g.sort_values("stress_mean_total").head(6)[
        ["scenario", "stress_mean_total", "loss_prob_avg", "surv_avg"]].to_string(index=False))


if __name__ == "__main__":
    main()
