"""组合形式的进一步探索：在四腿之上加「国债期货趋势」腿，并系统比较 7 种组合形式。

1) 新腿：国债趋势（T/TF/TL，60 日时序动量 + 波动目标，成本 1bp/换手，保证金约 3%）
2) 组合形式（权重）
   equal / ERC（等风险贡献）/ MDP（最大分散）/ min-var（Ledoit-Wolf 收缩）/ 风险预算 / 最大 Calmar（网格 + 块 bootstrap 稳定性）
3) 动态形式（非线性，真正能改变 Calmar）
   vol target 2.5% / 3% / 回撤刹车 / 状态切换（cs 波动分位高 → cs 减半给卖方）
4) 时间形式：月度 vs 季度再平衡

用法：python -m portfolio.combine5
产出：portfolio/out/legs5.parquet、portfolio/out/combine5.json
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
DB = BASE / "db" / "tables"

LEGS4 = ["sv", "fut", "arb", "cs"]
CHAIN = LEGS4 + ["bond"]
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14, "bond": 0.03}


def say(*a):
    print(*a, flush=True)


def stat(r: pd.Series) -> dict:
    r = pd.Series(np.asarray(r, float)).dropna()
    nav = (1 + r).cumprod()
    tot = float(nav.iloc[-1] - 1)
    yrs = len(r) / 244
    ann = (1 + tot) ** (1 / yrs) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    return {"total": tot, "annual": float(ann), "vol": float(r.std() * np.sqrt(244)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)),
            "mdd": mdd, "calmar": float(ann / abs(mdd)), "days": int(len(r))}


# ------------------------------------------------------------------ 国债趋势腿
def bond_leg(sig_win: int = 60, vol_target: float = 0.05, cost: float = 0.0001) -> pd.DataFrame:
    d = pd.read_parquet(DB / "main_close.parquet")
    px = d[d["prod"].isin(["T", "TF", "TL"])].pivot_table(
        index="date", columns="prod", values="adj_close").sort_index().ffill()
    r = px.pct_change()
    vol = r.rolling(sig_win).std() * np.sqrt(244)
    mom = np.sign(px / px.shift(sig_win) - 1.0)            # 60 日时序动量
    lev = (vol_target / vol).clip(0, 3.0).fillna(0.0)
    pos = (mom * lev).shift(1).fillna(0.0)                  # 次日生效，避免前视
    pnl = (pos * r).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    pnl = pnl - turn * cost
    leg = pnl.mean(axis=1)                                  # 三品种等权
    return leg.rename("bond").to_frame(), vol.mean(axis=1).rename("bond_vol")


# ------------------------------------------------------------------ 权重形式
def erc(cov: np.ndarray, iters: int = 3000) -> np.ndarray:
    n = cov.shape[0]
    w = np.ones(n) / n
    for _ in range(iters):
        sig = np.sqrt(w @ cov @ w)
        mrc = cov @ w / sig
        rc = w * mrc
        target = sig / n
        w = w * (target / np.maximum(rc, 1e-12)) ** 0.05
        w = np.clip(w, 1e-4, None)
        w /= w.sum()
    return w


def min_var(cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.pinv(cov)
    w = inv @ np.ones(len(cov))
    w = np.clip(w, 0, None)
    return w / w.sum()


def mdp(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    w = np.linalg.pinv(corr) @ sd
    w = np.clip(w, 0, None)
    return w / w.sum()


def sharpe_weights(legs: pd.DataFrame, shrink: float = 0.5) -> np.ndarray:
    """Ledoit-Wolf 简化收缩后的最小方差。"""
    cov = legs.cov().values
    n = cov.shape[0]
    mu = np.trace(cov) / n
    cov_s = (1 - shrink) * cov + shrink * np.eye(n) * mu
    return min_var(cov_s)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    legs4 = pd.read_parquet(OUT / "legs4.parquet")[LEGS4]
    bond, bvol = bond_leg()
    idx = legs4.index.intersection(bond.index)
    legs = legs4.loc[idx].copy()
    legs["bond"] = bond.loc[idx, "bond"]
    legs.to_parquet(OUT / "legs5.parquet")

    res = {"period": {"start": str(legs.index.min().date()), "end": str(legs.index.max().date()),
                      "days": int(len(legs))},
           "legs": {c: stat(legs[c]) for c in CHAIN},
           "corr": legs.corr().round(4).to_dict()}

    say(f"区间 {res['period']['start']} → {res['period']['end']}  {res['period']['days']} 日")
    for c in CHAIN:
        s = res["legs"][c]
        say(f"  {c:5s} 年化 {s['annual']*100:6.2f}%  波动 {s['vol']*100:5.2f}%  "
            f"回撤 {s['mdd']*100:6.2f}%  Calmar {s['calmar']:5.2f}  Sharpe {s['sharpe']:5.2f}")
    say("\n与 bond 的相关性：" + "  ".join(
        f"{c}:{legs['bond'].corr(legs[c]):+.2f}" for c in LEGS4))

    # ---------------- 权重形式 ----------------
    cov = legs.cov().values * 244
    forms = {}
    def add(name, w, note=""):
        s = stat(legs.values @ np.asarray(w, float))
        s["w"] = [round(float(x), 4) for x in w]
        s["note"] = note
        s["margin"] = float(sum(MARGIN[k] * w[i] for i, k in enumerate(CHAIN)))
        forms[name] = s
        say(f"  [{name:26s}] 年化 {s['annual']*100:5.2f}% 回撤 {s['mdd']*100:6.2f}% "
            f"Calmar {s['calmar']:5.2f} Sharpe {s['sharpe']:5.2f} 占用 {s['margin']*100:.0f}%")
        return s

    say("\n权重形式（5 腿）：")
    add("等权 20%×5", [0.2] * 5)
    add("四腿(90/10) 不含国债", [0.45, 0.315, 0.135, 0.10, 0.0], "基准")
    add("旧四腿×90% + 国债10%", [0.405, 0.2835, 0.1215, 0.09, 0.10])
    add("旧四腿×85% + 国债15%", [0.3825, 0.26775, 0.11475, 0.085, 0.15])
    add("旧四腿×80% + 国债20%", [0.36, 0.252, 0.108, 0.08, 0.20])
    add("ERC 等风险贡献", erc(cov))
    add("MDP 最大分散", mdp(cov))
    add("MinVar(LW收缩)", sharpe_weights(legs))
    add("风险预算 sv30/cs20/fut30/arb5/bond15",
        [0.30, 0.30, 0.05, 0.20, 0.15])

    # 最大 Calmar 网格（步长 0.05，每腿 ≥5%）
    grid = []
    step, mn = 0.05, 0.05
    for w in itertools.product(np.arange(mn, 1.0, step), repeat=4):
        rest = round(1 - sum(w), 4)
        if rest < mn - 1e-9:
            continue
        ww = list(w) + [rest]
        s = stat(legs.values @ np.asarray(ww))
        grid.append((s["calmar"], s["annual"], s["mdd"], s["sharpe"], [round(float(x), 4) for x in ww]))
    grid.sort(key=lambda x: -x[0])
    res["grid_top"] = [{"calmar": g[0], "annual": g[1], "mdd": g[2], "sharpe": g[3], "w": g[4]}
                       for g in grid[:15]]
    add("网格最优 Calmar", grid[0][4], "样本内上界")
    # 稳健版：每条腿 ≥8%，cs ≤15%
    rob = [g for g in grid if min(g[4]) >= 0.075 and g[4][3] <= 0.15]
    add("网格最优(每腿≥8%,cs≤15%)", rob[0][4], "更稳健")
    res["forms"] = forms

    # ---------------- 动态形式 ----------------
    say("\n动态形式（在「稳健网格」权重上叠加）：")
    w_base = np.array(rob[0][4])
    base = pd.Series(legs.values @ w_base, index=legs.index)
    dyn = {}
    def add_dyn(name, r, note=""):
        s = stat(r)
        s["note"] = note
        dyn[name] = s
        say(f"  [{name:26s}] 年化 {s['annual']*100:5.2f}% 回撤 {s['mdd']*100:6.2f}% "
            f"Calmar {s['calmar']:5.2f} Sharpe {s['sharpe']:5.2f}")
    add_dyn("静态（稳健网格）", base)
    # 波动目标
    for tgt, cap in ((0.02, 1.0), (0.025, 1.0), (0.02, 1.5)):
        vol = base.rolling(40).std() * np.sqrt(244)
        g = (tgt / vol).clip(0, cap).shift(1).fillna(0.0)
        add_dyn(f"波动目标 {tgt*100:.1f}%（上限×{cap}）", base * g,
                "只减不增" if cap == 1.0 else "低波动时允许加杠杆")
    # 回撤刹车
    navv = (1 + base).cumprod()
    dd = navv / navv.cummax() - 1
    g = pd.Series(1.0, index=base.index)
    g[dd < -0.015] = 0.5
    g = g.shift(1).fillna(1.0)
    add_dyn("回撤刹车（-1.5% 减半）", base * g, "回撤超 1.5% 降一半仓")
    # 状态切换：cs 60 日波动处于历史高分位 → cs 权重减半转给卖方
    cs_vol = legs["cs"].rolling(60).std() * np.sqrt(244)
    q = cs_vol.rolling(500, min_periods=120).rank(pct=True)
    w_dyn = np.tile(w_base, (len(legs), 1))
    hi = (q.shift(1) > 0.7).fillna(False).values
    w_dyn[hi, 3] *= 0.5
    w_dyn[hi, 0] += w_base[3] * 0.5
    add_dyn("状态切换（cs 高波动→转卖方）", pd.Series((legs.values * w_dyn).sum(axis=1), index=legs.index),
            "cs 60 日波动分位 >70% 时 cs 减半")
    # 趋势腿跟随自身 Sharpe
    fut_sh = legs["fut"].rolling(120).mean() / legs["fut"].rolling(120).std() * np.sqrt(244)
    gate = np.where(fut_sh.shift(1) < 0, 0.5, 1.0)
    w2 = np.tile(w_base, (len(legs), 1))
    w2[:, 1] *= gate
    add_dyn("趋势腿门控（120 日 Sharpe<0 减半）",
            pd.Series((legs.values * w2).sum(axis=1), index=legs.index), "只在趋势腿有效时给足权重")
    res["dynamic"] = dyn

    # ---------------- 再平衡频率 ----------------
    say("\n再平衡频率：")
    reb = {}
    for freq, label in [(1, "月度"), (3, "季度"), (6, "半年"), (12, "年度")]:
        cur = w_base.copy()
        r = pd.Series(0.0, index=legs.index)
        for i in range(len(legs.index)):
            lr = legs.values[i]
            if i % (21 * freq) == 0:
                cur = w_base.copy()
            r.iloc[i] = float(lr @ cur)
            if r.iloc[i] > -0.999:
                cur = cur * (1 + lr) / (1 + r.iloc[i])   # 权重随各腿涨跌漂移
        s = stat(r)
        reb[label] = s
        say(f"  {label}: 年化 {s['annual']*100:5.2f}% 回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:5.2f}")
    res["rebalance"] = reb

    # ---------------- 块 bootstrap：Calmar 的不确定性 ----------------
    say("Calmar 的抽样不确定性（21 日块 bootstrap，2000 次）：")
    rng = np.random.default_rng(7)
    boot = {}
    for name, w in [("四腿 90/10", [0.45, 0.315, 0.135, 0.10, 0.0]),
                    ("ERC", erc(cov)),
                    ("稳健网格", w_base),
                    ("网格最优", np.array(grid[0][4]))]:
        r0 = pd.Series(legs.values @ np.asarray(w, float), index=legs.index).values
        n, blk = len(r0), 21
        k = int(np.ceil(n / blk))
        out = []
        for _ in range(2000):
            starts = rng.integers(0, n - blk, size=k)
            sample = np.concatenate([r0[s:s + blk] for s in starts])[:n]
            st = stat(pd.Series(sample))
            if np.isfinite(st["calmar"]):
                out.append(st["calmar"])
        out = np.array(out)
        boot[name] = {"p5": float(np.percentile(out, 5)), "p50": float(np.percentile(out, 50)),
                      "p95": float(np.percentile(out, 95)),
                      "p_calmar_gt_2": float((out > 2).mean()),
                      "p_calmar_gt_1": float((out > 1).mean())}
        say(f"  {name:10s} P5 {boot[name]['p5']:.2f}  中位 {boot[name]['p50']:.2f}  "
            f"P95 {boot[name]['p95']:.2f}  P(Calmar>2) {boot[name]['p_calmar_gt_2']*100:.0f}%")
    res["bootstrap"] = boot

    (OUT / "combine5.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                       encoding="utf-8")
    say("\n->", OUT / "combine5.json")


if __name__ == "__main__":
    main()
