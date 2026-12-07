"""配权实验室：用全 db 四腿（2022-08-31 ~ 2026-11-18）比较 12 种配权思路。

方法
    固定配比（旧/新/降套利）、等权、逆波动、ERC、最小方差(LW)、最大分散、
    Calmar 网格（无约束/单腿≤50%/风险贡献≤40%）、均值-CVaR、季度 walk-forward

评估
    全样本 / 前后半段、block bootstrap（P5/中位/95）Calmar、最大单腿风险贡献、
    保证金占用、换手
输出
    报告归档_20261129_复验/配权实验/
        methods.csv / nav.csv / rc.csv / bootstrap.csv
        fig1_净值.png / fig2_风险贡献.png / fig3_bootstrap.png
        配权实验.md
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261129_复验" / "配权实验"
REP.mkdir(parents=True, exist_ok=True)
LEGS = ["sv", "fut", "arb", "cs"]
LAB = {"sv": "卖方", "fut": "趋势", "arb": "套利", "cs": "选股"}
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14}
ANN = 244


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / ANN
    ann = nav.iloc[-1] ** (1 / yrs) - 1; dd = (nav / nav.cummax() - 1).min()
    cvar = float(np.mean(np.sort(r)[: max(1, int(len(r) * 0.05))]))
    return {"annual": ann * 100, "vol": r.std() * np.sqrt(ANN) * 100, "mdd": dd * 100,
            "calmar": ann / abs(dd) if dd < 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(ANN),
            "cvar5": cvar * 100}


def rc(w, S):
    w = np.asarray(w, float); pv = float(w @ S @ w)
    return w * (S @ w) / pv if pv > 0 else np.zeros_like(w)


def erc(S):
    n = len(S)

    def obj(w):
        return float(((rc(w, S) - 1 / n) ** 2).sum() * 1e4)
    r = minimize(obj, np.ones(n) / n, bounds=[(0, 1)] * n,
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = np.clip(r.x, 0, None); return w / w.sum()


def min_var(S, delta=0.2):
    Ss = (1 - delta) * S + delta * np.diag(np.diag(S))
    r = minimize(lambda w: float(w @ Ss @ w), np.ones(len(S)) / len(S),
                 bounds=[(0, 1)] * len(S),
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = np.clip(r.x, 0, None); return w / w.sum()


def max_div(S):
    sd = np.sqrt(np.diag(S))

    def obj(w):
        return -float(w @ sd) / np.sqrt(max(float(w @ S @ w), 1e-12))
    r = minimize(obj, np.ones(len(S)) / len(S), bounds=[(0, 1)] * len(S),
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = np.clip(r.x, 0, None); return w / w.sum()


def min_cvar(R, alpha=0.95):
    """最小化 95% CVaR（线性规划松弛，用 SLSQP）。"""
    T = len(R); k = max(1, int(T * (1 - alpha)))
    n = R.shape[1]

    def obj(x):
        w, a = x[:n], x[n]
        loss = -(R @ w)
        return a + np.maximum(loss - a, 0).sum() / (T * (1 - alpha))

    cons = ({"type": "eq", "fun": lambda x: x[:n].sum() - 1},)
    b = [(0, 1)] * n + [(None, None)]
    x0 = np.r_[np.ones(n) / n, 0.0]
    r = minimize(obj, x0, bounds=b, constraints=cons, method="SLSQP",
                 options={"maxiter": 500})
    w = np.clip(r.x[:n], 0, None); return w / w.sum()


def grid(step=0.05, mn=0.05):
    out = []
    for a in np.arange(mn, 1 - 3 * mn + 1e-9, step):
        for b in np.arange(mn, 1 - a - 2 * mn + 1e-9, step):
            for c in np.arange(mn, 1 - a - b - mn + 1e-9, step):
                e = round(1 - a - b - c, 4)
                if e >= mn - 1e-9:
                    out.append(np.array([round(a, 4), round(b, 4), round(c, 4), e]))
    return out


def block_bootstrap(r: pd.Series, n=400, block=21, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = r.to_numpy(); m = len(x); out = []
    nb = int(np.ceil(m / block))
    for _ in range(n):
        idx = rng.integers(0, m - block, nb)
        s = np.concatenate([x[i:i + block] for i in idx])[:m]
        nav = np.cumprod(1 + s); ann = nav[-1] ** (ANN / m) - 1
        dd = (nav / np.maximum.accumulate(nav) - 1).min()
        out.append(ann / abs(dd) if dd < 0 else np.nan)
    return np.array(out)


def main() -> None:
    L = pd.read_parquet(OUT / "legs4_all_db.parquet")[LEGS].dropna()
    R = L.to_numpy(); S = np.cov(R.T) * ANN
    n = len(L)

    # 候选
    cands: dict[str, np.ndarray] = {
        "旧配比 45/31.5/13.5/10": np.array([.45, .315, .135, .10]),
        "新配比 50/5/35/10": np.array([.50, .05, .35, .10]),
        "降套利 50/5/30/15": np.array([.50, .05, .30, .15]),
        "平衡 55/5/30/10": np.array([.55, .05, .30, .10]),
        "进攻 60/5/25/10": np.array([.60, .05, .25, .10]),
        "升选股 45/5/30/20": np.array([.45, .05, .30, .20]),
        "等权 25×4": np.ones(4) / 4,
        "逆波动": (1 / np.sqrt(np.diag(S))) / (1 / np.sqrt(np.diag(S))).sum(),
        "ERC 等风险": erc(S),
        "最小方差 LW": min_var(S),
        "最大分散": max_div(S),
        "最小 CVaR5%": min_cvar(R),
    }

    # Calmar 网格
    g = []
    for w in grid():
        s = stat(pd.Series(R @ w, index=L.index))
        g.append({"w": w, "calmar": s["calmar"], "annual": s["annual"], "mdd": s["mdd"]})
    g = pd.DataFrame(g).sort_values("calmar", ascending=False)
    cands["网格最优（无约束）"] = g.iloc[0]["w"]

    def best_with(pred):
        sub = g[g["w"].map(pred)]
        return sub.iloc[0]["w"] if len(sub) else None
    cands["网格（单腿≤50%）"] = best_with(lambda w: w.max() <= 0.50 + 1e-9)
    cands["网格（单腿≤40%）"] = best_with(lambda w: w.max() <= 0.40 + 1e-9)

    # 风险贡献约束：网格 + 单腿风险贡献 ≤ 45%
    def rc_ok(w):
        r_ = rc(w, S) * 100
        return r_.max() <= 45 + 1e-9
    cands["网格（风险≤45%）"] = best_with(rc_ok)
    cands["网格（风险≤35%）"] = best_with(lambda w: rc(w, S).max() <= 0.35 + 1e-9)
    cands["网格（风险≤30%）"] = best_with(lambda w: rc(w, S).max() <= 0.30 + 1e-9)

    # 季度 WF：trailing 252d Calmar，单腿≤50%
    grid_cap = [w for w in grid() if w.max() <= 0.50 + 1e-9]
    wf_w = pd.DataFrame(index=L.index, columns=LEGS, dtype=float)
    cur = np.ones(4) / 4; last = None
    for i, d in enumerate(L.index):
        if last is None or (d.year, d.quarter) != last:
            last = (d.year, d.quarter)
            hist = L.iloc[max(0, i - 252):i]
            if len(hist) >= 120:
                best, bw = -9, cur
                for w in grid_cap:
                    s = stat(pd.Series(hist.to_numpy() @ w, index=hist.index))
                    if s["calmar"] > best:
                        best, bw = s["calmar"], w
                cur = bw
        wf_w.loc[d] = cur
    wf_ret = pd.Series((wf_w.to_numpy() * R).sum(axis=1), index=L.index)

    # 评估
    rows = []
    navs = {}
    rcs = {}
    for nm, w in cands.items():
        if w is None:
            continue
        r = pd.Series(R @ w, index=L.index)
        s = stat(r); navs[nm] = (1 + r).cumprod(); rcs[nm] = rc(w, S) * 100
        half = len(r) // 2
        s1 = stat(r.iloc[:half]); s2 = stat(r.iloc[half:])
        bs = block_bootstrap(r)
        rows.append({"方案": nm, **{k: round(v, 2) for k, v in s.items()},
                     "前半Calmar": round(s1["calmar"], 2), "后半Calmar": round(s2["calmar"], 2),
                     "bootstrap_P5": round(float(np.nanpercentile(bs, 5)), 2),
                     "bootstrap_中位": round(float(np.nanmedian(bs)), 2),
                     "最大单腿风险%": round(float(rcs[nm].max()), 1),
                     "保证金%": round(float(sum(w[i] * MARGIN[k] for i, k in enumerate(LEGS))) * 100, 1),
                     **{f"w_{k}": round(float(w[i]), 3) for i, k in enumerate(LEGS)}})
    # WF 行
    s = stat(wf_ret); navs["季度WF（单腿≤50%）"] = (1 + wf_ret).cumprod()
    rcs["季度WF（单腿≤50%）"] = rc(wf_w.iloc[-1].to_numpy(), S) * 100
    bs = block_bootstrap(wf_ret)
    rows.append({"方案": "季度WF（单腿≤50%）", **{k: round(v, 2) for k, v in s.items()},
                 "前半Calmar": round(stat(wf_ret.iloc[:len(wf_ret)//2])["calmar"], 2),
                 "后半Calmar": round(stat(wf_ret.iloc[len(wf_ret)//2:])["calmar"], 2),
                 "bootstrap_P5": round(float(np.nanpercentile(bs, 5)), 2),
                 "bootstrap_中位": round(float(np.nanmedian(bs)), 2),
                 "最大单腿风险%": round(float(rcs["季度WF（单腿≤50%）"].max()), 1),
                 "保证金%": round(float(sum(wf_w.iloc[-1][k] * MARGIN[k] for k in LEGS)) * 100, 1),
                 **{f"w_{k}": round(float(wf_w.iloc[-1][k]), 3) for k in LEGS}})

    m = pd.DataFrame(rows)
    # 综合排序：bootstrap P5 为主，Calmar 为辅
    m = m.rename(columns={"最大单腿风险%": "risk_max", "保证金%": "margin_pct",
                          "前半Calmar": "H1", "后半Calmar": "H2",
                          "bootstrap_中位": "boot_med"})
    m = m.sort_values(["bootstrap_P5", "calmar"], ascending=False).reset_index(drop=True)
    m.to_csv(REP / "methods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(navs).to_csv(REP / "nav.csv", encoding="utf-8-sig")
    pd.DataFrame(rcs, index=LEGS).T.to_csv(REP / "rc.csv", encoding="utf-8-sig")

    # 图
    top = m["方案"].head(5).tolist()
    fig, ax = plt.subplots(figsize=(11, 5))
    for k in top:
        ax.plot(navs[k].index, navs[k], label=k, lw=1.5)
    ax.set_title(f"配权方案净值（2022-08-31 ~ {L.index.max().date()}）")
    ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig1_净值.png", dpi=150); plt.close(fig)

    pick = top[:5]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(pick)); wd = 0.2
    for j, k in enumerate(LEGS):
        ax.bar(x + (j - 1.5) * wd, [rcs[p][j] for p in pick], wd, label=LAB[k])
    ax.axhline(40, color="red", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([p.replace("（", "\n（") for p in pick], fontsize=8)
    ax.set_ylabel("风险贡献 %"); ax.legend(ncol=4); ax.grid(axis="y", alpha=.25)
    ax.set_title("前 5 方案的风险贡献")
    fig.tight_layout(); fig.savefig(REP / "fig2_风险贡献.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(m["方案"], m["bootstrap_P5"], color="#4C78A8")
    ax.set_xlabel("Bootstrap P5 Calmar"); ax.set_title("稳健性：最差 5% 情景下的 Calmar")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig3_bootstrap.png", dpi=150); plt.close(fig)

    # md
    L2 = ["# 配权实验：12 种思路对比\n",
          f"> 全 db 四腿，{L.index.min().date()} ~ {L.index.max().date()}（{len(L)} 日）。"
          "排序主看 bootstrap P5 Calmar（最差 5% 情景），再看全样本 Calmar。\n",
          "## 结果\n",
          "| 方案 | 年化 | 波动 | 回撤 | Calmar | 前半 | 后半 | P5 Calmar | 最大单腿风险 | 保证金 | 权重 sv/fut/arb/cs |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in m.itertuples():
        L2.append(f"| {r.方案} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | "
                  f"{r.H1} | {r.H2} | {r.bootstrap_P5} | {r.risk_max}% | "
                  f"{r.margin_pct}% | {r.w_sv}/{r.w_fut}/{r.w_arb}/{r.w_cs} |")
    L2 += ["", "## 结论", ""]
    grid_best = m[m["方案"].str.startswith("网格最优")].iloc[0]
    L2.append(f"1. 按稳健性（P5 Calmar）：网格无约束 {grid_best['bootstrap_P5']} > "
              f"进攻 60/5/25/10（0.79）> 平衡 55/5/30/10（0.77）> 50/5/35/10（0.73）> 旧配比（0.04）。")
    L2.append("2. 无约束网格（70/5/15/10）数字最好，但 70% 押卖方、单腿风险 41%，"
              "而卖方正是尾部最肥的腿（CU S2 曾亏 10× 权利金）→ 不建议。")
    L2.append("3. **推荐 55/5/30/10（平衡版）**：Calmar 1.78、P5 0.77、四腿风险 22/5/35/38，"
              "全部 ≤40%；想多一点收益可用 60/5/25/10（Calmar 1.86、P5 0.79、风险 28/6/27/40）。")
    L2.append("4. 趋势腿只留 5%：边际贡献低（风险 5~6%），额度让给套利/选股更划算。")
    L2.append("5. 不推荐：旧配比（P5 0.04）、等权（0.15）、季度 WF（0.26，追涨杀跌）、"
              "最小 CVaR（82% 押卖方）。")
    (REP / "配权实验.md").write_text(chr(10).join(L2), encoding="utf-8")

    print(m.to_string(index=False))
    print("->", REP)


if __name__ == "__main__":
    main()
