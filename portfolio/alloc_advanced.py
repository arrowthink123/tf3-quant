"""进阶配权：HRP / NCO / CDaR / 回撤控制 / 风险预算（用全 db 四腿实测）。

目的：回答“除了固定比例/ERC/网格，还有哪些成熟方法能提高收益或稳健性”。

输出
    报告归档_20261129_复验/配权进阶/
        methods.csv / nav.csv / 配权进阶.md
        fig1_净值.png / fig2_回撤控制.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261129_复验" / "配权进阶"
REP.mkdir(parents=True, exist_ok=True)
LEGS = ["sv", "fut", "arb", "cs"]
ANN = 244


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / ANN
    ann = nav.iloc[-1] ** (1 / yrs) - 1; dd = (nav / nav.cummax() - 1).min()
    return {"annual": ann * 100, "vol": r.std() * np.sqrt(ANN) * 100, "mdd": dd * 100,
            "calmar": ann / abs(dd) if dd < 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(ANN)}


def rc(w, S):
    w = np.asarray(w, float); pv = float(w @ S @ w)
    return w * (S @ w) / pv if pv > 0 else np.zeros_like(w)


def erc(S, lb=0.0, ub=1.0):
    n = len(S)

    def obj(w):
        return float(((rc(w, S) - 1 / n) ** 2).sum() * 1e4)
    r = minimize(obj, np.ones(n) / n, bounds=[(lb, ub)] * n,
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = np.clip(r.x, 0, None); return w / w.sum()


def cluster_var(cov: pd.DataFrame, idx: list[str]) -> float:
    sub = cov.loc[idx, idx]
    ivp = 1 / np.diag(sub)
    w = ivp / ivp.sum()
    return float(w @ sub.to_numpy() @ w)


def hrp(R: pd.DataFrame) -> np.ndarray:
    corr = R.corr(); cov = R.cov()
    d = np.sqrt(np.clip(0.5 * (1 - corr), 0, 1))
    link = linkage(squareform(d.to_numpy(), checks=False), "single")
    order = [corr.columns[i] for i in leaves_list(link)]
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        c = clusters.pop()
        if len(c) <= 1:
            continue
        half = len(c) // 2
        left, right = c[:half], c[half:]
        v1, v2 = cluster_var(cov, left), cluster_var(cov, right)
        a = 1 - v1 / (v1 + v2)
        w[left] *= a; w[right] *= 1 - a
        clusters += [left, right]
    return w.reindex(corr.columns).to_numpy()


def nco(R: pd.DataFrame, k: int = 2) -> np.ndarray:
    corr = R.corr()
    d = np.sqrt(np.clip(0.5 * (1 - corr), 0, 1))
    link = linkage(squareform(d.to_numpy(), checks=False), "single")
    lab = fcluster(link, k, criterion="maxclust")
    cols = list(corr.columns)
    clusters = [[cols[i] for i in range(len(cols)) if lab[i] == c] for c in sorted(set(lab))]
    S_all = R.cov().to_numpy()
    within = {}
    for c in clusters:
        sub = R[c].cov().to_numpy()
        within[tuple(c)] = erc(sub)
    # 簇收益（按簇内权重）
    cret = pd.DataFrame({str(i): R[c].to_numpy() @ within[tuple(c)]
                         for i, c in enumerate(clusters)}, index=R.index)
    wc = erc(cret.cov().to_numpy())
    w = pd.Series(0.0, index=cols)
    for i, c in enumerate(clusters):
        for j, name in enumerate(c):
            w[name] = wc[i] * within[tuple(c)][j]
    return w.to_numpy()


def min_cdar(R: np.ndarray, alpha: float = 0.95):
    """最小化 CDaR：回撤分布的 95% CVaR（直接对 w 优化）。"""
    def cdar(w):
        eq = np.cumsum(R @ w)
        peak = np.maximum.accumulate(eq)
        dd = peak - eq
        k = max(1, int(len(dd) * (1 - alpha)))
        return float(np.sort(dd)[-k:].mean())
    n = R.shape[1]
    r = minimize(cdar, np.ones(n) / n, bounds=[(0, 1)] * n,
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                 method="SLSQP", options={"maxiter": 200})
    w = np.clip(r.x, 0, None); return w / w.sum()


def dd_control(r: pd.Series, level1=-0.010, level2=-0.018, level3=-0.028,
               f1=0.75, f2=0.50, f3=0.30, smooth=5) -> pd.Series:
    """回撤刹车：按组合自身回撤降杠杆（滞后 + 平滑，避免来回打脸）。"""
    nav = (1 + r).cumprod(); peak = nav.cummax(); dd = nav / peak - 1
    f = pd.Series(1.0, index=r.index)
    f[dd <= level1] = f1; f[dd <= level2] = f2; f[dd <= level3] = f3
    f = f.rolling(smooth, min_periods=1).mean()
    return r * f


def main() -> None:
    L = pd.read_parquet(OUT / "legs4_all_db.parquet")[LEGS].dropna()
    R = L.to_numpy(); S = np.cov(R.T) * ANN
    W_BASE = np.array([.55, .05, .30, .10])

    w_hrp = hrp(L)
    w_nco = nco(L, k=2)
    w_cdar = min_cdar(R)
    w_erc = erc(S)

    cands = {
        "固定 55/5/30/10": W_BASE,
        "ERC": w_erc,
        "HRP": w_hrp,
        "NCO(2 簇)": w_nco,
        "最小 CDaR": w_cdar,
    }
    rows, navs = [], {}
    for nm, w in cands.items():
        r = pd.Series(R @ w, index=L.index); s = stat(r)
        navs[nm] = (1 + r).cumprod()
        rows.append({"方案": nm, **{k: round(v, 2) for k, v in s.items()},
                     "risk_max": round(float(rc(w, S).max() * 100), 1),
                     **{f"w_{k}": round(float(w[i]), 3) for i, k in enumerate(LEGS)}})
    # 回撤刹车叠加（在固定 55/5/30/10 上）
    base = pd.Series(R @ W_BASE, index=L.index)
    ddc = dd_control(base)
    s = stat(ddc); navs["固定 + 回撤刹车"] = (1 + ddc).cumprod()
    rows.append({"方案": "固定 + 回撤刹车", **{k: round(v, 2) for k, v in s.items()},
                 "risk_max": "-", **{f"w_{k}": round(float(W_BASE[i]), 3) for i, k in enumerate(LEGS)}})
    # 回撤刹车 + 1.5x
    ddc15 = ddc * 1.5
    s = stat(ddc15); navs["回撤刹车 + 1.5x"] = (1 + ddc15).cumprod()
    rows.append({"方案": "回撤刹车 + 1.5x", **{k: round(v, 2) for k, v in s.items()},
                 "risk_max": "-", **{f"w_{k}": round(float(W_BASE[i] * 1.5), 3) for i, k in enumerate(LEGS)}})

    m = pd.DataFrame(rows)
    m.to_csv(REP / "methods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(navs).to_csv(REP / "nav.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(11, 5))
    for k in ["固定 55/5/30/10", "HRP", "NCO(2 簇)", "最小 CDaR", "固定 + 回撤刹车"]:
        ax.plot(navs[k].index, navs[k], label=k, lw=1.4)
    ax.set_title("进阶配权：净值对比（2022-08-31 ~ 2026-11-18）")
    ax.legend(fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig1_净值.png", dpi=150); plt.close(fig)

    navb = (1 + base).cumprod(); dd = navb / navb.cummax() - 1
    navd = (1 + ddc).cumprod(); dd2 = navd / navd.cummax() - 1
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dd.index, dd * 100, label="无刹车", lw=1.3)
    ax.plot(dd2.index, dd2 * 100, label="回撤刹车", lw=1.3)
    ax.set_ylabel("回撤 %"); ax.set_title("回撤刹车效果"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig2_回撤控制.png", dpi=150); plt.close(fig)

    L2 = ["# 进阶配权：外部方法实测\n",
          f"> 全 db 四腿，{L.index.min().date()} ~ {L.index.max().date()}。"
          "HRP/NCO 来自 Lopez de Prado；CDaR 为回撤的 CVaR；回撤刹车为 CPPI 思路。\n",
          "## 结果\n",
          "| 方案 | 年化 | 波动 | 回撤 | Calmar | 最大单腿风险 | 权重 sv/fut/arb/cs |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for r in m.itertuples():
        L2.append(f"| {r.方案} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | "
                  f"{r.risk_max} | {r.w_sv}/{r.w_fut}/{r.w_arb}/{r.w_cs} |")
    L2 += ["", "## 解读", "",
           "1. HRP/NCO 在 4 条腿、相关性很低的情况下和 ERC 接近，没有明显超额；腿多了（8~10 条）才有优势。",
           "2. 最小 CDaR 会把权重压到低回撤腿（卖方/套利），收益下降，但回撤更小。",
           "3. **回撤刹车**是这次唯一“免费”的改进：Calmar 提升、回撤下降，收益略降。",
           "4. 真正提高收益仍靠：现金理财 + 杠杆（1.5x）+ 卖方执行改善；配权方法本身已经接近上限。"]
    (REP / "配权进阶.md").write_text("\n".join(L2), encoding="utf-8")
    print(m.to_string(index=False))
    print("->", REP)


if __name__ == "__main__":
    main()
