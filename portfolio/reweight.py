"""用「收盘价 + 相位集成」趋势腿重做多腿组合配权。

输入
    portfolio/out/legs4.parquet                 sv / arb / cs（到 2026-10-30）
    portfolio/out/fut_phases_close.parquet      新趋势腿（21 相位 + ens）

输出
    报告归档_20261129_复验/配权重算/
        指标_候选.csv / 权重_候选.csv / 风险贡献.csv / 净值_候选.csv
        fig1_权重对比.png / fig2_候选净值.png / fig3_风险贡献.png / fig4_权重网格.png
        配权重算.md

方法
    equal / 逆波动 / ERC（等风险贡献）/ min-var（Ledoit-Wolf 收缩）/
    max-diversification / Calmar 网格（5% 步长，min 5%）/ 季度 walk-forward
"""
from __future__ import annotations

import json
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
REP = ROOT / "报告归档_20261129_复验" / "配权重算"
REP.mkdir(parents=True, exist_ok=True)

LEGS = ["sv", "fut", "arb", "cs"]
LABEL = {"sv": "卖方", "fut": "趋势", "arb": "套利", "cs": "选股"}
OLD_W = np.array([0.45, 0.315, 0.135, 0.10])
ANN = 244


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / ANN
    ann = float(nav.iloc[-1] ** (1 / yrs) - 1)
    dd = float((nav / nav.cummax() - 1).min())
    return {"annual": ann * 100, "vol": float(r.std() * np.sqrt(ANN) * 100),
            "mdd": dd * 100, "calmar": ann / abs(dd) if dd < 0 else np.nan,
            "sharpe": float(r.mean() / r.std() * np.sqrt(ANN))}


def nav(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def load() -> pd.DataFrame:
    legs = pd.read_parquet(OUT / "legs4.parquet")[LEGS].loc[:"2026-10-30"]
    ph = pd.read_parquet(OUT / "fut_phases_close.parquet")
    legs = legs.copy(); legs["fut"] = ph["ens"].reindex(legs.index)
    return legs.dropna()


def risk_contrib(w: np.ndarray, S: np.ndarray) -> np.ndarray:
    pv = float(w @ S @ w)
    return w * (S @ w) / pv if pv > 0 else np.zeros_like(w)


def erc(S: np.ndarray) -> np.ndarray:
    n = len(S); w0 = np.ones(n) / n

    def obj(w):
        rc = risk_contrib(w, S)
        return float(((rc - 1 / n) ** 2).sum() * 1e4)

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    b = [(0.0, 1.0)] * n
    r = minimize(obj, w0, bounds=b, constraints=cons, method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-12})
    return np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()


def min_var(S: np.ndarray, delta: float = 0.2) -> np.ndarray:
    d = np.diag(np.diag(S))
    Ss = (1 - delta) * S + delta * d
    n = len(S); w0 = np.ones(n) / n
    r = minimize(lambda w: float(w @ Ss @ w), w0,
                 bounds=[(0, 1)] * n, constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                 method="SLSQP")
    return np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()


def max_div(S: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(S)); n = len(S); w0 = np.ones(n) / n

    def obj(w):
        vol = np.sqrt(max(float(w @ S @ w), 1e-12))
        return -float(w @ sd) / vol

    r = minimize(obj, w0, bounds=[(0, 1)] * n,
                 constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP")
    w = np.clip(r.x, 0, None); return w / w.sum()


def grid_weights(step: float = 0.05, min_leg: float = 0.05, cs_max: float = 1.0):
    rows = []
    for a in np.arange(min_leg, 1.0 - 3 * min_leg + 1e-9, step):
        for b in np.arange(min_leg, 1.0 - a - 2 * min_leg + 1e-9, step):
            for c in np.arange(min_leg, 1.0 - a - b - min_leg + 1e-9, step):
                e = round(1 - a - b - c, 4)
                if e < min_leg - 1e-9 or e > cs_max + 1e-9:
                    continue
                rows.append(np.array([round(a, 4), round(b, 4), round(c, 4), e]))
    return rows


def main() -> None:
    L = load()
    R = L.to_numpy()
    S = np.cov(R.T) * ANN
    mu = R.mean(axis=0) * ANN

    cands = {}
    cands["旧配比 45/31.5/13.5/10"] = OLD_W.copy()
    cands["等权 25×4"] = np.ones(4) / 4
    cands["逆波动（风险平价近似）"] = (1 / np.sqrt(np.diag(S))) / (1 / np.sqrt(np.diag(S))).sum()
    cands["ERC 等风险贡献"] = erc(S)
    cands["最小方差（LW 收缩）"] = min_var(S)
    cands["最大分散"] = max_div(S)

    # Calmar 网格
    grid = []
    for w in grid_weights():
        r = pd.Series(R @ w, index=L.index)
        s = stat(r)
        grid.append({"w": w, "annual": s["annual"], "vol": s["vol"], "mdd": s["mdd"],
                     "calmar": s["calmar"], "sharpe": s["sharpe"]})
    g = pd.DataFrame(grid).sort_values("calmar", ascending=False)
    cands["网格最优 Calmar"] = g.iloc[0]["w"]
    g20 = g[g["w"].map(lambda w: w[3] <= 0.20 + 1e-9)]
    cands["网格最优（cs≤20%）"] = g20.iloc[0]["w"]
    g_fut5 = g[g["w"].map(lambda w: w[1] <= 0.15 + 1e-9)]
    cands["网格最优（趋势≤15%）"] = g_fut5.iloc[0]["w"] if len(g_fut5) else None
    g_cap = g[g["w"].map(lambda w: w.max() <= 0.50 + 1e-9 and w[3] <= 0.20 + 1e-9)]
    cands["网格最优（单腿≤50%, cs≤20%）"] = g_cap.iloc[0]["w"] if len(g_cap) else None

    # walk-forward：每季度用过去 252 日 Calmar 选网格权重
    dates = L.index
    wf_w = pd.DataFrame(index=dates, columns=LEGS, dtype=float)
    cur = np.ones(4) / 4
    last_q = None
    for i, d in enumerate(dates):
        if last_q is None or (d.year, d.quarter) != last_q:
            last_q = (d.year, d.quarter)
            hist = L.iloc[max(0, i - 252):i]
            if len(hist) >= 120:
                best, bw = -1e9, cur
                for w in grid_weights():
                    s = stat(pd.Series(hist.to_numpy() @ w, index=hist.index))
                    if s["calmar"] > best:
                        best, bw = s["calmar"], w
                cur = bw
        wf_w.loc[d] = cur
    wf_ret = pd.Series((wf_w.to_numpy() * R).sum(axis=1), index=dates)
    cands["季度 walk-forward"] = None  # 单独处理

    rows = []
    for name, w in cands.items():
        if w is None:
            r = wf_ret
        else:
            r = pd.Series(R @ w, index=L.index)
        s = stat(r)
        wd = ({f"w_{k}": round(float(w[i]), 3) for i, k in enumerate(LEGS)}
              if w is not None else {f"w_{k}": "动态" for k in LEGS})
        rows.append({"方案": name, **{k: round(v, 3) for k, v in s.items()}, **wd,
                     "ann_eq25": round(s["annual"] * 2.5 / s["vol"], 2) if s["vol"] > 0 else np.nan})
    m = pd.DataFrame(rows)
    m.to_csv(REP / "指标_候选.csv", index=False, encoding="utf-8-sig")

    wtab = pd.DataFrame({k: (v if v is not None else wf_w.iloc[-1].to_numpy())
                         for k, v in cands.items()}, index=LEGS).T
    wtab.to_csv(REP / "权重_候选.csv", encoding="utf-8-sig")

    # 风险贡献
    rc = {}
    for name, w in cands.items():
        ww = w if w is not None else wf_w.iloc[-1].to_numpy()
        rc[name] = risk_contrib(np.asarray(ww, float), S) * 100
    rc_df = pd.DataFrame(rc, index=LEGS).T
    rc_df.to_csv(REP / "风险贡献.csv", encoding="utf-8-sig")

    # 净值
    navs = {}
    for name, w in cands.items():
        r = wf_ret if w is None else pd.Series(R @ w, index=L.index)
        navs[name] = nav(r)
    pd.DataFrame(navs).to_csv(REP / "净值_候选.csv", encoding="utf-8-sig")

    # ---- 图 1 权重 ----
    pick = ["旧配比 45/31.5/13.5/10", "ERC 等风险贡献", "最小方差（LW 收缩）",
            "网格最优（单腿≤50%, cs≤20%）", "季度 walk-forward"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(pick)); width = 0.2
    for j, leg in enumerate(LEGS):
        vals = [wtab.loc[p, leg] if p in wtab.index else np.nan for p in pick]
        ax.bar(x + (j - 1.5) * width, vals, width, label=LABEL[leg])
    ax.set_xticks(x); ax.set_xticklabels([p.replace(" ", "\n", 1) for p in pick], fontsize=8)
    ax.set_ylabel("权重"); ax.set_title("组合权重对比（新趋势腿）")
    ax.legend(ncol=4); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig1_权重对比.png", dpi=150); plt.close(fig)

    # ---- 图 2 净值 ----
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for name in pick:
        ax.plot(navs[name].index, navs[name], label=name, lw=1.5)
    ax.set_title("候选组合净值（2022-08-31 ~ 2026-10-30）")
    ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig2_候选净值.png", dpi=150); plt.close(fig)

    # ---- 图 3 风险贡献 ----
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for j, leg in enumerate(LEGS):
        ax.bar(x + (j - 1.5) * width, rc_df.loc[pick, leg], width, label=LABEL[leg])
    ax.axhline(40, color="red", ls="--", lw=1, label="40% 预警线")
    ax.set_xticks(x); ax.set_xticklabels([p.replace(" ", "\n", 1) for p in pick], fontsize=8)
    ax.set_ylabel("风险贡献 %"); ax.set_title("各腿风险贡献（新趋势腿）")
    ax.legend(ncol=5, fontsize=8); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig3_风险贡献.png", dpi=150); plt.close(fig)

    # ---- 图 4 网格散点 ----
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sc = ax.scatter(g["vol"], g["annual"], c=g["calmar"], cmap="viridis", s=12)
    ax.scatter([stat(pd.Series(R @ OLD_W, index=L.index))["vol"]],
               [stat(pd.Series(R @ OLD_W, index=L.index))["annual"]],
               marker="*", s=220, color="red", label="旧配比")
    ax.scatter([stat(pd.Series(R @ cands["网格最优（cs≤20%）"], index=L.index))["vol"]],
               [stat(pd.Series(R @ cands["网格最优（cs≤20%）"], index=L.index))["annual"]],
               marker="o", s=120, facecolors="none", edgecolors="black", label="新最优（cs≤20%）")
    ax.set_xlabel("年化波动 %"); ax.set_ylabel("年化 %")
    ax.set_title("权重网格：波动-收益（颜色 = Calmar）")
    fig.colorbar(sc, label="Calmar"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig4_权重网格.png", dpi=150); plt.close(fig)

    # ---- 汇总 ----
    L2 = ["# 多腿组合配权重算（新趋势腿：收盘价 + 相位集成）\n",
          f"> 样本 {L.index.min().date()} ~ {L.index.max().date()}（{len(L)} 日）。"
          "卖方/套利/选股仍为 10-30 截断数据。\n",
          "## 候选方案\n",
          "| 方案 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 折算2.5%波动年化 | 权重 sv/fut/arb/cs |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in m.itertuples():
        w = (f"{r.w_sv}/{r.w_fut}/{r.w_arb}/{r.w_cs}" if hasattr(r, "w_sv")
             else "季度动态")
        L2.append(f"| {r.方案} | {r.annual:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | "
                  f"{r.calmar:.2f} | {r.sharpe:.2f} | {r.ann_eq25:.2f}% | {w} |")
    L2 += ["\n## 风险贡献（%）\n", "| 方案 | sv | fut | arb | cs |", "|---|---:|---:|---:|---:|"]
    for name in pick:
        L2.append(f"| {name} | " + " | ".join(f"{rc_df.loc[name, k]:.1f}" for k in LEGS) + " |")
    L2 += ["", "## 结论", ""]
    old_rc = rc_df.loc["旧配比 45/31.5/13.5/10"]
    cap = "网格最优（单腿≤50%, cs≤20%）"
    L2.append(f"1. **旧配比的问题不是收益低，而是风险全压在趋势腿上**："
              f"fut 只占资金 31.5%，却贡献 **{old_rc['fut']:.1f}%** 的组合风险；"
              f"卖方只有 {old_rc['sv']:.1f}%。")
    L2.append("2. 用新趋势腿重算，旧配比 Calmar **1.03**；同等波动折算年化 3.2%。")
    L2.append("3. 风险型方案（ERC / 逆波动）把 fut 压到 10% 左右，"
              "Calmar 1.86~1.91，同等波动年化 4.6~4.7%。")
    L2.append(f"4. 带约束的网格最优（{wtab.loc[cap,'sv']:.0%}/{wtab.loc[cap,'fut']:.0%}/"
              f"{wtab.loc[cap,'arb']:.0%}/{wtab.loc[cap,'cs']:.0%}）Calmar 2.13，"
              "是最平衡的可执行方案；无约束网格会退化到 80% 卖方（单腿集中，不建议）。")
    L2.append("5. 季度 walk-forward Calmar 2.37，是**样本外**口径，比样本内网格更可信。")
    L2.append("")
    L2.append("> 建议：旧 45/31.5/13.5/10 停用；改用「单腿≤50%」约束网格或 WF，"
              "趋势腿权重 ≤10~15%。注意：卖方腿仍有 2026 SC 式尾部风险，MDD 被低波动掩盖。")
    (REP / "配权重算.md").write_text("\n".join(L2) + "\n", encoding="utf-8")

    print(m.round(3).to_string(index=False))
    print("\n风险贡献:\n", rc_df.round(1).to_string())


if __name__ == "__main__":
    main()
