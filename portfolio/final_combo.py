"""四腿最终组合（全 db 口径）：卖方 paper_db + 趋势相位集成 + 套利 + 选股。

腿来源
    sv  : execution/out/paper_db/equity_daily.csv  (hybrid 门控 + paper 成交约束)
    fut : portfolio/out/fut_phases_close.parquet['ens']  (21 相位集成)
    arb : arb/out/daily_cr.parquet['daily_ret']
    cs  : cs1000/out/bt_daily_imp_buf80.parquet['r_tot']

输出
    报告归档_20261129_复验/最终组合/
        legs_全db.csv / 指标.csv / 权重.csv / 净值.csv
        fig1_组合净值.png / fig2_风险贡献.png / fig3_权重.png
        最终组合.md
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
REP = ROOT / "报告归档_20261129_复验" / "最终组合"
REP.mkdir(parents=True, exist_ok=True)
LEGS = ["sv", "fut", "arb", "cs"]
LAB = {"sv": "卖方", "fut": "趋势", "arb": "套利", "cs": "选股"}
W_OLD = np.array([.45, .315, .135, .10])
W_NEW = np.array([.50, .05, .35, .10])
ANN = 244


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / ANN
    ann = nav.iloc[-1] ** (1 / yrs) - 1; dd = (nav / nav.cummax() - 1).min()
    return {"annual": ann * 100, "vol": r.std() * np.sqrt(ANN) * 100, "mdd": dd * 100,
            "calmar": ann / abs(dd) if dd < 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(ANN)}


def nav(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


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


def grid(step=0.05, mn=0.05):
    out = []
    for a in np.arange(mn, 1 - 3 * mn + 1e-9, step):
        for b in np.arange(mn, 1 - a - 2 * mn + 1e-9, step):
            for c in np.arange(mn, 1 - a - b - mn + 1e-9, step):
                e = round(1 - a - b - c, 4)
                if e >= mn - 1e-9:
                    out.append(np.array([round(a, 4), round(b, 4), round(c, 4), e]))
    return out


def main() -> None:
    old = pd.read_parquet(OUT / "legs4.parquet")[LEGS]
    sv = pd.read_csv(ROOT / "execution/out/paper_db/equity_daily.csv",
                     parse_dates=["date"]).set_index("date")["pnl"] / 1e7
    fut = pd.read_parquet(OUT / "fut_phases_close.parquet")["ens"]
    arb = pd.read_parquet(ROOT / "arb/out/daily_cr.parquet")["daily_ret"]
    cs = pd.read_parquet(ROOT / "cs1000/out/bt_daily_imp_buf80.parquet")["r_tot"]
    new = pd.concat([sv.rename("sv"), fut.rename("fut"), arb.rename("arb"), cs.rename("cs")],
                    axis=1, sort=True).loc["2022-08-31":]
    new = new.dropna()
    new.to_csv(REP / "legs_全db.csv", encoding="utf-8-sig")
    new.to_parquet(OUT / "legs4_all_db.parquet")
    common = old.index.intersection(new.index)

    rows = []
    for nm, L in (("旧四腿（到 10-30）", old.loc[common]),
                  ("新四腿（同一窗口）", new.loc[common])):
        for wn, w in (("旧配比", W_OLD), ("新配比 50/5/35/10", W_NEW)):
            s = stat(pd.Series(L.to_numpy() @ w, index=L.index))
            rows.append({"组合": f"{nm} · {wn}", **{k: round(v, 2) for k, v in s.items()}})
    # 延长到 11-18
    for wn, w in (("旧配比", W_OLD), ("新配比 50/5/35/10", W_NEW)):
        s = stat(pd.Series(new.to_numpy() @ w, index=new.index))
        rows.append({"组合": f"新四腿（到 11-18）· {wn}", **{k: round(v, 2) for k, v in s.items()}})
    m = pd.DataFrame(rows)

    # 优化（新四腿，到 11-18）
    R = new.to_numpy(); S = np.cov(R.T) * ANN
    cands = {"旧配比": W_OLD, "新配比": W_NEW, "等权": np.ones(4) / 4,
             "逆波动": (1 / np.sqrt(np.diag(S))) / (1 / np.sqrt(np.diag(S))).sum(),
             "ERC": erc(S)}
    g = []
    for w in grid():
        s = stat(pd.Series(R @ w, index=new.index))
        g.append({"w": w, "calmar": s["calmar"], **{k: s[k] for k in ("annual", "vol", "mdd")}})
    g = pd.DataFrame(g).sort_values("calmar", ascending=False)
    cands["网格最优"] = g.iloc[0]["w"]
    cap = g[g["w"].map(lambda w: w.max() <= 0.50 + 1e-9)]
    cands["网格最优（单腿≤50%）"] = cap.iloc[0]["w"] if len(cap) else None

    # walk-forward 季度
    wf = np.ones(4) / 4; wfs = pd.DataFrame(index=new.index, columns=LEGS, dtype=float)
    recs = []
    last = None
    for i, d in enumerate(new.index):
        if last is None or (d.year, d.quarter) != last:
            last = (d.year, d.quarter)
            hist = new.iloc[max(0, i - 252):i]
            if len(hist) >= 120:
                best, bw = -9, wf
                for w in grid():
                    s = stat(pd.Series(hist.to_numpy() @ w, index=hist.index))
                    if s["calmar"] > best:
                        best, bw = s["calmar"], w
                wf = bw
        wfs.loc[d] = wf
    wf_ret = pd.Series((wfs.to_numpy() * R).sum(axis=1), index=new.index)
    cands["季度 walk-forward"] = None

    rows = []
    for nm, w in cands.items():
        r = wf_ret if w is None else pd.Series(R @ w, index=new.index)
        s = stat(r)
        rows.append({"方案": nm, **{k: round(v, 2) for k, v in s.items()},
                     **{f"{k}": round(float(np.asarray(w if w is not None else wfs.iloc[-1].to_numpy(), float)[i]), 3)
                        for i, k in enumerate(LEGS)}})
    opt = pd.DataFrame(rows)
    m.to_csv(REP / "指标.csv", index=False, encoding="utf-8-sig")
    opt.to_csv(REP / "指标_优化.csv", index=False, encoding="utf-8-sig")

    # 风险贡献
    rcs = {nm: rc((w if w is not None else wfs.iloc[-1]), S) * 100 for nm, w in cands.items()}
    rcd = pd.DataFrame(rcs, index=LEGS).T
    rcd.to_csv(REP / "风险贡献.csv", encoding="utf-8-sig")

    # 净值
    navs = {}
    for nm, w in cands.items():
        r = wf_ret if w is None else pd.Series(R @ w, index=new.index)
        navs[nm] = nav(r)
    pd.DataFrame(navs).to_csv(REP / "净值.csv", encoding="utf-8-sig")

    # 10-30 → 11-18 各腿
    ext = new.loc["2026-10-30":]
    ext_rows = [{"腿": LAB[k], "区间收益%": round(float(ext[k].sum()) * 100, 2)} for k in LEGS]
    ext_rows.append({"腿": "旧配比合计", "区间收益%": round(float((ext.to_numpy() @ W_OLD).sum()) * 100, 2)})
    ext_rows.append({"腿": "新配比合计", "区间收益%": round(float((ext.to_numpy() @ W_NEW).sum()) * 100, 2)})
    pd.DataFrame(ext_rows).to_csv(REP / "延长段_分腿.csv", index=False, encoding="utf-8-sig")

    # 图
    fig, ax = plt.subplots(figsize=(11, 5))
    for k in ["旧配比", "新配比", "ERC", "网格最优（单腿≤50%）", "季度 walk-forward"]:
        if k in navs:
            ax.plot(navs[k].index, navs[k], label=k, lw=1.5)
    ax.set_title("四腿组合净值（全 db 口径，2022-08-31 ~ 2026-11-18）")
    ax.legend(fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig1_组合净值.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    pick = ["旧配比", "新配比", "ERC", "网格最优（单腿≤50%）"]
    x = np.arange(len(pick)); wd = 0.2
    for j, k in enumerate(LEGS):
        ax.bar(x + (j - 1.5) * wd, [rcd.loc[p, k] for p in pick], wd, label=LAB[k])
    ax.axhline(40, color="red", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(pick); ax.set_ylabel("风险贡献 %")
    ax.set_title("各腿风险贡献"); ax.legend(ncol=4); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig2_风险贡献.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for j, k in enumerate(LEGS):
        ax.bar(x + (j - 1.5) * wd, [cands[p][j] if cands[p] is not None else wfs.iloc[-1][j] for p in pick],
               wd, label=LAB[k])
    ax.set_xticks(x); ax.set_xticklabels(pick); ax.set_ylabel("权重")
    ax.set_title("权重对比"); ax.legend(ncol=4); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig3_权重.png", dpi=150); plt.close(fig)

    # md
    L2 = ["# 四腿最终组合（全 db 口径）\n",
          f"> 窗口 {common[0].date()} ~ {new.index.max().date()}；"
          "卖方=paper_db（hybrid 门控+成交约束）、趋势=相位集成、套利=db 重跑、选股=buf80。\n",
          "## 新旧对比（同一窗口）\n",
          "| 组合 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |", "|---|---:|---:|---:|---:|---:|"]
    for r in m.itertuples():
        L2.append(f"| {r.组合} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | {r.sharpe} |")
    L2 += ["\n## 优化方案（到 11-18）\n",
           "| 方案 | 年化 | 波动 | 最大回撤 | Calmar | sv | fut | arb | cs |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in opt.itertuples():
        L2.append(f"| {r.方案} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | "
                  f"{r.sv} | {r.fut} | {r.arb} | {r.cs} |")
    L2 += ["\n## 10-30 → 11-18 各腿\n", "| 腿 | 区间收益% |", "|---|---:|"]
    for e in ext_rows:
        L2.append(f"| {e['腿']} | {e['区间收益%']}% |")
    L2 += ["", "## 结论", "",
           f"1. 四条腿全部更新到各自最新（卖方/趋势/套利 11-27，选股 11-18）。",
           f"2. 旧配比在全 db 口径下 Calmar {opt.set_index('方案').loc['旧配比','calmar']:.2f}；"
           f"约束网格最优 {opt.set_index('方案').loc['网格最优（单腿≤50%）','calmar']:.2f}。",
           "3. 延长段（10-30→11-18）卖方与趋势小幅回撤，套利/选股贡献正。"]
    (REP / "最终组合.md").write_text("\n".join(L2), encoding="utf-8")

    print(m.round(2).to_string(index=False)); print()
    print(opt.round(3).to_string(index=False)); print()
    print(pd.DataFrame(ext_rows).to_string(index=False))
    print("->", REP)


if __name__ == "__main__":
    main()
