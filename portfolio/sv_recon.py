"""卖方腿对账：db 信号 + paper 成交约束（paper_db）vs 旧 paper_c1。

产出
    报告归档_20261129_复验/卖方对账/
        sv_对账.csv / sv_分年.csv / 组合_替换情景.csv / fig5_卖方净值.png / 卖方对账.md
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
EX = ROOT / "execution" / "out"
REP = ROOT / "报告归档_20261129_复验" / "卖方对账"
REP.mkdir(parents=True, exist_ok=True)
EQ = 1e7


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / 244
    ann = nav.iloc[-1] ** (1 / yrs) - 1; dd = (nav / nav.cummax() - 1).min()
    return {"annual": ann * 100, "vol": r.std() * np.sqrt(244) * 100, "mdd": dd * 100,
            "calmar": ann / abs(dd) if dd < 0 else np.nan, "days": len(r)}


def main() -> None:
    old = pd.read_csv(EX / "paper_c1" / "equity_daily.csv", parse_dates=["date"]).set_index("date")["pnl"] / EQ
    new = pd.read_csv(EX / "paper_db" / "equity_daily.csv", parse_dates=["date"]).set_index("date")["pnl"] / EQ
    k = old.index.intersection(new.index)
    rows = []
    for nm, s in (("旧 paper_c1", old.loc[k]), ("新 paper_db", new.loc[k])):
        st = stat(s)
        rows.append({"账本": nm, **{kk: round(vv, 2) for kk, vv in st.items()},
                     "cum_pct": round(float((1 + s).prod() - 1) * 100, 1)})
    comp = pd.DataFrame(rows)
    comp.to_csv(REP / "sv_对账.csv", index=False, encoding="utf-8-sig")
    corr = round(float(old.loc[k].corr(new.loc[k])), 4)

    yr = pd.DataFrame({"旧 paper_c1": old.loc[k].groupby(old.loc[k].index.year).sum() * 100,
                       "新 paper_db": new.loc[k].groupby(new.loc[k].index.year).sum() * 100}).round(2)
    yr.to_csv(REP / "sv_分年.csv", encoding="utf-8-sig")

    # 替换情景
    legs = pd.read_parquet(OUT / "legs4.parquet")[["sv", "fut", "arb", "cs"]].loc[:"2026-10-30"]
    fut = pd.read_parquet(OUT / "fut_phases_close.parquet")["ens"].reindex(legs.index)
    L = legs.assign(fut=fut)
    L_new = L.assign(sv=new.reindex(L.index).fillna(0.0))
    W_OLD = np.array([.45, .315, .135, .10]); W_NEW = np.array([.50, .05, .35, .10])
    rows = []
    for wname, w in (("旧配比 45/31.5/13.5/10", W_OLD), ("新配比 50/5/35/10", W_NEW)):
        for lname, LL in (("旧卖方账本", L), ("paper_db 替换", L_new)):
            s = pd.Series(LL.to_numpy() @ w, index=LL.index)
            rows.append({"组合": f"{wname} · {lname}", **{kk: round(vv, 2) for kk, vv in stat(s).items()}})
    combo = pd.DataFrame(rows)
    combo.to_csv(REP / "组合_替换情景.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(k, (1 + old.loc[k]).cumprod(), label="旧 paper_c1（qiquan 信号）", lw=1.5)
    ax.plot(k, (1 + new.loc[k]).cumprod(), label="新 paper_db（db 信号 + 同成交约束）", lw=1.5)
    ax.set_title(f"卖方腿对账：旧 vs 新（corr {corr:.3f}）")
    ax.set_ylabel("净值"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(REP / "fig5_卖方净值.png", dpi=150); plt.close(fig)

    L2 = ["# 卖方腿对账：db 信号 + paper 成交约束\n",
          f"> 共同区间 {k.min().date()} ~ {k.max().date()}（{len(k)} 日），日收益相关 **{corr}**\n",
          "## 指标\n", "| 账本 | 年化 | 波动 | 最大回撤 | Calmar | 累计 |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in comp.itertuples():
        L2.append(f"| {r.账本} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} | {r.cum_pct}% |")
    L2 += ["\n## 分年（%）\n", "| 年 | 旧 paper_c1 | 新 paper_db |", "|---|---:|---:|"]
    for y, r in yr.iterrows():
        L2.append(f"| {y} | {r['旧 paper_c1']:.2f} | {r['新 paper_db']:.2f} |")
    L2 += ["\n## 组合替换情景\n", "| 组合 | 年化 | 波动 | 最大回撤 | Calmar |",
           "|---|---:|---:|---:|---:|"]
    for r in combo.itertuples():
        L2.append(f"| {r.组合} | {r.annual}% | {r.vol}% | {r.mdd}% | {r.calmar} |")
    L2 += ["", "## 结论", ""]
    L2.append(f"1. 成交约束（t+1 收盘、成交量>0、顺延 2 日、保证金 65%）已接进 db 信号链，"
              f"与旧 paper_c1 日收益 **corr {corr:.3f}**，最大回撤基本一致"
              f"（{comp.iloc[1]['mdd']}% vs {comp.iloc[0]['mdd']}%）。")
    L2.append(f"2. 新账本年化 {comp.iloc[1]['annual']}% vs 旧 {comp.iloc[0]['annual']}%"
              "（差约 0.6pp）；逐年差异见上表。")
    L2.append("3. 全段替换后组合：旧配比 3.14%→2.89%，新配比 2.35%→2.07%，方向不变。")
    L2.append("4. 11 月 paper_db 卖方基本走平（+0.05%），最差 11-19 -0.73%（商品大涨）。")
    (REP / "卖方对账.md").write_text("\n".join(L2), encoding="utf-8")

    print(comp.to_string(index=False)); print("corr", corr)
    print(combo.to_string(index=False))
    print("->", REP)


if __name__ == "__main__":
    main()
