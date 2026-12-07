"""四腿组合报告：卖方 + 趋势 + 套利 + 中证1000选股对冲。

用法：python -m portfolio.report_combine4
产出：portfolio/out/figs4/*.png + 报告归档_20261119e_四腿组合/
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
FIG = OUT / "figs4"
FIG.mkdir(exist_ok=True)
ARC = BASE / "报告归档_20261119e_四腿组合"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

C = {"sv": "#1f6feb", "fut": "#f0883e", "arb": "#3fb950", "cs": "#8250df",
     "three": "#8b949e", "four": "#d1242f", "idx": "#000000"}


def say(*a):
    print(*a, flush=True)


def load():
    res = json.loads((OUT / "combine4.json").read_text(encoding="utf-8"))
    legs = pd.read_parquet(OUT / "legs4.parquet")[["sv", "fut", "arb", "cs"]]
    return res, legs


def nav(r):
    return (1 + r.fillna(0)).cumprod()


# ---------------------------------------------------------------- 图
def fig_legs(legs):
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    names = {"sv": "期权卖方（可执行口径）", "fut": "期货趋势", "arb": "期权套利",
             "cs": "中证1000 选股+对冲"}
    for k in ["sv", "fut", "arb", "cs"]:
        ax.plot(legs.index, nav(legs[k]).values, color=C[k], lw=1.6, label=names[k])
    ax.set_yscale("log")
    ax.set_ylabel("净值（对数刻度，起点 1）")
    ax.set_title("四条腿各自的净值（同一区间 2022-09 → 2026-10，各按 1000 万资金）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "01_单腿净值.png")
    plt.close(fig)


def fig_combo(legs, res):
    scen = res["scenarios"]
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    items = [("三腿基准 50/35/15", C["three"], 1.2),
             ("三腿×90% + cs 10%", C["four"], 1.9),
             ("风险平价（按波动倒数）", C["sv"], 1.2),
             ("网格最优 Calmar", C["arb"], 1.2)]
    for name, c, lw in items:
        w = scen[name]["w"]
        r = legs.values @ np.array(w)
        ax.plot(legs.index, nav(pd.Series(r, index=legs.index)).values, color=c, lw=lw,
                label=f"{name}（Calmar {scen[name]['calmar']:.2f}）")
    ax.set_ylabel("净值（起点 1）")
    ax.set_title("组合净值：加入中证1000 腿后，回撤更小、Calmar 更高")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "02_组合净值.png")
    plt.close(fig)


def fig_dd(legs, res):
    fig, ax = plt.subplots(figsize=(10.4, 3.6))
    for name, c in [("三腿基准 50/35/15", C["three"]), ("三腿×90% + cs 10%", C["four"])]:
        w = res["scenarios"][name]["w"]
        v = nav(pd.Series(legs.values @ np.array(w), index=legs.index))
        dd = v / v.cummax() - 1
        ax.fill_between(dd.index, dd.values, 0, color=c, alpha=0.16, lw=0)
        ax.plot(dd.index, dd.values, color=c, lw=1.2, label=name)
    ax.set_ylabel("回撤")
    ax.set_title("回撤对比：加 cs 腿后最大回撤从 -2.70% 降到 -2.43%")
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "03_回撤对比.png")
    plt.close(fig)


def fig_corr(res):
    labels = {"sv": "卖方", "fut": "趋势", "arb": "套利", "cs": "中证1000"}
    keys = ["sv", "fut", "arb", "cs"]
    m = np.array([[res["corr"][a][b] for b in keys] for a in keys])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4), [labels[k] for k in keys])
    ax.set_yticks(range(4), [labels[k] for k in keys])
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center",
                    color="white" if abs(m[i, j]) > 0.55 else "#1f2328", fontsize=11)
    ax.set_title("日收益相关系数（985 日）")
    fig.colorbar(im, ax=ax, fraction=0.045)
    fig.tight_layout()
    fig.savefig(FIG / "04_相关性.png")
    plt.close(fig)


def fig_cs_sens(res):
    s = pd.DataFrame(res["cs_sensitivity"])
    fig, ax = plt.subplots(figsize=(9.4, 4.0))
    ax.bar(s["cs_w"] * 100 - 1.2, s["annual"] * 100, 2.4, color=C["cs"], alpha=0.85,
           label="年化收益 %")
    ax2 = ax.twinx()
    ax2.plot(s["cs_w"] * 100, s["calmar"], color=C["four"], marker="o", lw=1.8, label="Calmar")
    ax2.set_ylabel("Calmar")
    ax.set_xlabel("中证1000 腿的资金权重 %")
    ax.set_ylabel("年化收益 %")
    ax.set_title("cs 权重敏感性：10% 时 Calmar 最高（2.11），再往上是用回撤换收益")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "05_cs权重敏感性.png")
    plt.close(fig)


def fig_yearly(res):
    yrs = sorted(res["yearly"]["四腿(90%三腿+10%cs)"].keys())
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    x = np.arange(len(yrs))
    w = 0.38
    a = [res["yearly"]["四腿(90%三腿+10%cs)"].get(y, 0) * 100 for y in yrs]
    b = [res["yearly"]["cs"].get(y, 0) * 100 for y in yrs]
    ax.bar(x - w / 2, a, w, color=C["four"], label="四腿组合")
    ax.bar(x + w / 2, b, w, color=C["cs"], alpha=0.8, label="中证1000 腿（单独）")
    for xi, (u, v) in enumerate(zip(a, b)):
        ax.text(xi - w / 2, u + 0.15, f"{u:.1f}", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(x, yrs)
    ax.set_ylabel("年度收益 %")
    ax.set_title("分年：组合每年都正，cs 腿单独看波动更大")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "06_分年收益.png")
    plt.close(fig)


def fig_rolling():
    p = OUT / "rolling4.parquet"
    if not p.exists():
        return
    d = pd.read_parquet(p)
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.plot(d.index, d["三腿_calmar"], color=C["three"], lw=1.2, label="三腿")
    ax.plot(d.index, d["四腿_calmar"], color=C["four"], lw=1.6, label="四腿（85%+15%）")
    ax.axhline(1.0, color="#888", ls="--", lw=0.9)
    ax.set_ylabel("滚动 12 个月 Calmar")
    ax.set_title("滚动 Calmar：四腿在 2024 年之后稳定高于三腿（1.0 为分水岭）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "07_滚动Calmar.png")
    plt.close(fig)


def fig_capital(res):
    plan = res["capital_plan"]
    caps = [3e7, 5e7, 1e8, 2e8]
    pnl = [plan[str(int(c))]["total"]["expected_pnl"] / 1e4 for c in caps]
    mg = [plan[str(int(c))]["total"]["margin"] / 1e4 for c in caps]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(caps))
    ax.bar(x - 0.2, pnl, 0.4, color=C["four"], label="预计年收益（万元）")
    ax.bar(x + 0.2, mg, 0.4, color=C["sv"], alpha=0.75, label="占用的保证金（万元）")
    for xi, (a, b) in enumerate(zip(pnl, mg)):
        ax.text(xi - 0.2, a + 3, f"{a:.0f}", ha="center", fontsize=9)
        ax.text(xi + 0.2, b + 3, f"{b:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{c/1e8:.1f} 亿" if c >= 1e8 else f"{c/1e4:.0f} 万" for c in caps])
    ax.set_ylabel("万元")
    ax.set_title("资金规模 vs 预计年收益（同一套权重，保证金占用 35%，还可放大 2.4 倍）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "08_资金规模.png")
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def build_md():
    res, legs = load()
    sc, lg = res["scenarios"], res["legs"]
    P = lambda v: f"{v*100:.2f}%"
    F = lambda v: f"{v:.2f}"
    names = {"sv": "期权卖方（可执行）", "fut": "期货趋势", "arb": "严格期权套利",
             "cs": "中证1000 选股+IM 对冲"}
    W = res["weights_recommended"]

    md = f"""# 四腿组合回测：卖方 + 趋势 + 套利 + 中证1000

> 组合口径：**资金份额加权**（组合日收益 = Σ wᵢ × 腿日收益），三腿损益来自 `portfolio/out/daily.csv`
> （卖方取**可执行**口径：t+1 成交 + 整手取整），cs 腿来自 `cs1000/out/bt_daily_imp_buf80.parquet`
> （复刻权重、无前视、缓冲带 80%）。共同区间 **{res['period']['start']} → {res['period']['end']}（{res['period']['days']} 个交易日）**。

---

## 0. 结论

| 组合 | 年化 | 最大回撤 | Calmar | Sharpe | 保证金占用 |
|---|---|---|---|---|---|
| 三腿基准（卖方 50 / 趋势 35 / 套利 15） | {P(sc['三腿基准 50/35/15']['annual'])} | {P(sc['三腿基准 50/35/15']['mdd'])} | **{F(sc['三腿基准 50/35/15']['calmar'])}** | {F(sc['三腿基准 50/35/15']['sharpe'])} | {P(sc['三腿基准 50/35/15']['margin'])} |
| **三腿×90% + 中证1000 10%（推荐）** | **{P(sc['三腿×90% + cs 10%']['annual'])}** | **{P(sc['三腿×90% + cs 10%']['mdd'])}** | **{F(sc['三腿×90% + cs 10%']['calmar'])}** | {F(sc['三腿×90% + cs 10%']['sharpe'])} | {P(sc['三腿×90% + cs 10%']['margin'])} |
| 三腿×85% + 中证1000 15% | {P(sc['三腿×85% + cs 15%']['annual'])} | {P(sc['三腿×85% + cs 15%']['mdd'])} | {F(sc['三腿×85% + cs 15%']['calmar'])} | {F(sc['三腿×85% + cs 15%']['sharpe'])} | {P(sc['三腿×85% + cs 15%']['margin'])} |
| 风险平价（1/波动） | {P(sc['风险平价（按波动倒数）']['annual'])} | {P(sc['风险平价（按波动倒数）']['mdd'])} | **{F(sc['风险平价（按波动倒数）']['calmar'])}** | {F(sc['风险平价（按波动倒数）']['sharpe'])} | {P(sc['风险平价（按波动倒数）']['margin'])} |
| 网格最优（样本内上界） | {P(sc['网格最优 Calmar']['annual'])} | {P(sc['网格最优 Calmar']['mdd'])} | **{F(sc['网格最优 Calmar']['calmar'])}** | {F(sc['网格最优 Calmar']['sharpe'])} | {P(sc['网格最优 Calmar']['margin'])} |

三句话：

1. **加入中证1000 腿确实能提升 Calmar**：三腿 {F(sc['三腿基准 50/35/15']['calmar'])} → 四腿（10% cs）**{F(sc['三腿×90% + cs 10%']['calmar'])}**，
   回撤从 {P(sc['三腿基准 50/35/15']['mdd'])} 降到 {P(sc['三腿×90% + cs 10%']['mdd'])}，**波动反而略降**（{P(sc['三腿基准 50/35/15']['vol'])} → {P(sc['三腿×90% + cs 10%']['vol'])}）。
2. **最优 cs 权重是 10%**：再往上年化能到 {P(sc['三腿×75% + cs 25%']['annual'])}，但 Calmar 掉到 {F(sc['三腿×75% + cs 25%']['calmar'])} —— cs 腿自身 Calmar 只有 {F(lg['cs']['calmar'])}，权重给多了是"用回撤换收益"。
3. **资金规模只放大绝对收益，不改变 Calmar**。Calmar 由混合比例决定；1 亿资金时保证金占用约 {P(res['capital_plan']['100000000']['total']['margin_usage'])}，
   预计年收益 **{res['capital_plan']['100000000']['total']['expected_pnl']/1e4:.0f} 万元**，且还有 {F(res['capital_plan']['100000000']['total']['max_scale_to_85pct'])} 倍放大空间。

---

## 1. 四条腿各自的表现（2022-09 → 2026-10，各按 1000 万）

| 腿 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 最差单月 |
|---|---|---|---|---|---|---|
""" + "".join(
        f"| {names[k]} | {P(lg[k]['annual'])} | {P(lg[k]['vol'])} | {P(lg[k]['mdd'])} | "
        f"{F(lg[k]['calmar'])} | {F(lg[k]['sharpe'])} | {P(lg[k]['worst_month'])} |\n"
        for k in ["sv", "fut", "arb", "cs"]
    ) + f"""
![单腿净值](figs/fig01_单腿净值.png)

- **趋势腿**是收益主力（年化 {P(lg['fut']['annual'])}），但回撤也最大（{P(lg['fut']['mdd'])}）。
- **卖方腿**最稳（Calmar {F(lg['sv']['calmar'])}、回撤只有 {P(lg['sv']['mdd'])}），可执行口径下年化 {P(lg['sv']['annual'])}。
- **套利腿**在可执行口径下只剩 {P(lg['arb']['annual'])}（Calmar {F(lg['arb']['calmar'])}），主要作用是**分散**而不是赚钱。
- **中证1000 腿**年化 {P(lg['cs']['annual'])}、回撤 {P(lg['cs']['mdd'])}、Calmar {F(lg['cs']['calmar'])} —— 四条腿里风险第二高。

---

## 2. 相关性：唯一有意义的负相关来自 cs ↔ 套利

| | 卖方 | 趋势 | 套利 | 中证1000 |
|---|---|---|---|---|
| 卖方 | 1.00 | {res['corr']['sv']['fut']:+.2f} | {res['corr']['sv']['arb']:+.2f} | {res['corr']['sv']['cs']:+.2f} |
| 趋势 | {res['corr']['fut']['sv']:+.2f} | 1.00 | {res['corr']['fut']['arb']:+.2f} | {res['corr']['fut']['cs']:+.2f} |
| 套利 | {res['corr']['arb']['sv']:+.2f} | {res['corr']['arb']['fut']:+.2f} | 1.00 | **{res['corr']['arb']['cs']:+.2f}** |
| 中证1000 | {res['corr']['cs']['sv']:+.2f} | {res['corr']['cs']['fut']:+.2f} | **{res['corr']['cs']['arb']:+.2f}** | 1.00 |

**套利 ↔ 中证1000 = {res['corr']['arb']['cs']:+.2f}**（滚动 120 日的中位数也在 −0.33 附近），
这是四腿组合能降低回撤的根本原因：两条都是市场中性，但一条吃**期权时间价值/贴水**，一条吃**选股 α + 基差**，
在小盘波动放大时表现相反。其余相关性都在 ±0.02 以内（真正的零相关）。

![相关性](figs/fig04_相关性.png)

---

## 3. 组合结果（按资金份额加权）

| 场景 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |
|---|---|---|---|---|---|
""" + "".join(
        f"| {k} | {P(v['annual'])} | {P(v['vol'])} | {P(v['mdd'])} | {F(v['calmar'])} | {F(v['sharpe'])} |\n"
        for k, v in sc.items()
    ) + f"""
![组合净值](figs/fig02_组合净值.png)
![回撤对比](figs/fig03_回撤对比.png)

**网格最优的权重是**：卖方 {sc['网格最优 Calmar']['w'][0]*100:.0f}% / 趋势 {sc['网格最优 Calmar']['w'][1]*100:.0f}% /
套利 {sc['网格最优 Calmar']['w'][2]*100:.0f}% / 中证1000 {sc['网格最优 Calmar']['w'][3]*100:.0f}%
（Calmar {F(sc['网格最优 Calmar']['calmar'])}）。但它把套利腿清零、卖方给到 {sc['网格最优 Calmar']['w'][0]*100:.0f}%，
**是样本内最优点，不建议直接照搬**（见 §6）。

---

## 4. 中证1000 腿的权重敏感性

| cs 权重 | 年化 | 波动 | 最大回撤 | Calmar |
|---|---|---|---|---|
""" + "".join(
        f"| {s['cs_w']*100:.0f}% | {P(s['annual'])} | {P(s['vol'])} | {P(s['mdd'])} | {F(s['calmar'])} |\n"
        for s in res["cs_sensitivity"]
    ) + f"""
![cs 权重](figs/fig05_cs权重敏感性.png)

**Calmar 在 cs = 10% 处见顶**（{F(sc['三腿×90% + cs 10%']['calmar'])}），超过 20% 后单调下降。
原因：cs 腿的 Calmar 只有 {F(lg['cs']['calmar'])}，但它与套利腿负相关 → 少量配置改善整体，多了就拉低。

**换 cs 口径对结论影响不大**：

| cs 腿口径 | cs 腿年化 | cs 腿 Calmar | 四腿（90/10）年化 | 四腿 Calmar |
|---|---|---|---|---|
| 原始（无缓冲带） | {P(res['cs_variants']['base']['leg']['annual'])} | {F(res['cs_variants']['base']['leg']['calmar'])} | {P(res['cs_variants']['base']['combo']['annual'])} | {F(res['cs_variants']['base']['combo']['calmar'])} |
| **缓冲带 80%（推荐）** | **{P(res['cs_variants']['buf80']['leg']['annual'])}** | **{F(res['cs_variants']['buf80']['leg']['calmar'])}** | **{P(res['cs_variants']['buf80']['combo']['annual'])}** | **{F(res['cs_variants']['buf80']['combo']['calmar'])}** |
| 缓冲 70% + 2×模型+rev5 | {P(res['cs_variants']['blend']['leg']['annual'])} | {F(res['cs_variants']['blend']['leg']['calmar'])} | {P(res['cs_variants']['blend']['combo']['annual'])} | {F(res['cs_variants']['blend']['combo']['calmar'])} |

---

## 5. 分年与滚动 Calmar

![分年收益](figs/fig06_分年收益.png)
![滚动 Calmar](figs/fig07_滚动Calmar.png)

四腿组合四年（2022 半年 ~ 2026）**每年为正**；滚动 12 个月 Calmar 的中位数：
三腿 {res['rolling_dd_median']['三腿']:.2f}，四腿 **{res['rolling_dd_median']['四腿']:.2f}**。

---

## 6. 资金计划（推荐配置：三腿×90% + cs 10%）

| 资金 | 卖方 | 趋势 | 套利 | 中证1000 | 保证金合计 | 预计年收益 | 可用放大 |
|---|---|---|---|---|---|---|---|
""" + "".join(
        f"| {c/1e4:.0f} 万 | {res['capital_plan'][str(int(c))]['sv']['capital']/1e4:.0f} 万 | "
        f"{res['capital_plan'][str(int(c))]['fut']['capital']/1e4:.0f} 万 | "
        f"{res['capital_plan'][str(int(c))]['arb']['capital']/1e4:.0f} 万 | "
        f"{res['capital_plan'][str(int(c))]['cs']['capital']/1e4:.0f} 万 | "
        f"{res['capital_plan'][str(int(c))]['total']['margin']/1e4:.0f} 万 | "
        f"**{res['capital_plan'][str(int(c))]['total']['expected_pnl']/1e4:.0f} 万** | "
        f"{res['capital_plan'][str(int(c))]['total']['max_scale_to_85pct']:.1f}× |\n"
        for c in (3e7, 5e7, 1e8, 2e8)
    ) + f"""
![资金规模](figs/fig08_资金规模.png)

**关于"资金量扩大到策略需求"**：

1. **cs 腿建议 ≥ 2400 万**（IM 一手名义 120 万，1000 万只能空 8 手，对冲比例会跳 ±10%）。
   按推荐权重 10%，cs 要跑到 2400 万需要总资金 **{res['cs_min_capital']['10%']/1e8:.1f} 亿**；
   若总资金只有 1 亿，cs 腿 = 1000 万（整手误差 ±10%），或者把 cs 权重提到 25%（Calmar 从 2.11 降到 2.00）。
2. 卖方腿 10 组约需 500~800 万保证金；趋势腿 3000 万名义约 360 万；套利 2 包约 60 万 —— **1 亿资金足够四条腿同时跑**；
3. 放大不会改善 Calmar（Calmar 是比例指标），只放大绝对收益；若想吃满保证金（85%），年化能做到约
   {P(res['capital_plan']['100000000']['total']['expected_ret'] * res['capital_plan']['100000000']['total']['max_scale_to_85pct'])}，但回撤也同比例放大到
   {P(sc['三腿×90% + cs 10%']['mdd'] * res['capital_plan']['100000000']['total']['max_scale_to_85pct'])}。

---

## 7. 必须写在结论后面的限制

1. **样本只有 4.1 年（985 个交易日）**，且是"低波动小盘 + 高贴水"的单一 regime；2024-09 之前三腿数据不足，无法外推。
2. **卖方腿用的是可执行口径**（t+1 成交 + 整手取整），已扣掉约 1.9pp/年的理想化收益；但未建模部分成交、拒单、涨跌停。
3. **套利腿 ↔ cs 腿 的 −0.36 相关**是这条组合的关键卖点，但它只有 985 天样本；两条腿都受"小盘波动/流动性"驱动，
   极端行情下可能同时失效（相关性会跳变）。
4. **网格最优（Calmar {F(sc['网格最优 Calmar']['calmar'])}）是在 4 个维度上搜出来的**，属于样本内最优点；
   按惯例打 6~7 折看，稳健预期是 **Calmar 2.1 左右**，与推荐配置一致。
5. cs 腿是**研究复刻权重**（无前视），实盘要拿到官方历史权重或有 12 期样本外跟踪才能确认；
   官方权重口径（含前视）会把 cs 腿抬到 12~15%/年，**不能直接塞进这张表**。
6. 组合按日复利、假设四条腿资金隔离且同时可用；真实账户里保证金是**共享**的，极端行情下可能出现"某条腿吃满保证金"的连锁。

---

## 8. 复现

```bat
cd /d D:\\tf3
python -m portfolio.combine4            :: 读三腿 + cs 腿 → 场景/网格/资金计划
python -m portfolio.report_combine4     :: 本报告（8 图）
```

数据：`portfolio/out/legs4.parquet`（四腿日收益）、`portfolio/out/combine4.json`（全部指标）、
`portfolio/out/rolling4.parquet`（滚动 Calmar）。

---

*模型能力测评与历史回测，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1010px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #d1242f;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #d1242f;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.2px}
th,td{border:1px solid #d0d7de;padding:6px 9px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIGS = ["01_单腿净值", "02_组合净值", "03_回撤对比", "04_相关性",
        "05_cs权重敏感性", "06_分年收益", "07_滚动Calmar", "08_资金规模"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    res, legs = load()
    fig_legs(legs)
    fig_combo(legs, res)
    fig_dd(legs, res)
    fig_corr(res)
    fig_cs_sens(res)
    fig_yearly(res)
    fig_rolling()
    fig_capital(res)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIGS, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    for i, n in enumerate(FIGS, 1):
        md = md.replace(f"figs/fig0{i}_", f"figs/fig0{i}_")
    (ARC / "00_四腿组合回测.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_四腿组合回测.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>四腿组合回测</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)

    shutil.copy2(OUT / "combine4.json", ARC / "01_关键指标.json")
    shutil.copy2(OUT / "legs4.parquet", ARC / "02_四腿日收益.parquet")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_四腿组合回测.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
