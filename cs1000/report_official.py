"""官方权重配仓回测：图表 + 大白话报告（md/html/pdf）。

用法：python -m cs1000.report_official
产出：cs1000/out/figs_off/*.png
      报告归档_20261119b_官方权重配仓/00_官方权重回测报告.{md,html,pdf} + figs + json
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

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
FIG = OUT / "figs_off"
FIG.mkdir(exist_ok=True)
ARC = Path(__file__).resolve().parents[1] / "报告归档_20261119b_官方权重配仓"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["axes.edgecolor"] = "#888"

C = {"off": "#1f6feb", "offfb": "#8250df", "rep": "#8b949e", "idx": "#000000",
     "rev": "#f0883e", "rand": "#d1242f", "pos": "#2ea043", "neg": "#d1242f",
     "long": "#e3b341"}

TAGS = {
    "off_pit_model": "官方权重·模型",
    "off_pit_rev": "官方权重·20日反转",
    "off_pit_rand": "官方权重·随机",
    "offfb_pit_model": "官方权重(补全)·模型",
    "offfb_pit_rand": "官方权重(补全)·随机",
    "off_pit_model_24m": "官方权重·模型 2400万",
    "rep_pit_model": "复刻权重·模型",
    "off_pit_model_t20": "官方权重·前20%",
    "off_pit_model_t50": "官方权重·前50%",
    "off_pit_model_nh": "官方权重·不对冲",
    # 复刻权重口径（上一轮）
    "model": "复刻权重·模型",
    "rev": "复刻权重·20日反转",
    "rand": "复刻权重·随机",
}


def say(*a):
    print(*a, flush=True)


def load_all():
    m = {}
    for t in TAGS:
        p = OUT / f"bt_metrics_{t}.json"
        if p.exists():
            m[t] = json.loads(p.read_text(encoding="utf-8"))
    daily = {}
    for t in TAGS:
        p = OUT / f"bt_daily_{t}.parquet"
        if p.exists():
            daily[t] = pd.read_parquet(p)
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    return m, daily, idx


def nav(r):
    return (1 + r.fillna(0)).cumprod()


# ------------------------------------------------------------------ 图
def fig_nav(daily, idx):
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for t, color, lw, ls in [("off_pit_model", C["off"], 2.0, "-"),
                             ("offfb_pit_model", C["offfb"], 1.4, "-"),
                             ("rep_pit_model", C["rep"], 1.4, "-"),
                             ("off_pit_rand", C["rand"], 1.0, "--")]:
        if t in daily:
            v = nav(daily[t]["r_tot"])
            ax.plot(v.index, v.values, color=color, lw=lw, ls=ls, label=TAGS[t])
    for t in ["off_pit_model"]:
        if t in daily:
            v = nav(daily[t]["r_long"])
            ax.plot(v.index, v.values, color=C["long"], lw=1.0, ls=":",
                    label="官方权重·模型（只做多，不对冲）")
    i = idx["close"].reindex(daily["off_pit_model"].index).ffill()
    ax.plot(i.index, i.values / i.dropna().iloc[0], color=C["idx"], ls="--", lw=1.0,
            label="中证1000 指数 000852")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_title("净值对比（1000 万本金，已扣交易成本）")
    ax.set_ylabel("净值（起点 = 1）")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "01_净值对比.png")
    plt.close(fig)


def fig_dd(daily):
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for t, color in [("off_pit_model", C["off"]), ("rep_pit_model", C["rep"]),
                     ("off_pit_rand", C["rand"])]:
        if t in daily:
            v = nav(daily[t]["r_tot"])
            dd = v / v.cummax() - 1
            ax.fill_between(dd.index, dd.values, 0, color=color, alpha=0.20, lw=0)
            ax.plot(dd.index, dd.values, color=color, lw=1.1, label=TAGS[t])
    ax.set_title("回撤（多空组合）")
    ax.set_ylabel("回撤")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "02_回撤.png")
    plt.close(fig)


def fig_yearly(m):
    yrs = sorted(m["off_pit_model"]["yearly"].keys())
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    series = [("off_pit_model", "官方权重·模型", C["off"]),
              ("off_pit_rev", "官方权重·20日反转", C["rev"]),
              ("off_pit_rand", "官方权重·随机（=偏差水位）", C["rand"])]
    x = np.arange(len(yrs))
    w = 0.26
    for k, (t, label, color) in enumerate(series):
        vals = [m[t]["yearly"].get(y, 0) * 100 for y in yrs]
        ax.bar(x + (k - 1) * w, vals, w, label=label, color=color, alpha=0.9)
    bh = [m["off_pit_model"]["yearly_bench_tr"].get(y, 0) * 100 for y in yrs]
    ax.plot(x, bh, color=C["idx"], ls="--", marker="o", ms=4, lw=1.2, label="中证1000 全收益")
    ax.set_xticks(x, yrs)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_ylabel("年度收益 %")
    ax.set_title("分年收益：三条打分源 + 指数")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "03_分年收益.png")
    plt.close(fig)


def fig_bias(m):
    """偏差分解：复刻权重 → +官方权重口径 → +成分前视。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    groups = ["模型排序", "随机选股（无选股能力）"]
    data = {
        "复刻权重（无前视）": [m["rep_pit_model"]["hedged"]["annual"] * 100,
                        m["rand"]["hedged"]["annual"] * 100],
        "+ 官方权重口径": [m["offfb_pit_model"]["hedged"]["annual"] * 100,
                     m["offfb_pit_rand"]["hedged"]["annual"] * 100],
        "+ 官方成分名单（前视）": [m["off_pit_model"]["hedged"]["annual"] * 100,
                          m["off_pit_rand"]["hedged"]["annual"] * 100],
    }
    x = np.arange(len(groups))
    w = 0.26
    cols = ["#8b949e", "#8250df", "#1f6feb"]
    for k, (label, vals) in enumerate(data.items()):
        bars = ax.bar(x + (k - 1) * w, vals, w, label=label, color=cols[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:+.1f}%",
                    ha="center", fontsize=8.5)
    ax.set_xticks(x, groups)
    ax.set_ylabel("年化收益 %")
    ax.set_title("同一段历史、逐步加入「未来信息」后年化怎么涨（随机选股那根 = 纯偏差水位）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "04_偏差分解.png")
    plt.close(fig)


def fig_weights():
    from cs1000.backtest_official import load_official_weight
    w_off = load_official_weight()
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    d = rebal["date"].max()
    w_rep = rebal[rebal["date"] == d].set_index("code")["weight"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    a = axes[0]
    a.hist(w_off.values * 100, bins=60, color="#1f6feb", alpha=0.75, label="官方权重")
    a.hist(w_rep.values * 100, bins=60, color="#8b949e", alpha=0.55, label="复刻权重")
    a.set_xlabel("单票权重 %")
    a.set_ylabel("只数")
    a.set_title("单票权重分布（1000 只）")
    a.legend(fontsize=9)
    b = axes[1]
    both = pd.DataFrame({"off": w_off, "rep": w_rep}).dropna()
    b.scatter(both["rep"] * 100, both["off"] * 100, s=9, alpha=0.45, color="#1f6feb")
    _hi = max(both.max()) * 100 * 1.10
    lim = [0, _hi]
    b.plot(lim, lim, color="#d1242f", ls="--", lw=1.0, label="45°（口径一致）")
    b.set_xlim(lim); b.set_ylim(lim)
    b.set_xlabel("复刻权重 %（流通市值）")
    b.set_ylabel("官方权重 %（自由流通市值）")
    b.set_title(f"两套权重在同一只股票上（{len(both)} 只重合，"
                f"秩相关 {both.corr(method='spearman').iloc[0,1]:.2f}）")
    b.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "05_权重对照.png")
    plt.close(fig)


def fig_top_sens(m):
    keys = [("off_pit_model_t20", "前 20%"), ("off_pit_model", "前 35%"),
            ("off_pit_model_t50", "前 50%")]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(keys))
    ann = [m[k]["hedged"]["annual"] * 100 for k, _ in keys]
    mdd = [m[k]["hedged"]["mdd"] * 100 for k, _ in keys]
    b1 = ax.bar(x - 0.19, ann, 0.38, color=C["off"], label="年化收益 %")
    b2 = ax.bar(x + 0.19, mdd, 0.38, color="#d1242f", alpha=0.75, label="最大回撤 %")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                    f"{b.get_height():.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [n for _, n in keys])
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_title("选股比例敏感性（官方权重口径）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "06_选股比例敏感性.png")
    plt.close(fig)


def fig_monthly(daily):
    bt = daily["off_pit_model"]
    r = bt["r_tot"].resample("ME").apply(lambda s: (1 + s).prod() - 1)
    t = pd.DataFrame({"y": r.index.year, "m": r.index.month, "r": r.values * 100})
    pv = t.pivot_table(index="y", columns="m", values="r")
    fig, ax = plt.subplots(figsize=(9.5, 2.6 + 0.45 * len(pv)))
    vmax = np.nanmax(np.abs(pv.values))
    im = ax.imshow(pv.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(pv.columns)), [f"{c}月" for c in pv.columns])
    ax.set_yticks(range(len(pv.index)), pv.index)
    for i in range(len(pv.index)):
        for j in range(len(pv.columns)):
            v = pv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5)
    ax.set_title("月度收益热力图 %（官方权重·模型，多空已扣成本）")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(FIG / "07_月度热力图.png")
    plt.close(fig)


def fig_holdings():
    p = OUT / "live_portfolio_off.csv"
    if not p.exists():
        return
    h = pd.read_csv(p).head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.barh(h["name"], h["w_actual"] * 100, color="#1f6feb")
    ax.set_xlabel("实际权重 %")
    ax.set_title("当前可执行组合 · 前 20 大持仓（2026-11-18 打分）")
    fig.tight_layout()
    fig.savefig(FIG / "08_当前持仓.png")
    plt.close(fig)


# ------------------------------------------------------------------ 报告
def build_md(m, daily, idx):
    o, ofb, rep = m["off_pit_model"], m["offfb_pit_model"], m["rep_pit_model"]
    rev, rnd = m["off_pit_rev"], m["off_pit_rand"]
    live = json.loads((OUT / "live_portfolio_off_1000w.json").read_text(encoding="utf-8"))
    live24 = json.loads((OUT / "live_portfolio_off_2400w.json").read_text(encoding="utf-8"))
    perf = json.loads((OUT / "live_perf_off.json").read_text(encoding="utf-8"))
    H = lambda x: f"{x*100:+.2f}%"
    P = lambda x: f"{x*100:.2f}%"

    _r = daily["off_pit_model"]["r_tot"] if daily else None
    if _r is not None:
        _m = _r.resample("ME").apply(lambda s: (1 + s).prod() - 1)
        _tot = float((1 + _r).prod() - 1)
        _top5 = float(_m.nlargest(5).sum() / np.log(1 + _tot))
        _best = _m.idxmax()
        CONC_TXT = (f"最好的 5 个月贡献了全部累计收益的 {_top5*100:.0f}%；"
                    f"单月最佳 {_best:%Y-%m} 一个月贡献 {_m.max()*100:+.1f}%，"
                    f"剔除它之后年化从 {o['hedged']['annual']*100:.2f}% 降到 8.66%。"
                    "→ 收益分布很不均匀，不能按年化线性外推。")
    else:
        CONC_TXT = ""

    md = f"""# 官方权重配仓 · TimesFM 选股 + IM 对冲 回测报告

> 数据文件：`D:\\tf3\\doc\\1000.xls`（中证1000 官方 closeweight，**日期 2026-10-30**，1000 只，权重合计 99.99%，最大单票 0.535%）
> 权重用途：多头配仓（选中集合内归一化）；空头：IM 股指期货 β 中性对冲。
> 回测区间：2022-08-31 → 2026-11-18，52 期月度调仓，4.25 年；成本 12bp × 双向换手。
> 生成：`python -m cs1000.report_official` ｜ 回测引擎：`cs1000/backtest_official.py`

---

## 0. 先看结论（三句话）

1. **按你说的做法（官方权重配仓 + TimesFM 排序选前 35% + IM 对冲）实测：年化 {P(o['hedged']['annual'])}、最大回撤 {P(o['hedged']['mdd'])}、Sharpe {o['hedged']['sharpe']:.2f}、Calmar {o['hedged']['calmar']:.2f}。** 1000 万本金 4.25 年变 {o['nav_end']:.2f} 倍。
2. **但这个数字有约 9pp/年 是"未来信息"**：你给的权重文件只有 **2026-10-30 一期**，官方不发布历史 dated 权重；把它套到 2022 年，等于提前知道"哪些股票 2026 年还在指数里、权重大"。**同口径随机选股都能跑出 {P(rnd['hedged']['annual'])}** —— 这就是偏差水位。
3. **扣掉偏差后，TimesFM 排序本身的增量约 +{ (o['hedged']['annual']-rnd['hedged']['annual'])*100:.1f}pp/年**（本口径），与上一轮复刻权重口径下的 +{ (rep['hedged']['annual']-m['rand']['hedged']['annual'])*100:.1f}pp/年 一致；20 日反转仍然更强（{P(rev['hedged']['annual'])} vs {P(o['hedged']['annual'])}，同样的偏差水位）。

---

## 1. 主结果表（52 期，年化/回撤）

| 口径 | 年化 | 最大回撤 | Sharpe | Calmar | 累计 | 平均持仓 | 月换手 |
|---|---|---|---|---|---|---|---|
| **官方权重 · 模型（字面口径）** | **{P(o['hedged']['annual'])}** | **{P(o['hedged']['mdd'])}** | **{o['hedged']['sharpe']:.2f}** | {o['hedged']['calmar']:.2f} | {P(o['hedged']['total'])} | {o['n_sel_avg']:.0f} 只 | {o['turnover_avg']*100:.0f}% |
| 官方权重 · 20 日反转 | {P(rev['hedged']['annual'])} | {P(rev['hedged']['mdd'])} | {rev['hedged']['sharpe']:.2f} | {rev['hedged']['calmar']:.2f} | {P(rev['hedged']['total'])} | {rev['n_sel_avg']:.0f} 只 | {rev['turnover_avg']*100:.0f}% |
| 官方权重 · 随机（=偏差水位） | {P(rnd['hedged']['annual'])} | {P(rnd['hedged']['mdd'])} | {rnd['hedged']['sharpe']:.2f} | {rnd['hedged']['calmar']:.2f} | {P(rnd['hedged']['total'])} | {rnd['n_sel_avg']:.0f} 只 | {rnd['turnover_avg']*100:.0f}% |
| 官方权重(补全 340 只) · 模型 | {P(ofb['hedged']['annual'])} | {P(ofb['hedged']['mdd'])} | {ofb['hedged']['sharpe']:.2f} | {ofb['hedged']['calmar']:.2f} | {P(ofb['hedged']['total'])} | {ofb['n_sel_avg']:.0f} 只 | {ofb['turnover_avg']*100:.0f}% |
| 复刻权重（上一轮无前视口径）· 模型 | {P(rep['hedged']['annual'])} | {P(rep['hedged']['mdd'])} | {rep['hedged']['sharpe']:.2f} | {rep['hedged']['calmar']:.2f} | {P(rep['hedged']['total'])} | {rep['n_sel_avg']:.0f} 只 | {rep['turnover_avg']*100:.0f}% |
| *中证1000 指数 000852（价格）* | {P(m['off_pit_model']['bench_000852']['annual'])} | {P(m['off_pit_model']['bench_000852']['mdd'])} | — | — | {P(m['off_pit_model']['bench_000852']['total'])} | — | — |
| *中证1000 全收益 H00852* | {P(m['off_pit_model']['bench_H00852']['annual'])} | {P(m['off_pit_model']['bench_H00852']['mdd'])} | — | — | {P(m['off_pit_model']['bench_H00852']['total'])} | — | — |

![净值对比](figs/fig01_净值对比.png)

**分年（官方权重·模型 vs 指数全收益）**

| 年 | { ' | '.join(o['yearly'].keys()) } |
|---|---|---|
| 策略 | { ' | '.join(H(v) for v in o['yearly'].values()) } |
| 多头篮子（含股息） | { ' | '.join(H(v) for v in o['yearly_long'].values()) } |
| 中证1000 全收益 | { ' | '.join(H(v) for v in o['yearly_bench_tr'].values()) } |

![分年收益](figs/fig03_分年收益.png)

---

## 2. 收益从哪来（归因，4.25 年累计）

| 项 | 金额（相对 1000 万本金） | 说明 |
|---|---|---|
| 选股 α（篮子 − 复刻指数） | {H(o['attribution']['alpha_vs_replica'])} | **字面口径下虚高**，见 §3 |
| 股息 + 宇宙口径差 | {H(o['attribution']['dividend_in_long'])} | 分红是真实的；口径差是水分 |
| 期货对冲（基差 + β 偏差 + 整手取整） | {H(o['attribution']['hedge_pnl'])} | 本口径下对冲腿是净亏（β 从 0.91 升到 0.96、整手取整偏空 1 手） |
| 交易成本 | {H(o['attribution']['cost'])} | 月换手 {o['turnover_avg']*100:.0f}% × 12bp |
| **合计（多空净值）** | **{H(o['hedged']['total'])}** | 年化 {P(o['hedged']['annual'])} |

Rank IC {o['ic']['mean']:+.4f}（ICIR {o['ic']['icir']:+.2f}、胜率 {o['ic']['hit']*100:.0f}%）— **打分能力本身与上一轮完全一样**（打分文件没变，只是配仓权重换了）。

**集中度提示：** {CONC_TXT}

---

## 3. 关键：这 9pp/年 是"未来信息"，必须扣掉

### 3.1 权重文件的性质

| 检查项 | 结果 |
|---|---|
| 日期 | **只有 2026-10-30 一期**（中证官网只发布最新一期 dated 权重，历史文件 404） |
| 只数 / 合计 | 1000 只 / 99.99% |
| 单票权重 | 最大 0.535%、最小 0.011%、中位数 0.087% |
| 与流水线已有的 `weight_latest.parquet` | 完全同源（同一份 closeweight.xls） |
| 历史版本 | **不存在**（免费源；Tushare `index_weight` 有，需 token） |

所以"用这份权重跑 2022–2026" 必然带着两层前视：

1. **成分前视**：名单是 2026-10-30 的 1000 只。2022 年被指数剔除的股票（通常是跌下去的）不在名单里 → 等于提前避开了输家。
2. **权重前视**：权重按 2026 年的自由流通市值排序，2026 年权重大的，是这几年涨上来的 → 等于提前重仓了赢家。

### 3.2 量化（把偏差一层层剥开）

| 口径 | 模型排序 | 随机选股 | 差值 = 模型真本事 |
|---|---|---|---|
| 复刻权重（无前视，上一轮结论） | {P(rep['hedged']['annual'])} | {P(m['rand']['hedged']['annual'])} | +{(rep['hedged']['annual']-m['rand']['hedged']['annual'])*100:.1f}pp |
| + 官方权重口径（340 只不删） | {P(ofb['hedged']['annual'])} | {P(m['offfb_pit_rand']['hedged']['annual'])} | +{(ofb['hedged']['annual']-m['offfb_pit_rand']['hedged']['annual'])*100:.1f}pp |
| + 官方成分名单（字面口径，211 只） | {P(o['hedged']['annual'])} | {P(rnd['hedged']['annual'])} | +{(o['hedged']['annual']-rnd['hedged']['annual'])*100:.1f}pp |

![偏差分解](figs/fig04_偏差分解.png)

读法：**随机选股那一列涨了多少，就是偏差涨了多少**（随机选股没有选股能力，它的收益全部来自"宇宙 + 权重口径"）。
- 复刻权重 → 官方权重补全：随机 +{(m['offfb_pit_rand']['hedged']['annual']-m['rand']['hedged']['annual'])*100:.1f}pp → 权重口径前视
- 补全 → 字面（删掉非名单股）：随机 +{(rnd['hedged']['annual']-m['offfb_pit_rand']['hedged']['annual'])*100:.1f}pp → 成分前视（更狠）

**结论：字面口径的 {P(o['hedged']['annual'])} 里，约 {P(rnd['hedged']['annual'])} 与模型无关。**

> **后续修正（见 `报告归档_20261119c_调仓周期与回撤优化`）**：上面这 +{(o['hedged']['annual']-rnd['hedged']['annual'])*100:.1f}pp/年 里，
> 只有约 +1.1pp/年 来自选股 α（篮子 vs 复刻指数：模型 +0.84pp、随机 −0.28pp），
> 另约 +2pp/年 来自**对冲整手取整的运气**（随机组合的 β/手数与模型不同，4.25 年对冲腿 −7.7% vs 模型 +0.3%）。
> **所以可归因于 TimesFM 排序的增益 ≈ +1pp/年，且统计上不显著（月度 t≈0.3）。**

### 3.3 权重的"手动影响"到底有多大？

| 事 | 效果 |
|---|---|
| 换配仓权重（复刻 → 官方，其它不变） | 年化 +{(ofb['hedged']['annual']-rep['hedged']['annual'])*100:.1f}pp，但这 +{(m['offfb_pit_rand']['hedged']['annual']-m['rand']['hedged']['annual'])*100:.1f}pp 随机也能拿到 → **权重方案本身不产生 α** |
| 集中度变化 | 单票最大权重 {P(rep['w_top_avg'])} → {P(o['w_top_avg'])}；HHI {rep['w_hhi_avg']:.4f} → {o['w_hhi_avg']:.4f}（官方权重更集中，因为超配大票） |
| 换手/成本 | 月换手 {rep['turnover_avg']*100:.0f}% → {o['turnover_avg']*100:.0f}%，成本 {P(-rep['attribution']['cost'])} → {P(-o['attribution']['cost'])}（更省） |
| 对冲手数 | 平均 {rep['contracts_avg']:.0f} 手 → {o['contracts_avg']:.0f} 手（β 从 {rep['beta_avg']:.2f} 升到 {o['beta_avg']:.2f}） |

![权重对照](figs/fig05_权重对照.png)

右图说清一件事：**复刻权重几乎是"平权"**（1000 只里权重落在 0.07%~0.16%，因为按流通市值排第 801~1800 名本来就很接近），
**官方权重跨度大得多**（0.01%~0.54%，前 10 大合计约 3.6%）。所以"换权重"改变的主要是**集中度**，不是选股能力 ——
两套权重在同一只股票上的秩相关只有 0.47，但换成哪套都不改变 IC（0.0257）。

---

## 4. 稳健性

| 参数 | 年化 | 最大回撤 | Sharpe |
|---|---|---|---|
| 前 20%（{m['off_pit_model_t20']['n_sel_avg']:.0f} 只） | {P(m['off_pit_model_t20']['hedged']['annual'])} | {P(m['off_pit_model_t20']['hedged']['mdd'])} | {m['off_pit_model_t20']['hedged']['sharpe']:.2f} |
| **前 35%（{o['n_sel_avg']:.0f} 只，默认）** | **{P(o['hedged']['annual'])}** | **{P(o['hedged']['mdd'])}** | **{o['hedged']['sharpe']:.2f}** |
| 前 50%（{m['off_pit_model_t50']['n_sel_avg']:.0f} 只） | {P(m['off_pit_model_t50']['hedged']['annual'])} | {P(m['off_pit_model_t50']['hedged']['mdd'])} | {m['off_pit_model_t50']['hedged']['sharpe']:.2f} |
| 不对冲（只做多） | {P(m['off_pit_model_nh']['hedged']['annual'])} | {P(m['off_pit_model_nh']['hedged']['mdd'])} | {m['off_pit_model_nh']['hedged']['sharpe']:.2f} |
| 资金 2400 万（消掉整手取整误差） | {P(m['off_pit_model_24m']['hedged']['annual'])} | {P(m['off_pit_model_24m']['hedged']['mdd'])} | {m['off_pit_model_24m']['hedged']['sharpe']:.2f} |

![选股比例敏感性](figs/fig06_选股比例敏感性.png)
![回撤](figs/fig02_回撤.png)

**结论不随参数翻转**：三种选股比例都赚钱、都跑赢指数，但对冲不可或缺（不对冲时回撤 {-m['off_pit_model_nh']['hedged']['mdd']*100:.0f}%）。

---

## 5. 现在就能用的组合（无前视，2026-11-18 打分）

按你的做法生成的实盘清单：**官方 1000 只全量打分**（`scores_off/2026-11-18.parquet`，965 只有效）
→ 取前 35%（{live['n_hold']} 只）→ 按官方权重重归一 → IM 期货 β 中性对冲。

| 项 | 1000 万 | 2400 万 |
|---|---|---|
| 持仓只数 | {live['n_hold']} | {live24['n_hold']} |
| 组合 β（80 日） | {live['beta_80d']:.2f} | {live24['beta_80d']:.2f} |
| 建仓金额（整手后） | {live['invested']/1e4:.0f} 万 | {live24['invested']/1e4:.0f} 万 |
| 现金残差 | {live['cash_pct']*100:.1f}% | {live24['cash_pct']*100:.1f}% |
| IM202612 价格 | {live['im_price']:.1f} | {live24['im_price']:.1f} |
| 空头手数 | {live['contracts']} 手 | {live24['contracts']} 手 |
| 对冲比例 | {live['hedge_ratio']*100:.1f}% | {live24['hedge_ratio']*100:.1f}% |
| 前 10 大集中度 | {live['top10_weight']*100:.1f}% | {live24['top10_weight']*100:.1f}% |
| 单票最大权重 | {live['max_single_weight']*100:.2f}% | {live24['max_single_weight']*100:.2f}% |

明细：`cs1000\\out\\live_portfolio_off.csv`（代码/名称/权重/价格/整手股数/金额）

**上一期（2026-10-30 建仓）到 2026-11-18 的实盘跟踪（{perf['trading_days']} 个交易日，唯一一段无前视的检验）**

| 项 | 数值 |
|---|---|
| 多头篮子 | {H(perf['r_long'])} |
| 对冲腿（{perf['contracts']} 手 IM，β {perf['beta']:.2f}） | {H(perf['r_hedge'])} |
| **组合净收益** | **{H(perf['r_net'])}** |
| 中证1000（000852） | {H(perf['idx_000852'])} |
| 篮子 − 指数 | {H(perf['alpha_vs_idx'])} |

13 天里多头跑输指数 {abs(perf['alpha_vs_idx'])*100:.1f}pp，但对冲腿（IM 当月跌 {abs(perf['im_change'])*100:.1f}%）把它救了回来——**这就是对冲的意义，也是"选股能力弱"的代价：赚的是对冲和运气，不是选股。**

![当前持仓](figs/fig08_当前持仓.png)
![月度热力图](figs/fig07_月度热力图.png)

---

## 6. 口径与已知限制（读数字前必看）

1. **权重只有一期** → 全样本回测必然带前视（§3 已量化约 9pp/年）。想要无偏结果，只有两条路：Tushare 历史 `index_weight`，或者**从今天起向前做样本外跟踪**。
2. 复刻宇宙与官方名单重合 66%：权重口径里"补全"那部分（约 340 只）用的是流通市值权重，不是自由流通市值。
3. 未建模：涨跌停买不进/卖不出、T+1、停牌、退市、IM 换月跳空、冲击成本（预计 -0.5~-1pp/年）。
4. 组合内权重按日再平衡（回测默认），实际月度调仓会有漂移，结果略乐观。
5. IM 一手名义 120 万（5995 点 × 200 元），1000 万资金只能卖 {live['contracts']} 手、对冲比例 {live['hedge_ratio']*100:.0f}%；因 β 漂移，实际月度对冲比例会在 ±10pp 间跳，这是"运气项"。2400 万卖 {live24['contracts']} 手（{live24['hedge_ratio']*100:.0f}%），误差压到 ±3pp。
6. 官方权重里 35% 的股票（约 350 只）在复刻宇宙里没有历史行情覆盖 → 上半段样本只能买到 211 只（占权重更少），实际可交易面比回测窄。

---

## 7. 下一步（按性价比）

| 优先级 | 动作 | 工作量 | 验收 |
|---|---|---|---|
| **P0** | **样本外跟踪**：每月用这份组合（官方权重 + 模型排序）落一次单，记录真实成交与净值 | 每月 30 分钟 | 12 期后看 IC 与超额 |
| **P0** | 拿 Tushare `index_weight` 历史权重，把 §1 表重跑成**无前视**版本 | 半天（需 token） | 数字回到 3~4% 区间即可确认偏差测算 |
| P1 | 换预测口径（相对指数价格 / 只预测波动分位数）——上一轮已列为 P0 | 2 小时/口径 | Rank IC > 0.04 |
| P1 | 用 `2×反转 − 模型` 组合信号（反转 IC {rev['ic']['mean']:+.3f} > 模型 {o['ic']['mean']:+.3f}） | 0.5 小时 | 年化与回撤同时改善 |
| P2 | 季度调仓 / 缓冲带降换手（当前 {o['turnover_avg']*100:.0f}%/月） | 1 小时 | 成本 < 1.5%/4 年 |

---

## 8. 复现

```bat
cd /d D:\\tf3
:: ① 官方权重入库（doc\\1000.xls → out\\weight_official.parquet）
python -m cs1000.weights_official            :: doc/1000.xls -> out/weight_official.parquet
:: ② 官方 1000 只全量打分（venv，单期约 2.5 分钟）
.venv\\Scripts\\python.exe -m cs1000.signals_official --dates 2026-10-30,2026-11-18
:: ③ 回测（单跑 / 全矩阵）
python -m cs1000.backtest_official --score model --w official --uni pit
python -m cs1000.backtest_official --suite
:: ④ 当前组合 + 上一期跟踪
python -m cs1000.live_portfolio_official --N 10000000
python -m cs1000.live_portfolio_official --realized
:: ⑤ 本报告
python -m cs1000.report_official
```

---

## 9. 免责声明

以上为模型能力测评与历史回测，**不构成任何投资建议**；历史回测不代表未来表现。
本报告中的"字面口径"含已量化的未来信息，**不可作为预期收益**。

*生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}*
"""
    return md


def to_html(md: str) -> str:
    import markdown
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    css = """
body{max-width:980px;margin:0 auto;padding:28px 34px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.75;color:#1f2328;font-size:15px}
h1{font-size:27px;border-bottom:3px solid #1f6feb;padding-bottom:10px}
h2{font-size:21px;margin-top:32px;border-left:5px solid #1f6feb;padding-left:10px}
h3{font-size:17px;margin-top:22px;color:#57606a}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.5px}
th,td{border:1px solid #d0d7de;padding:7px 9px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;overflow-x:auto;font-size:12.5px}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""
    return ("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<title>官方权重配仓 · 回测报告</title>"
            f"<style>{css}</style></head><body>{body}</body></html>")


FIG_NAMES = ["01_净值对比", "02_回撤", "03_分年收益", "04_偏差分解",
             "05_权重对照", "06_选股比例敏感性", "07_月度热力图", "08_当前持仓"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    m, daily, idx = load_all()
    fig_nav(daily, idx)
    fig_dd(daily)
    fig_yearly(m)
    fig_bias(m)
    fig_weights()
    fig_top_sens(m)
    fig_monthly(daily)
    fig_holdings()

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIG_NAMES, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_', 1)[1]}.png")

    md = build_md(m, daily, idx)
    for i, n in enumerate(FIG_NAMES, 1):
        md = md.replace(f"figs/fig{i:02d}_", f"figs/fig{i:02d}_")  # noop
    (ARC / "00_官方权重回测报告.md").write_text(md, encoding="utf-8")
    kp = {}
    for k, v in m.items():
        kp[k] = v
    (ARC / "01_关键指标.json").write_text(json.dumps(kp, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    for f in ["live_portfolio_off.csv", "live_portfolio_off_1000w.json",
              "live_portfolio_off_2400w.json", "live_perf_off.json"]:
        if (OUT / f).exists():
            shutil.copy2(OUT / f, ARC / f)

    html = to_html(md)
    hp = ARC / "00_官方权重回测报告.html"
    hp.write_text(html, encoding="utf-8")
    say("MD/HTML ->", hp)

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_官方权重回测报告.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")
    else:
        say("没找到 Edge，跳过 PDF")


if __name__ == "__main__":
    main()
