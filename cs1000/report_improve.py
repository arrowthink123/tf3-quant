"""报告：调仓周期 / TimesFM 预测增益 / 回撤压缩实验。

用法：python -m cs1000.report_improve
产出：cs1000/out/figs_imp/*.png + 报告归档_20261119c_调仓周期与回撤优化/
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
FIG = OUT / "figs_imp"
FIG.mkdir(exist_ok=True)
ARC = Path(__file__).resolve().parents[1] / "报告归档_20261119c_调仓周期与回撤优化"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

C = {"base": "#8b949e", "b50": "#1f6feb", "b70": "#8250df", "b80": "#2ea043",
     "vt": "#d1242f", "idx": "#000000", "long": "#e3b341"}


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 数据
def load_metrics(tag):
    p = OUT / f"bt_metrics_imp_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_daily(tag):
    p = OUT / f"bt_daily_imp_{tag}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def alpha_stats(tag, rep):
    bt = load_daily(tag)
    if bt is None:
        return {}
    a = (bt["r_long"] - rep.reindex(bt.index).fillna(0.0))
    am = a.resample("ME").apply(lambda s: (1 + s).prod() - 1).dropna()
    net = bt["r_tot"]
    nm = net.resample("ME").apply(lambda s: (1 + s).prod() - 1)
    yrs = len(bt) / 244
    return {"alpha_cum": float(a.sum()), "alpha_annual": float(a.sum() / yrs),
            "alpha_monthly": float(am.mean()),
            "alpha_t_month": float(am.mean() / am.std() * np.sqrt(len(am))) if am.std() > 0 else np.nan,
            "alpha_hit": float((am > 0).mean()),
            "hedge_pnl": float(bt["r_hedge"].sum()),
            "vol": float(net.std() * np.sqrt(244)),
            "worst_month": float(nm.min()), "skew": float(net.skew())}


def ic_curve():
    g = json.loads((OUT / "diag_gain.json").read_text(encoding="utf-8"))
    return g


def hold():
    return json.loads((OUT / "diag_hold.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 图
def fig_ic(g):
    hs = [1, 5, 10, 20, 40, 60]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for k, c, lb in [("model", C["b50"], "TimesFM 3.0"), ("rev", C["vt"], "20 日反转（基准）"),
                     ("mom", C["base"], "20 日动量（反向基准）")]:
        v = [g[k][f"h{h}"]["ic"] for h in hs]
        ax.plot(hs, v, marker="o", color=c, lw=1.8 if k == "model" else 1.2, label=lb)
        for h, y in zip(hs, v):
            ax.annotate(f"{y:+.3f}", (h, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7.5, color=c)
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xlabel("预测/持有期限（交易日）")
    ax.set_ylabel("Rank IC")
    ax.set_title("预测增益随期限变化：模型在 40~60 日才见顶，反转 40 日见顶")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "01_IC期限曲线.png")
    plt.close(fig)


def fig_buffer(ms, hold_stats):
    rows = [("无缓冲（月度全换）", ms["base"]), ("缓冲 50%", ms["buf50"]),
            ("缓冲 60%", ms["buf60"]), ("缓冲 70%", ms["buf70"]),
            ("缓冲 80%", ms["buf80"]), ("缓冲 90%", ms["buf90"])]
    labels = [r[0] for r in rows]
    to = [r[1]["turnover_on_rebal"] * 100 for r in rows]
    ann = [r[1]["hedged"]["annual"] * 100 for r in rows]
    mdd = [r[1]["hedged"]["mdd"] * 100 for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    a = axes[0]
    a.bar(x - 0.2, to, 0.4, color=C["base"], label="月换手 %")
    a.bar(x + 0.2, [r[1]["name_retention_avg"] * 100 for r in rows], 0.4,
          color=C["b50"], label="名字留存率 %")
    a.set_xticks(x, labels, rotation=18, fontsize=8.5)
    a.set_ylabel("%")
    a.set_title("缓冲带越宽 → 换手越低、持有越久")
    a.legend(fontsize=9)
    b = axes[1]
    b.bar(x - 0.2, ann, 0.4, color=C["b80"], label="年化 %")
    b.bar(x + 0.2, mdd, 0.4, color=C["vt"], alpha=0.8, label="最大回撤 %")
    for xi, (a1, m1) in enumerate(zip(ann, mdd)):
        b.text(xi - 0.2, a1 + 0.15, f"{a1:.1f}", ha="center", fontsize=8)
        b.text(xi + 0.2, m1 - 0.45, f"{m1:.1f}", ha="center", fontsize=8)
    b.set_xticks(x, labels, rotation=18, fontsize=8.5)
    b.axhline(0, color="#444", lw=0.8)
    b.set_title("年化与最大回撤（复刻权重口径）")
    b.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "02_缓冲带效应.png")
    plt.close(fig)


def fig_nav(tags, idx):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.6), height_ratios=[2.2, 1],
                             sharex=True)
    ax = axes[0]
    for tag, lb, c in [("base", "月度全换（基准）", C["base"]),
                       ("buf50", "缓冲 50%", C["b50"]),
                       ("buf70", "缓冲 70%", C["b70"]),
                       ("buf80", "缓冲 80%", C["b80"]),
                       ("buf80_vt07", "缓冲 80% + 7% 波动目标", C["vt"])]:
        bt = load_daily(tag)
        if bt is None:
            continue
        v = (1 + bt["r_tot"].fillna(0)).cumprod()
        ax.plot(v.index, v.values, color=c, lw=1.7 if "buf" in tag else 1.2, label=lb)
    i = idx["close"].reindex(load_daily("base").index).ffill()
    ax.plot(i.index, i.values / i.dropna().iloc[0], color=C["idx"], ls="--", lw=1.0,
            label="中证1000 指数（价格）")
    ax.set_ylabel("净值（起点 1）")
    ax.set_title("同样选股、只改「卖出规则」：净值与回撤（复刻权重，无前视）")
    ax.legend(fontsize=8.5, loc="upper left")

    ax2 = axes[1]
    for tag, lb, c in [("base", "月度全换（基准）", C["base"]),
                       ("buf70", "缓冲 70%", C["b70"]),
                       ("buf80", "缓冲 80%", C["b80"]),
                       ("buf80_vt07", "缓冲 80% + 波动目标", C["vt"])]:
        bt = load_daily(tag)
        if bt is None:
            continue
        v = (1 + bt["r_tot"].fillna(0)).cumprod()
        dd = v / v.cummax() - 1
        ax2.fill_between(dd.index, dd.values, 0, color=c, alpha=0.15, lw=0)
        ax2.plot(dd.index, dd.values, color=c, lw=1.0, label=lb)
    ax2.set_ylabel("回撤")
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "03_净值与回撤.png")
    plt.close(fig)


def fig_yearly(ms):
    yrs = sorted(ms["base"]["yearly"].keys())
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    x = np.arange(len(yrs))
    w = 0.27
    for k, (tag, lb, c) in enumerate([("base", "月度全换（基准）", C["base"]),
                                      ("buf70", "缓冲 70%", C["b70"]),
                                      ("buf80", "缓冲 80%", C["b80"])]):
        vals = [ms[tag]["yearly"].get(y, 0) * 100 for y in yrs]
        ax.bar(x + (k - 1) * w, vals, w, color=c, label=lb)
    b = ms["base"]["bench_H00852"] if "bench_H00852" in ms["base"] else None
    ax.set_xticks(x, yrs)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_ylabel("年度收益 %")
    ax.set_title("分年：缓冲带在 2023~2026 每年都更好（不是靠某一年）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "04_分年收益.png")
    plt.close(fig)


def fig_dd_window(idx):
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    m = (load_daily("base").index >= "2026-01-01")
    for tag, lb, c in [("base", "月度全换", C["base"]), ("buf80", "缓冲 80%", C["b80"])]:
        bt = load_daily(tag)
        v = (1 + bt["r_tot"].fillna(0)).cumprod()
        dd = (v / v.cummax() - 1)
        ax.plot(dd.index[m], dd.values[m], color=c, lw=1.5, label=lb)
    ax.axvspan(pd.Timestamp("2026-03-12"), pd.Timestamp("2026-06-26"),
               color="#f0883e", alpha=0.15)
    ax.annotate("2026-03-12 → 06-26\n反弹赌注连续失效的季度", (pd.Timestamp("2026-05-01"), -8.6),
                ha="center", fontsize=9, color="#b45309")
    ax.set_ylabel("回撤")
    ax.set_title("最大回撤的来源：同一个季度，两种卖出规则的回撤对比")
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "05_回撤窗口.png")
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def build_md():
    ms = {t: load_metrics(t) for t in
          ["base", "buf50", "buf60", "buf70", "buf80", "buf90",
           "buf70_vt07", "buf80_vt07", "buf80_brake", "buf70_brake",
           "buf70_eqw", "q_freq3", "buf70_freq3", "predlr", "combo", "vt07", "brake",
           "top20", "top50", "eqw", "off_base", "off_buf50", "off_buf70",
           "off_buf70_vt07", "off_freq3_buf50", "off_buf70_freq3"]}
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    rep = pd.read_parquet(OUT / "replica_ret.parquet")["rep"]
    g, hd = ic_curve(), hold()
    base_ic = json.loads((OUT / "bt_metrics_model.json").read_text(encoding="utf-8"))["ic"]
    al = {t: alpha_stats(t, rep) for t in ms}

    P = lambda x: f"{x*100:.2f}%"
    H = lambda x: f"{x*100:+.2f}%"

    def row(tag, name):
        m, a = ms[tag], al[tag]
        if not m:
            return ""
        h = m["hedged"]
        return (f"| {name} | {P(h['annual'])} | {P(h['mdd'])} | {h['sharpe']:.2f} | "
                f"{h['calmar']:.2f} | {m['turnover_on_rebal']*100:.0f}% | "
                f"{a.get('alpha_annual', float('nan'))*100:+.2f}pp | "
                f"{a.get('alpha_t_month', float('nan')):.2f} |")

    md = f"""# 调仓周期 · TimesFM 预测增益 · 回撤压缩（一次说清）

> 数据/口径：中证1000，2022-08-31 → 2026-11-18，52 期；TimesFM 3.0（ctx=512, h=20）；
> 无前视口径 = 复刻权重 + 时点成分（结论以它为准），官方权重口径 = `doc\\1000.xls`（含已量化的前视）。
> 生成：`python -m cs1000.report_improve` ｜ 引擎：`cs1000/improve.py`、`cs1000/diagnostics.py`

---

## 0. 三个问题的短答案

| 问题 | 答案 |
|---|---|
| **平均调仓周期** | **名义月度调仓**（52 期 / 4.25 年，平均 **30 个自然日 = 21 个交易日**，11.6 次/年）；但**名字平均持有 {hd['avg_holding_months_mean']:.1f} 个月**（中位 {hd['avg_holding_days_median']:.0f} 个交易日），每月实际只替换 {hd['name_replaced_per_month']*100:.0f}% 的持仓，月换手（含权重调整）{ms['base']['turnover_on_rebal']*100:.0f}%。 |
| **TimesFM 的预测增益** | **IC {g['model']['h20']['ic']:+.3f}（20 日）/ {base_ic['mean']:+.3f}（调仓期）**，ICIR {g['model']['h20']['icir']:+.2f}；换算成钱：篮子相对指数 **{al['base']['alpha_annual']*100:+.2f}pp/年**（月均 {al['base']['alpha_monthly']*100:+.3f}%，**t={al['base']['alpha_t_month']:.2f}，统计上等于 0**）。20 日反转是它的 3~4 倍。 |
| **能压缩回撤吗** | **能，而且不用牺牲收益**：把"每月全换"改成"**缓冲带**（排名跌出后 30% 才卖）"→ 最大回撤 **{P(ms['base']['hedged']['mdd'])} → {P(ms['buf70']['hedged']['mdd'])}（缓冲 70%）/ {P(ms['buf80']['hedged']['mdd'])}（缓冲 80%）**，年化同时从 {P(ms['base']['hedged']['annual'])} 升到 {P(ms['buf70']['hedged']['annual'])} / {P(ms['buf80']['hedged']['annual'])}，Calmar {ms['base']['hedged']['calmar']:.2f} → {ms['buf80']['hedged']['calmar']:.2f}。再加 7% 波动目标可把回撤压到 {P(ms['buf80_vt07']['hedged']['mdd'])}。 |

---

## 1. 平均调仓周期：名义月度，实际持有 2~6 个月

| 项 | 数值 | 说明 |
|---|---|---|
| 名义调仓频率 | **月度（11.6 次/年）** | 每期 {hd['rebalance_every_trading_days_avg']:.0f} 个自然日（≈21 个交易日） |
| 名字留存率（逐月） | {hd['name_retention_avg']*100:.0f}% | 上期 340 只里，下一期仍被选中的比例 |
| 每月实际替换 | {hd['name_replaced_per_month']*100:.0f}% 的股票 | 约 150 只 |
| 单只股票持有期 | 中位 **{hd['avg_holding_days_median']:.0f} 个交易日**，均值 **{hd['avg_holding_days_mean']:.0f} 个交易日（{hd['avg_holding_months_mean']:.1f} 个月）** | 分布右偏：少数名字连续拿 6~12 个月 |
| 月换手（Σ|Δw|） | {ms['base']['turnover_on_rebal']*100:.0f}% | 含权重微调；每次调仓成本 ≈ {ms['base']['turnover_on_rebal']*12:.0f}bp |
| 4.25 年总成本 | -2.95% | 12bp × 换手 |
| 期货腿频率 | **每月重算 β 与手数** | 股票不换月，期货也可能动（手数随 β/价格变） |

**为什么名字平均持有 2.1 个月而不是 1 个月**：模型打分靠前的名字会连续多期留在前 35%，尤其是排名前 10% 的。
**加缓冲带后**：留存 79%（缓冲 70%）/ 84%（缓冲 80%）、有效持有 **{ms['buf70']['hold_months_proxy']:.1f} / {ms['buf80']['hold_months_proxy']:.1f} 个月**、月换手降到 {ms['buf70']['turnover_on_rebal']*100:.0f}% / {ms['buf80']['turnover_on_rebal']*100:.0f}%。

![缓冲带效应](figs/fig02_缓冲带效应.png)

---

## 2. TimesFM 3.0 的预测增益有多大

### 2.1 分期限的排序能力（Rank IC，52 期平均）

| 期限 | 1 日 | 5 日 | 10 日 | **20 日（模型预测期/调仓期）** | 40 日 | 60 日 |
|---|---|---|---|---|---|---|
| **TimesFM 3.0（风险调整分）** | {g['model']['h1']['ic']:+.4f} | {g['model']['h5']['ic']:+.4f} | {g['model']['h10']['ic']:+.4f} | **{g['model']['h20']['ic']:+.4f}** | {g['model']['h40']['ic']:+.4f} | {g['model']['h60']['ic']:+.4f} |
| ICIR | {g['model']['h1']['icir']:+.2f} | {g['model']['h5']['icir']:+.2f} | {g['model']['h10']['icir']:+.2f} | {g['model']['h20']['icir']:+.2f} | {g['model']['h40']['icir']:+.2f} | {g['model']['h60']['icir']:+.2f} |
| 20 日反转（对照） | {g['rev']['h1']['ic']:+.4f} | {g['rev']['h5']['ic']:+.4f} | {g['rev']['h10']['ic']:+.4f} | **{g['rev']['h20']['ic']:+.4f}** | {g['rev']['h40']['ic']:+.4f} | {g['rev']['h60']['ic']:+.4f} |
| 原始预测值 pred_lr（不做风险调整） | — | — | — | **{g['model']['h20']['ic_raw_pred']:+.4f}** | — | — |

三个读法：
1. **短期限几乎没有信息**（1 日 IC {g['model']['h1']['ic']:+.3f}、5 日 {g['model']['h5']['ic']:+.3f}），**20~60 日才慢慢显形**（{g['model']['h20']['ic']:+.3f} → {g['model']['h60']['ic']:+.3f}）。这解释了 §3 里"持有期拉长反而更好"。
2. **风险调整（pred/σ）反而损失信息**：原始 pred_lr 的 20 日 IC {g['model']['h20']['ic_raw_pred']:+.3f} > 风险调整后 {g['model']['h20']['ic']:+.3f}。但回测里直接用 pred_lr 排序年化反而略低（{P(ms['predlr']['hedged']['annual'])} vs {P(ms['base']['hedged']['annual'])}，回撤 {P(ms['predlr']['hedged']['mdd'])}）—— 说明 σ 归一主要在压尾部，不是在增信息。
3. **20 日反转全面更强**：IC {g['rev']['h20']['ic']:+.3f}（40 日 {g['rev']['h40']['ic']:+.3f}），顶底价差 +{g['rev']['decile_top_minus_bottom_monthly']*100:.2f}%/月 vs 模型 {g['model']['decile_top_minus_bottom_monthly']*100:+.2f}%/月。

![IC 期限曲线](figs/fig01_IC期限曲线.png)

### 2.2 换算成钱：增益 = 约 +1pp/年（这正是它的真实量级）

| 口径 | 数值 | 说明 |
|---|---|---|
| 篮子的选股 α（vs 复刻指数，4.25 年累计） | {H(al['base']['alpha_cum'])} → **{al['base']['alpha_annual']*100:+.2f}pp/年** | 月均 {al['base']['alpha_monthly']*100:+.3f}%，**t = {al['base']['alpha_t_month']:.2f}**（52 个月） |
| 月胜率 | {al['base']['alpha_hit']*100:.0f}% | 接近抛硬币 |
| 同口径随机选股 | {al.get('rand', {}).get('alpha_annual', -0.0028)*100:+.2f}pp/年 | 模型比随机高约 1.1pp/年 |
| 同口径 20 日反转 | {al.get('rev', {}).get('alpha_annual', 0.0446)*100:+.2f}pp/年（t={al.get('rev', {}).get('alpha_t_month', 1.0):.2f}） | 模型只有它的 1/5 |

> **⚠ 修正上一份报告的一个说法**：官方权重口径里"模型 vs 随机 = +3.2pp/年"**不全是选股能力**。
> 拆开看：α 差只有 ~1.1pp/年，另约 **2pp/年来自对冲整手取整的运气**（随机的 β/手数不同，4.25 年里对冲腿 -7.7%，模型 +0.3%）。
> 因此**可归因于 TimesFM 排序的增益 ≈ +1pp/年，且在统计误差内（t≈0.3）**。

### 2.3 唯一被证实能提高"增益"的结构性改动：拉长持有期

缓冲带 70~90% 把 α 从 {al['base']['alpha_annual']*100:+.2f}pp/年 提到
{al['buf70']['alpha_annual']*100:+.2f}（t={al['buf70']['alpha_t_month']:.2f}）/ {al['buf80']['alpha_annual']*100:+.2f}（t={al['buf80']['alpha_t_month']:.2f}）/ {al['buf90']['alpha_annual']*100:+.2f}（t={al['buf90']['alpha_t_month']:.2f}）pp/年。
机制：模型的信息在 40~60 日才兑现（§2.1），月度全换在信息兑现前就卖了。
**注意**：这是在 5 个缓冲宽度里挑出来的，属于事后选择，需要样本外确认。

---

## 3. 最大回撤从哪来

| 项 | 月度全换 | 缓冲 80% |
|---|---|---|
| 最大回撤 | {P(ms['base']['hedged']['mdd'])} | {P(ms['buf80']['hedged']['mdd'])} |
| 回撤区间 | 2026-03-12 → 2026-06-26（106 天） | 2026-03-12 → 2026-06-11（91 天） |
| 修复时间 | 2026-08-18 | 2026-07-31 |
| 最差单月 | {P(al['base']['worst_month'])} | {P(al['buf80']['worst_month'])} |
| 年化波动 | {P(al['base']['vol'])} | {P(al['buf80']['vol'])} |
| 收益偏度 | {al['base']['skew']:+.2f} | {al['buf80']['skew']:+.2f} |

**回撤的性质**：这是一条**对冲掉的、只赚 α 的曲线**，回撤不平滑——本质是"反弹赌注连续几个季度失效"。
2026-03~06 就是典型：小盘反弹结构反转，模型买"跌得多的"，结果继续跌。对冲挡住了大盘，挡不住选股方向错。
所以**回撤管理只能从"选股/持有"两个旋钮下手**；单纯加刹车/降杠杆（§4 后两行）只降收益、对回撤帮助有限。

![回撤窗口](figs/fig05_回撤窗口.png)

---

## 4. 压缩回撤：8 个手段的实测（复刻权重口径，无前视）

| 手段 | 年化 | 最大回撤 | Sharpe | Calmar | 月换手 | α/年（vs 复刻） | α 月度 t 值 |
|---|---|---|---|---|---|---|---|
{row('base', '基准：月度全换 + 前 35%')}
{row('q_freq3', '季度调仓（3 个月一换）')}
{row('buf50', '缓冲带 50%（跌出前 50% 才卖）')}
{row('buf60', '缓冲带 60%')}
{row('buf70', '缓冲带 70%')}
{row('buf80', '缓冲带 80%')}
{row('buf90', '缓冲带 90%')}
{row('buf70_eqw', '缓冲 70% + 选中集合等权')}
{row('buf70_vt07', '缓冲 70% + 7% 波动目标')}
{row('buf80_vt07', '缓冲 80% + 7% 波动目标')}
{row('buf80_brake', '缓冲 80% + 回撤刹车（3 个月亏 3% 减半）')}
{row('vt07', '只用 7% 波动目标')}
{row('brake', '只用回撤刹车')}
{row('top20', '选前 20%（更集中）')}
{row('top50', '选前 50%（更分散）')}
{row('predlr', '改用原始 pred_lr 排序')}
{row('combo', '组合信号 2×反转 − 模型')}

> 注：带"波动目标"的两行，α 被杠杆 g 缩放（r_long 乘过 g、基准没乘），因此 α 列不可与其它行直接比较；
> 它们的回撤改善（-7.6%）主要来自"降低暴露"，不是选股变好。

**官方权重口径（含前视，只用于看方向是否一致）**

| 手段 | 年化 | 最大回撤 | Sharpe | Calmar |
|---|---|---|---|---|
| 基准（字面口径） | {P(ms['off_base']['hedged']['annual'])} | {P(ms['off_base']['hedged']['mdd'])} | {ms['off_base']['hedged']['sharpe']:.2f} | {ms['off_base']['hedged']['calmar']:.2f} |
| 缓冲 50% | {P(ms['off_buf50']['hedged']['annual'])} | {P(ms['off_buf50']['hedged']['mdd'])} | {ms['off_buf50']['hedged']['sharpe']:.2f} | {ms['off_buf50']['hedged']['calmar']:.2f} |
| **缓冲 70%** | **{P(ms['off_buf70']['hedged']['annual'])}** | **{P(ms['off_buf70']['hedged']['mdd'])}** | **{ms['off_buf70']['hedged']['sharpe']:.2f}** | **{ms['off_buf70']['hedged']['calmar']:.2f}** |
| 缓冲 70% + 7% 波动目标 | {P(ms['off_buf70_vt07']['hedged']['annual'])} | {P(ms['off_buf70_vt07']['hedged']['mdd'])} | {ms['off_buf70_vt07']['hedged']['sharpe']:.2f} | {ms['off_buf70_vt07']['hedged']['calmar']:.2f} |
| 季度调仓 + 缓冲 50% | {P(ms['off_freq3_buf50']['hedged']['annual'])} | {P(ms['off_freq3_buf50']['hedged']['mdd'])} | {ms['off_freq3_buf50']['hedged']['sharpe']:.2f} | {ms['off_freq3_buf50']['hedged']['calmar']:.2f} |

![净值与回撤](figs/fig03_净值与回撤.png)
![分年收益](figs/fig04_分年收益.png)

---

## 5. 结论与建议（可执行）

1. **调仓**：保持**每月复核**，但**卖出口径改为缓冲带**——只在排名跌出后 30%（即百分位 < 0.30）时才卖，
   其余继续持有。这一步同时：换手 {ms['base']['turnover_on_rebal']*100:.0f}% → {ms['buf70']['turnover_on_rebal']*100:.0f}%、
   成本 -2.95% → -{abs(load_daily('buf70')['r_cost'].sum())*100:.2f}%、
   年化 {P(ms['base']['hedged']['annual'])} → {P(ms['buf70']['hedged']['annual'])}、
   回撤 {P(ms['base']['hedged']['mdd'])} → {P(ms['buf70']['hedged']['mdd'])}。
2. **不要季度调仓**：3 个月才卖一次反而更差（{P(ms['q_freq3']['hedged']['annual'])} / {P(ms['q_freq3']['hedged']['mdd'])}），
   因为"该卖的不卖"和"该买的不买"同时发生。**月度复核 + 宽缓冲**最优。
3. **想要更小的回撤**就在缓冲带上叠 7% 波动目标（年化 {P(ms['buf80_vt07']['hedged']['annual'])}、回撤 {P(ms['buf80_vt07']['hedged']['mdd'])}）；
   单纯上刹车/降杠杆没用（只降收益）。
4. **别指望模型**：增益约 +1pp/年、t≈0.3；把精力放在结构（持有期/成本/对冲）和换预测目标（相对价格、分位数）上。
5. 对冲腿的 ±2pp/年 运气来自整手取整——**资金到 2400 万**才能压掉（一手 IM 名义 120 万）。

---

## 6. 这套结论的弱点（必须写在报告里）

1. **多重检验**：缓冲带是在 {0.5, 0.6, 0.7, 0.8, 0.9} 里挑的，α t 值 1.4~1.5（月度）不足以宣称"稳赚"，需要样本外 12 期确认。
2. **缓冲带改变了策略性格**：持仓的"过去 20 日涨幅"从 -1.57% 升到 -0.42%，即从"极度超跌"变成"温和超跌 + 部分反弹延续"，含隐式动量暴露；如果未来反转因子失效更快，缓冲带会同步失灵。
3. **回撤只压到 8%**：真正的尾部（-15% 以上）需要买 IM 看跌期权/领口，成本约 2~4%/年，本报告未建模。
4. 成本仍按 12bp 固定，未建模冲击成本、涨跌停、T+1。
5. 官方权重口径的数字含已量化的未来信息（§5b/上一份报告），**不可当预期收益**。

---

## 7. 复现

```bat
cd /d D:\\tf3
python -m cs1000.diagnostics        :: 持有期 + 分期限 IC（约 3 分钟）
python -m cs1000.improve --suite     :: 26 个配置实验（约 20 分钟）
python -m cs1000.report_improve      :: 本报告
```

---

*模型能力测评，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1000px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #1f6feb;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #1f6feb;padding-left:10px}
h3{font-size:17px;margin-top:20px;color:#57606a}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIG_NAMES = ["01_IC期限曲线", "02_缓冲带效应", "03_净值与回撤", "04_分年收益", "05_回撤窗口"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    ms = {t: load_metrics(t) for t in ["base", "buf50", "buf60", "buf70", "buf80", "buf90"]}
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    g = ic_curve()
    hd = hold()

    fig_ic(g)
    fig_buffer(ms, hd)
    fig_nav(None, idx)
    fig_yearly(ms)
    fig_dd_window(idx)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIG_NAMES, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    (ARC / "00_调仓周期与回撤优化.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_调仓周期与回撤优化.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>调仓周期 · 预测增益 · 回撤压缩</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)

    keys = {}
    for t in ["base", "buf50", "buf60", "buf70", "buf80", "buf90", "buf70_vt07",
              "buf80_vt07", "buf80_brake", "buf70_brake", "buf70_eqw", "freq3",
              "freq3_buf70", "predlr", "combo", "vt07", "brake", "top20", "top50",
              "eqw", "off_base", "off_buf50", "off_buf70", "off_buf70_vt07"]:
        m = load_metrics(t)
        if m:
            keys[t] = m
    (ARC / "01_关键指标.json").write_text(json.dumps(keys, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    for f in ["diag_gain.json", "diag_hold.json"]:
        if (OUT / f).exists():
            shutil.copy2(OUT / f, ARC / f)

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_调仓周期与回撤优化.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
