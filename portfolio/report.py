"""三腿组合回测报告：期权卖方 + 期货趋势 + 严格套利。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

OUT = D.OUT
REP = OUT / "report"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CAP = 10_000_000.0


def pct(x):
    return f"{x * 100:.2f}%"


def tbl(df):
    return df.to_html(index=False, classes="data", border=0, escape=False,
                      float_format=lambda v: f"{v:,.3f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    daily = pd.read_csv(OUT / "daily.csv", parse_dates=["date"]).set_index("date")
    summ = pd.read_csv(OUT / "summary.csv")
    yearly = pd.read_csv(OUT / "yearly.csv")
    weights = pd.read_csv(OUT / "weights.csv")
    corr = pd.read_csv(OUT / "corr.csv", index_col=0)
    prod = pd.read_csv(OUT / "product.csv")
    pools = pd.read_csv(OUT / "fut_pools.csv")
    card = json.loads((OUT / "strategy_card_20261030.json").read_text(encoding="utf-8"))
    longs = "、".join(x["prod"] for x in card["futures_top25"] if x["dir"] == "long")
    shorts = "、".join(x["prod"] for x in card["futures_top25"] if x["dir"] == "short")
    opts = sorted(card["option_sell_product_weights"].items(), key=lambda kv: -kv[1])
    opt_txt = "、".join(f"{k} {v*100:.1f}%" for k, v in opts[:6]) + "…"
    at = card["arbitrage_target"]
    me = card["margin_estimate"]
    me_txt = (f"卖方 {me['option_sell']/1e4:.0f} 万 + 期货 {me['futures_trend']/1e4:.0f} 万 + "
              f"套利 {me['arbitrage']/1e4:.0f} 万 = {(sum(me.values()))/1e4:.0f} 万"
              f"（{sum(me.values())/1e5:.0f}%）")

    # 双口径（P0）：研究口径 vs 可执行口径。默认以「可执行」做决策
    dual = pd.read_csv(OUT / "dual_caliber.csv") if (OUT / "dual_caliber.csv").exists()         else pd.DataFrame()
    exec_rows = dual[dual["口径"].str.startswith("可执行")] if len(dual) else pd.DataFrame()
    res_rows = dual[dual["口径"].str.startswith("研究")] if len(dual) else pd.DataFrame()

    def _d(table, combo, col):
        if not len(table):
            return float("nan")
        g = table[table["组合"] == combo]
        return float(g.iloc[0][col]) if len(g) else float("nan")

    stable_exec = _d(exec_rows, "稳健版", "Calmar")
    stable_exec_ann = _d(exec_rows, "稳健版", "年化")
    stable_exec_dd = _d(exec_rows, "稳健版", "最大回撤")
    cons_exec = _d(exec_rows, "执行保守版", "Calmar")

    dual_disp = dual.copy()
    if len(dual_disp):
        dual_disp = dual_disp.sort_values(["组合", "口径"], ascending=[True, False])
        for c in ("年化", "波动", "最大回撤", "累计"):
            dual_disp[c] = dual_disp[c].map(lambda x: f"{x * 100:.2f}%")
        for c in ("夏普", "Calmar"):
            dual_disp[c] = dual_disp[c].map(lambda x: f"{x:.2f}")

    t1 = summ.copy()
    for c in ("年化", "波动", "最大回撤", "累计"):
        t1[c] = t1[c].map(lambda x: f"{x * 100:.2f}%")
    for c in ("夏普", "Calmar"):
        t1[c] = t1[c].map(lambda x: f"{x:.2f}")

    def row(name, kind):
        x = summ[(summ["组合"] == name) & (summ["口径"] == kind)]
        return x.iloc[0]

    stable = row("稳健版", "固定")
    stable_wf = row("稳健版", "Walk-forward OOS 2023-2026")
    enh = row("收益增强版", "固定")
    enh_wf = row("收益增强版", "Walk-forward OOS 2023-2026")
    cons = row("执行保守版", "固定")
    sv = row("期权卖方（pure）", "单腿")
    off = row("期权多策略（official）", "单腿")
    fut = row("期货趋势", "单腿")
    arb = row("严格套利", "单腿")

    # 表 2 分年
    t2 = yearly.copy()
    t2["收益"] = (t2["收益"] * 100).round(2).astype(str) + "%"
    t2["回撤"] = (t2["回撤"] * 100).round(2).astype(str) + "%"
    t2.columns = ["组合", "年份", "年度收益", "年内最大回撤"]

    # 表 3 相关
    t3 = corr.round(3).reset_index().rename(columns={"index": ""})
    t3.columns = ["", "期权卖方", "期权多策略", "期权卖方(执行)", "期货趋势", "严格套利"]

    # 表 4 风险贡献
    rc = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["risk_contrib"]
    t4 = pd.DataFrame([dict(腿="期权卖方", 权重=0.50, 风险贡献=rc["sv"]),
                       dict(腿="期货趋势", 权重=0.35, 风险贡献=rc["fut"]),
                       dict(腿="严格套利", 权重=0.15, 风险贡献=rc["arb"])])
    t4["权重"] = (t4["权重"] * 100).map(lambda x: f"{x:.0f}%")
    t4["风险贡献"] = t4["风险贡献"].map(lambda x: f"{x:.1f}%")

    # 表 5 产品贡献
    prod2 = prod.copy()
    prod2["pnl"] = prod2["pnl"].map(lambda x: f"{x:,.1f}")
    prod2.columns = ["品种", "累计盈亏（万元）"]

    # 表 6 期货池
    labels = ["41 品种 top25", "trend60 下等", "多因子投票", "多投票 vol6", "m20 下等",
              "单因子投票", "trend 下等 vol6", "trend 下等 vol8", "trend 下等 vol10",
              "carry.3+trend.7", "carry.5+trend.5", "64 品种 top40", "64 品种 top25", "64 品种 全部"]
    pools2 = pools.iloc[:len(labels)].copy()
    pools2["name"] = labels[:len(pools2)]
    pools2 = pools2.iloc[[0, 2, 11, 12, 13]]
    pools2["ann"] = (pools2["ann"] * 100).round(2).astype(str) + "%"
    pools2["dd"] = (pools2["dd"] * 100).round(2).astype(str) + "%"
    pools2["calmar"] = pools2["calmar"].round(2)
    pools2 = pools2[["name", "ann", "dd", "calmar"]]
    pools2.columns = ["期货池", "年化", "最大回撤", "Calmar"]

    # 图 1 净值/回撤
    fig, ax = plt.subplots(2, 1, figsize=(9.2, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for col, lab, c in [("稳健版|fixed", "稳健版 50/35/15", "#2b6cb0"),
                        ("收益增强版|fixed", "收益增强版 50/35/15", "#2f855a"),
                        ("执行保守版|fixed", "执行保守版 30/50/20", "#dd6b20")]:
        eq = CAP + daily[col].cumsum()
        ax[0].plot(eq.index, eq / 1e6, label=lab, color=c, lw=1.3)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color=c, lw=1.0)
    eq = CAP + daily["fut"].cumsum()
    ax[0].plot(eq.index, eq / 1e6, label="期货趋势单腿", color="#718096", lw=0.9, ls=":")
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=8)
    ax[0].set_title("三腿组合净值（1,000 万起点）")
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_equity.png")

    # 图 2 相关热力图
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(["期权卖方", "期权多策略", "卖方(执行)", "期货趋势", "严格套利"],
                       rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(["期权卖方", "期权多策略", "卖方(执行)", "期货趋势", "严格套利"], fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.values[i, j]) > 0.5 else "#1a202c")
    ax.set_title("日频相关：三腿几乎不相关")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "fig_corr.png")

    # 图 3 分年
    fig, ax = plt.subplots(figsize=(8, 3.8))
    yy = yearly.pivot(index="年份", columns="组合", values="收益") * 100
    x = np.arange(len(yy))
    for i, (col, c) in enumerate([("稳健版", "#2b6cb0"), ("收益增强版", "#2f855a"),
                                  ("执行保守版", "#dd6b20")]):
        if col in yy.columns:
            ax.bar(x + (i - 1) * 0.25, yy[col], 0.25, label=col, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(yy.index)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年度收益（%）")
    ax.legend(fontsize=8)
    ax.set_title("分年度：稳健版每年为正，回撤主要来自期货趋势")
    save(fig, "fig_yearly.png")

    # 图 4 期货池
    fig, ax = plt.subplots(figsize=(8, 3.4))
    p = pd.read_csv(OUT / "fut_pools.csv").iloc[:len(labels)]
    p["label"] = labels[:len(p)]
    p = p.iloc[[0, 2, 11, 12, 13]]
    ax.barh(p["label"][::-1], p["calmar"][::-1],
            color=["#2f855a" if v > 0.8 else "#c53030" for v in p["calmar"][::-1]])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Calmar")
    ax.set_title("期货品种池选择：41 核心品种 top25 最优")
    save(fig, "fig_pools.png")

    # 图 5 产品贡献
    fig, ax = plt.subplots(figsize=(9, 3.6))
    pp = prod.sort_values("pnl")
    colors = ["#c53030" if v < 0 else "#2f855a" for v in pp["pnl"]]
    ax.bar(pp["prod"], pp["pnl"], color=colors)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("累计盈亏（万元）")
    ax.set_title("期权卖方：分品种累计盈亏（18 个品种）")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    save(fig, "fig_products.png")

    # 图 6 执行折损
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for col, lab, c in [("sv", "期权卖方 研究口径", "#2b6cb0"),
                        ("sv_exec", "期权卖方 t+1 执行", "#dd6b20")]:
        eq = CAP + daily[col].cumsum()
        ax.plot(eq.index, eq / 1e6, label=lab, color=c, lw=1.2)
    ax.set_ylabel("权益（百万元）")
    ax.set_title("期权卖方：研究口径 vs t+1 执行回放")
    ax.legend(fontsize=8)
    save(fig, "fig_exec.png")

    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.5pt;line-height:1.7;color:#1a202c;max-width:1020px;margin:0 auto;padding:24px 30px;}
    h1{font-size:20pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14.5pt;margin-top:26px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11.5pt;margin-top:18px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:8.2pt;margin:10px 0 16px;}
    table.data th{background:#2b6cb0;color:#fff;padding:5px 6px;text-align:center;}
    table.data td{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:right;}
    table.data td:first-child{text-align:left;white-space:nowrap;}
    .note{background:#ebf8ff;border-left:4px solid #3182ce;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .warn{background:#fffaf0;border-left:4px solid #dd6b20;padding:8px 12px;margin:10px 0;font-size:9.5pt;}
    .kpi{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0;}
    .kpi div{flex:1;min-width:150px;background:#f7fafc;border:1px solid #e2e8f0;border-radius:6px;padding:10px 12px;}
    .kpi b{display:block;font-size:15pt;color:#2b6cb0;}
    img{max-width:100%;margin:8px 0 16px;border:1px solid #e2e8f0;}
    code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9pt;}
    .small{font-size:8.5pt;color:#718096;}
    """

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>三腿组合：期权卖方 + 期货趋势 + 严格套利</title><style>{css}</style><body>
<h1>三腿组合：期权卖方 + 期货趋势 + 严格套利</h1>
<p class="small">回测区间 2022-01-04 ~ 2026-10-30 · 1,000 万账户 · 代码 <code>D:\\tf3\\portfolio</code> · 生成 2026-11-16</p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>稳健版 Calmar（可执行）<b>{stable_exec:.2f}</b><span class="small">年化 {pct(stable_exec_ann)} / 回撤 {pct(stable_exec_dd)}</span></div>
<div>稳健版 Calmar（研究上界）<b>{stable['Calmar']:.2f}</b><span class="small">年化 {pct(stable['年化'])} / 回撤 {pct(stable['最大回撤'])}</span></div>
<div>稳健版 WF 样本外<b>{stable_wf['Calmar']:.2f}</b><span class="small">2023-2026，回撤 {pct(stable_wf['最大回撤'])}</span></div>
<div>收益增强版 Calmar<b>{enh['Calmar']:.2f}</b><span class="small">年化 {pct(enh['年化'])} / 回撤 {pct(enh['最大回撤'])}</span></div>
<div>执行保守版 Calmar（可执行）<b>{cons_exec:.2f}</b><span class="small">研究口径 {cons['Calmar']:.2f}</span></div>
</div>
<ol>
<li><b>三腿几乎不相关</b>：期权卖方 vs 期货趋势日频相关 {corr.loc['sv','fut']:.2f}、vs 严格套利 {corr.loc['sv','arb']:.2f}、期货 vs 套利 {corr.loc['fut','arb']:.2f}；组合后风险 84% 来自期货趋势、15% 来自卖方、2% 来自套利。</li>
<li><b>稳健版（50% 期权卖方 + 35% 期货趋势 + 15% 严格套利）</b>：可执行口径年化 {pct(stable_exec_ann)}、回撤 <b>{pct(stable_exec_dd)}</b>、Calmar <b>{stable_exec:.2f}</b>（研究口径上界 {stable['Calmar']:.2f}）；Walk-forward 样本外 Calmar <b>{stable_wf['Calmar']:.2f}</b>、回撤 {pct(stable_wf['最大回撤'])}。</li>
<li><b>收益增强版（把期权卖方换成官方多策略）</b>：年化 {pct(enh['年化'])}、回撤 {pct(enh['最大回撤'])}、Calmar {enh['Calmar']:.2f}；WF 样本外 Calmar {enh_wf['Calmar']:.2f}。</li>
<li><b>执行保守版（用 t+1 执行回放的期权卖方）</b>：年化 {pct(cons['年化'])}、回撤 {pct(cons['最大回撤'])}、Calmar {cons['Calmar']:.2f}；这是更接近可落地的下界。</li>
<li><b>品种选择是关键</b>：期货从 41 核心品种扩到 64 品种后，top25 年化从 8.99% 掉到 0.62%、回撤从 -7.85% 扩大到 -26.28%；期权卖方 18 品种中 CU/AU/PK/RB/AG 贡献最高。</li>
</ol>

<h2>1. 策略定义</h2>
<h3>1.1 三条腿</h3>
<table class="data">
<tr><th>腿</th><th>品种/标的</th><th>信号与仓位</th><th>作用</th></tr>
<tr><td>期权卖方</td><td>18 个商品/股指期权（MO/IO/HO/CU/AL/ZN/AU/AG/RB/SC/MA/TA/SA/CF/SR/RM/PK/OI）</td><td>只取卖方 sleeve（S1/S2/S3/S4/S11/S12/S15/S18/S21）；按 final_system.W 选策略、重新归一到 100%；卖跨式/宽跨/铁鹰/卖 put</td><td>赚 IV 溢价与 theta，收益高但怕波动率飙升</td></tr>
<tr><td>期货趋势</td><td>41 个核心品种（流动性/历史长度过滤）</td><td>60 日动量方向，按波动率倒数配权，选 |动量| 前 25 个品种；8% 目标波动，21 日调仓，2% 带宽</td><td>赚趋势/分散，和期权腿几乎不相关</td></tr>
<tr><td>严格套利</td><td>IO/HO/MO ↔ IF/IH/IM</td><td>期权合成远期 vs 同到期月期货，转换/反转；每个到期月 1 包，持有到期</td><td>低回撤压舱石，基差收敛</td></tr>
</table>

<h3>1.2 组合权重</h3>
<table class="data">
<tr><th>版本</th><th>期权腿</th><th>期货趋势</th><th>严格套利</th><th>用途</th></tr>
<tr><td>稳健版</td><td>50%（pure 卖方）</td><td>35%</td><td>15%</td><td>低回撤优先，推荐底仓</td></tr>
<tr><td>收益增强版</td><td>50%（官方多策略）</td><td>35%</td><td>15%</td><td>接受更高回撤换收益</td></tr>
<tr><td>执行保守版</td><td>30%（t+1 执行）</td><td>50%</td><td>20%</td><td>按可落地口径估计下界</td></tr>
</table>
<div class="note">权重是<b>各腿 1× 账本的缩放系数</b>，不是“把全部持仓都拿上”。示意保证金：卖方 3.0M（0.5×6M）、期货 0.7M、套利 0.6M（0.15× 当前在场 11 包 ≈ 2 包），合计约 4.3M（43% 权益）。实盘按各腿波动/保证金再折算手数。</div>

<h2>2. 回测设置</h2>
<ul>
<li>区间：2022-01-04 ~ 2026-10-30（1,167 个交易日）；账户 1,000 万；日频盯市。</li>
<li>期权卖方：qiquan 18 品种 × 28 策略回测的逐日 P&amp;L，按 W 选择卖方 sleeve 并归一；成本已含在策略 P&amp;L。</li>
<li>期货趋势：qiquan 41 品种 top25 趋势账本，8% 目标波动、21 日调仓、2% 带宽，成本已含。</li>
<li>严格套利：165 笔 CFFEX 转换/反转，逐日盯市 + 到期收敛，含手续费/滑点/行权费（详见 <code>arb/</code> 报告）。</li>
<li>组合：按日 P&amp;L 加权；每年初/按季度再平衡；未加杠杆。</li>
</ul>

<h2>3. 回测结果</h2>
<h3>3.0 双口径（决策只用「可执行口径」）</h3>
{tbl(dual_disp) if len(dual) else '<p>未生成 dual_caliber.csv（跑 <code>python -m portfolio.allocate</code>）</p>'}
<div class="warn">研究口径＝信号日结算价成交、无延迟；可执行口径＝t+1 收盘成交 + 进出滑点。
两者在稳健版上分别是 Calmar {_d(res_rows,'稳健版','Calmar'):.2f} 与 <b>{stable_exec:.2f}</b>（差约 {(_d(res_rows,'稳健版','Calmar')/stable_exec):.1f} 倍）。
<b>规划与汇报请用可执行口径</b>；研究口径只作为理论上界。</div>
<h3>3.1 全部口径明细（含 Walk-forward）</h3>
{tbl(t1)}
<img src="figs/fig_equity.png">
<div class="note">稳健版把最大回撤从单腿卖方（{pct(sv['最大回撤'])}）和期货（{pct(fut['最大回撤'])}）压到 <b>{pct(stable['最大回撤'])}</b>，Calmar 从 {fut['Calmar']:.2f} 提到 <b>{stable['Calmar']:.2f}</b>；代价是年化从期货单腿的 {pct(fut['年化'])} 降到 {pct(stable['年化'])}。</div>

<h3>3.2 分年度</h3>
{tbl(t2)}
<img src="figs/fig_yearly.png">

<h3>3.3 相关性与风险贡献</h3>
{tbl(t3)}
<img src="figs/fig_corr.png">
{tbl(t4)}
<p class="small">风险贡献按 50/35/15 稳健版计算：期货趋势贡献约 84% 的组合波动，是主要风险源；期权卖方 15%，严格套利 2%。这也说明为什么“降回撤”的关键是控制期货腿的波动，而不是继续加套利。</p>

<h2>4. 多品种选择</h2>
<h3>4.1 期货：41 核心品种 vs 64 品种</h3>
{tbl(pools2)}
<img src="figs/fig_pools.png">
<div class="warn">把品种池从 41 个核心品种扩到 64 个，top25 的年化从 8.99% 掉到 0.62%、回撤从 -7.85% 扩大到 -26.28%。新上市/低流动性品种的“趋势”多数是噪声，且冲击成本高。<b>品种选择规则：上市≥3 年、日均成交/持仓达标、主力连续无断档；只做 |60 日动量| 前 25 个，不补足空位。</b></div>

<h3>4.2 期权卖方：18 品种贡献</h3>
{tbl(prod2)}
<img src="figs/fig_products.png">
<p class="small">CU、AU、PK、RB、AG 贡献最高；单品种上限建议 20%，避免某品种 IV 极端时把组合打穿。每季度按滚动 252 日 Calmar 重排，掉出前 80% 的品种降权。</p>

<h2>5. 执行折损（研究 → 实盘）</h2>
<img src="figs/fig_exec.png">
<table class="data">
<tr><th>口径</th><th>年化</th><th>最大回撤</th><th>Calmar</th></tr>
<tr><td>期权卖方 研究</td><td>{pct(sv['年化'])}</td><td>{pct(sv['最大回撤'])}</td><td>{sv['Calmar']:.2f}</td></tr>
<tr><td>期权卖方 t+1 执行</td><td>{pct(row('期权卖方（execution）','单腿')['年化'])}</td><td>{pct(row('期权卖方（execution）','单腿')['最大回撤'])}</td><td>{row('期权卖方（execution）','单腿')['Calmar']:.2f}</td></tr>
<tr><td>稳健版（研究）</td><td>{pct(stable['年化'])}</td><td>{pct(stable['最大回撤'])}</td><td>{stable['Calmar']:.2f}</td></tr>
<tr><td>执行保守版（t+1 卖方）</td><td>{pct(cons['年化'])}</td><td>{pct(cons['最大回撤'])}</td><td>{cons['Calmar']:.2f}</td></tr>
</table>
<div class="warn">研究口径的卖方账本没有 t+1 延迟；执行回放显示卖方年化从 {pct(sv['年化'])} 降到 {pct(row('期权卖方（execution）','单腿')['年化'])}。严格套利腿的腿间压力测试后仍保留 ~97% 的 P&amp;L；期货账本已含成本，但滑点/冲击仍需实盘校准。<b>建议用执行保守版的 5.5%/3.8%/1.43 作为立项下界，研究稳健版的 6.3%/2.1%/3.04 作为上限。</b></div>

<h2>5.1 最新策略卡（2026-10-30）</h2>
<table class="data">
<tr><th>项目</th><th>当前值</th></tr>
<tr><td>三腿权重</td><td>期权卖方 50% / 期货趋势 35% / 严格套利 15%</td></tr>
<tr><td>示意保证金</td><td>{me_txt}</td></tr>
<tr><td>期货多头</td><td>{longs}（按 |60 日动量| 排序，取前 25）</td></tr>
<tr><td>期货空头</td><td>{shorts}</td></tr>
<tr><td>期权卖方品种上限</td><td>{opt_txt}</td></tr>
<tr><td>套利目标</td><td>全账本 {at['full_book_packages']} 包 → 按 0.15× 缩放为 <b>{at['target_packages']} 包 / {at['target_margin']/1e4:.1f} 万保证金</b>（不是全拿）</td></tr>
</table>
<p class="small">完整策略卡：<code>portfolio/out/strategy_card_20261030.json</code>。换品种/换月后重新跑 <code>python -m portfolio.strategy_card</code>。</p>

<h2>6. 交易规则与风控</h2>
<ol>
<li><b>再平衡</b>：每季度按滚动 252 日 Calmar 重排三腿权重；单腿权重偏离目标 ±10% 时触发再平衡；期货品种每月重排 top25。</li>
<li><b>波动目标</b>：组合目标年化波动 4%~5%；超过 6% 时按比例降杠杆，低于 3% 不加杠杆。</li>
<li><b>回撤熔断</b>：组合回撤 &gt;3% 时期货腿降 30%、卖方腿降 20%；&gt;5% 时全部降至 50%，直到回撤修复到 2% 以内。</li>
<li><b>品种上限</b>：单品种风险贡献 ≤20%；期货单品种保证金 ≤10%；期权卖方单品种 ≤20%。</li>
<li><b>套利腿</b>：单包 ≤3 手；期货先报/期权后报；30 秒未成交回滚；保证金峰值 ≤65%。</li>
<li><b>流动性</b>：期货只做上市≥3 年、日均成交额达标品种；期权只做 ATM 附近、成交量≥100、持仓量≥200 的档位。</li>
</ol>

<h2>7. 局限</h2>
<ul>
<li>期权卖方和期货趋势用的是 qiquan 研究账本（逐日 P&amp;L），不是本报告的 t+1 执行回放；执行折损见第 5 节。</li>
<li>组合权重是研究口径的 Calmar 优化，WF 样本外只有 4 年；不能线性外推。</li>
<li>未模拟三腿之间的保证金占用/追保联动；实盘需要统一风险预算和压力测试。</li>
<li>严格套利假设期权行权价与期货交割价一致、可同日成交；腿间压力测试见 <code>execution/legsim.py</code>。</li>
<li>历史回测不代表未来表现；不构成投资建议。</li>
</ul>

<h2>8. 文件与复现</h2>
<pre><code>cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.allocate
.venv\\Scripts\\python.exe -m portfolio.report</code></pre>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>portfolio/data.py</code></td><td>三腿数据加载、卖方分品种、期货池对比</td></tr>
<tr><td><code>portfolio/allocate.py</code></td><td>固定权重 + Walk-forward + 风险贡献</td></tr>
<tr><td><code>portfolio/out/daily.csv</code></td><td>三腿与各组合日 P&amp;L</td></tr>
<tr><td><code>portfolio/out/summary.csv</code></td><td>全部指标</td></tr>
<tr><td><code>portfolio/out/weights.csv</code></td><td>WF 年度权重</td></tr>
<tr><td><code>portfolio/out/report/三腿组合_低回撤高Calmar.pdf</code></td><td>本报告</td></tr>
</table>
</body></html>"""
    (REP / "report.html").write_text(html, encoding="utf-8")
    md = f"""# 三腿组合（摘要）

- 稳健版 50% 期权卖方 + 35% 期货趋势 + 15% 严格套利：年化 {pct(stable['年化'])}、回撤 {pct(stable['最大回撤'])}、Calmar {stable['Calmar']:.2f}
- 稳健版 WF 样本外 2023-2026：Calmar {stable_wf['Calmar']:.2f}、回撤 {pct(stable_wf['最大回撤'])}
- 收益增强版（官方多策略）：年化 {pct(enh['年化'])}、回撤 {pct(enh['最大回撤'])}、Calmar {enh['Calmar']:.2f}
- 执行保守版：年化 {pct(cons['年化'])}、回撤 {pct(cons['最大回撤'])}、Calmar {cons['Calmar']:.2f}
- 单腿：卖方 {pct(sv['年化'])}/{pct(sv['最大回撤'])}/Calmar {sv['Calmar']:.2f}；期货 {pct(fut['年化'])}/{pct(fut['最大回撤'])}/{fut['Calmar']:.2f}；套利 {pct(arb['年化'])}/{pct(arb['最大回撤'])}/{arb['Calmar']:.2f}
- 相关：卖方-期货 {corr.loc['sv','fut']:.3f}；卖方-套利 {corr.loc['sv','arb']:.3f}；期货-套利 {corr.loc['fut','arb']:.3f}
- 风险贡献：期货 {rc['fut']:.1f}% / 卖方 {rc['sv']:.1f}% / 套利 {rc['arb']:.1f}%
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "三腿组合_低回撤高Calmar.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
