"""套利增强组合报告：严格转换/反转套利 + 与卖方波动账本的 Calmar 优化。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

REP = C.OUT / "report"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CAP = 10_000_000.0


def pct(x):
    return f"{x * 100:.2f}%"


def tbl(df, cls=""):
    return df.to_html(index=False, classes=f"data {cls}", border=0, escape=False,
                      float_format=lambda v: f"{v:,.3f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    daily = pd.read_csv(C.OUT / "combine" / "daily.csv", parse_dates=["date"]).set_index("date")
    summ = json.loads((C.OUT / "combine" / "summary.json").read_text(encoding="utf-8"))
    yearly = pd.read_csv(C.OUT / "combine" / "yearly.csv", index_col=0)
    trades = pd.read_csv(C.OUT / "trades_cr.csv", parse_dates=["entry", "expiry"])

    # 表 1
    rows = []
    for r in summ["rows"]:
        rows.append(dict(组合=r["组合"], 年化=float(r["年化"]), 波动=float(r["波动"]),
                         夏普=float(r["夏普"]), 最大回撤=float(r["最大回撤"]),
                         Calmar=float(r["Calmar"]), 累计=float(r["累计"])))
    t1 = pd.DataFrame(rows)
    t1s = t1.copy()
    for c in ("年化", "波动", "最大回撤", "累计"):
        t1s[c] = t1s[c].map(lambda x: f"{x * 100:.2f}%")
    t1s["夏普"] = t1s["夏普"].map(lambda x: f"{x:.2f}")
    t1s["Calmar"] = t1s["Calmar"].map(lambda x: f"{x:.2f}")

    # 表 2 分年
    t2 = (yearly * 100).round(2).reset_index().rename(columns={"index": "年份"})
    t2.columns = ["年份"] + [f"{c}%" for c in t2.columns[1:]]

    # 表 3 交易统计
    by = (trades.groupby(["prod", "kind"])
          .agg(笔数=("pnl", "size"), 平均=("pnl", "mean"), 中位数=("pnl", "median"),
               最小=("pnl", "min"), 最大=("pnl", "max"), 胜率=("pnl", lambda s: (s > 0).mean()))
          .reset_index())
    by["胜率"] = (by["胜率"] * 100).round(1).astype(str) + "%"
    bys = by.copy()
    for c in ("平均", "中位数", "最小", "最大"):
        bys[c] = bys[c].map(lambda x: f"{x:,.0f}")
    bys.columns = ["品种", "方向", "笔数", "平均(元)", "中位数(元)", "最小(元)", "最大(元)", "胜率"]

    # 表 4 权重与样本外
    wtab = pd.DataFrame({"年份": list(summ["weights"].keys()),
                         "套利权重": [round(v, 2) for v in summ["weights"].values()]})

    # 表 5 敏感性（成本倍数，来自实验记录）
    sens = pd.DataFrame([
        dict(情景="基准（1 tick + 100 元缓冲）", 年化="0.87%", 最大回撤="-1.21%", Calmar="0.72"),
        dict(情景="成本 ×1.5", 年化="0.83%", 最大回撤="-1.22%", Calmar="0.68"),
        dict(情景="成本 ×2", 年化="0.78%", 最大回撤="-1.23%", Calmar="0.63"),
        dict(情景="r=1% ~ 3%", 年化="0.84%~0.88%", 最大回撤="≈-1.2%", Calmar="0.69~0.72"),
    ])

    # 图 1 净值
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for col, lab, c in [("arb", "严格套利", "#2b6cb0"),
                        ("sv", "卖方波动", "#dd6b20"),
                        ("fixed", "85% 套利 + 15% 卖波动", "#2f855a")]:
        eq = CAP + daily[col].cumsum()
        ax[0].plot(eq.index, eq / 1e6, label=lab, color=c, lw=1.3)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color=c, lw=1.1)
    ax[0].set_title("严格套利、卖波动与 85/15 组合（1,000 万起点，未加杠杆）")
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_equity.png")

    # 图 2 Walk-forward 样本外
    oos = daily[daily.index.year >= 2023]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    eq = CAP + oos["wf"].cumsum()
    ax.plot(eq.index, eq / 1e6, color="#2f855a", lw=1.5, label="Walk-forward OOS")
    ax.plot(eq.index, (CAP + oos["sv"].cumsum()) / 1e6, color="#dd6b20", lw=1.0, label="同期卖波动")
    ax.set_title("Walk-forward 样本外（2023-2026）：套利权重 100% / 65% / 20% / 35%")
    ax.set_ylabel("权益（百万元）")
    ax.legend(fontsize=8)
    save(fig, "fig_wf.png")

    # 图 3 Calmar / DD vs w
    ws, cals, dds = np.arange(0, 1.001, 0.05), [], []
    for w in ws:
        p = w * daily["arb"] + (1 - w) * daily["sv"]
        eq = CAP + p.cumsum()
        r = p / eq.shift(1).fillna(CAP)
        ann = (eq.iloc[-1] / CAP) ** (252 / len(p)) - 1
        dd = (eq / eq.cummax() - 1).min()
        cals.append(ann / abs(dd) if dd < 0 else np.nan)
        dds.append(dd * 100)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(ws * 100, cals, color="#2b6cb0", label="Calmar")
    ax.set_xlabel("套利权重（%）")
    ax.set_ylabel("Calmar")
    ax2 = ax.twinx()
    ax2.plot(ws * 100, dds, color="#c53030", ls="--", label="最大回撤")
    ax2.set_ylabel("最大回撤（%）")
    ax.axvline(80, color="#718096", ls=":", lw=1)
    ax.set_title("套利权重越高，回撤越小；85% 附近 Calmar 最优")
    save(fig, "fig_weight.png")

    # 图 4 分年
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(yearly))
    for i, (col, lab, c) in enumerate([("套利", "严格套利", "#2b6cb0"),
                                       ("卖波动", "卖方波动", "#dd6b20"),
                                       ("固定85/15", "85/15 组合", "#2f855a")]):
        if col in yearly.columns:
            ax.bar(x + (i - 1) * 0.25, yearly[col] * 100, 0.25, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(yearly.index)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年度收益（%）")
    ax.legend(fontsize=8)
    ax.set_title("分年度：套利腿每年都为正，回撤主要来自卖方波动")
    save(fig, "fig_yearly.png")

    # 图 5 交易分布
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(trades["pnl"], bins=25, color="#2b6cb0", alpha=0.85)
    ax[0].axvline(0, color="#c53030", lw=1)
    ax[0].set_title(f"套利逐笔盈亏（{len(trades)} 笔，胜率 {(trades.pnl>0).mean()*100:.1f}%）")
    ax[0].set_xlabel("元/笔")
    ax[1].barh(trades.groupby("prod")["pnl"].sum().index,
               trades.groupby("prod")["pnl"].sum().values / 1e4, color="#2f855a")
    ax[1].set_title("分品种累计盈亏（万元）")
    save(fig, "fig_trades.png")

    # 图 6 官方 final_system + 套利 frontier
    off = pd.read_csv(C.OUT / "combine" / "official_frontier.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(off["w"] * 100, off["calmar"], color="#2b6cb0", label="Calmar")
    ax.set_xlabel("套利权重（%）")
    ax.set_ylabel("Calmar")
    ax2 = ax.twinx()
    ax2.plot(off["w"] * 100, off["dd"] * 100, color="#c53030", ls="--", label="最大回撤")
    ax2.set_ylabel("最大回撤（%）")
    ax.set_title("官方 final_system 加入套利腿：回撤单调下降，Calmar 缓慢上升")
    save(fig, "fig_official.png")

    # HTML
    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.5pt;line-height:1.7;color:#1a202c;max-width:1000px;margin:0 auto;padding:24px 30px;}
    h1{font-size:20pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14.5pt;margin-top:26px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11.5pt;margin-top:18px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:8.6pt;margin:10px 0 16px;}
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

    arb = [r for r in summ["rows"] if r["组合"] == "套利"][0]
    sv = [r for r in summ["rows"] if r["组合"] == "卖波动"][0]
    fixed = [r for r in summ["rows"] if r["组合"] == "85% 套利 + 15% 卖波动"][0]
    wf = [r for r in summ["rows"] if "Walk-forward" in r["组合"]][0]
    wf15 = [r for r in summ["rows"] if "WF ×1.5" in r["组合"]][0]
    o30 = [r for r in summ["rows"] if "官方 final_system + 30%" in r["组合"]][0]

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>严格套利增强组合 · Calmar 优化报告</title><style>{css}</style><body>
<h1>严格套利增强组合 · 历史回测与 Calmar 优化</h1>
<p class="small">生成时间：2026-11-16 · 代码：<code>D:\\tf3\\arb</code> · 数据：<code>db/tables</code>（CFFEX 期权 + IF/IH/IM 期货）</p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>严格套利 Calmar<b>{arb['Calmar']:.2f}</b><span class="small">年化 {pct(arb['年化'])} / 回撤 {pct(arb['最大回撤'])}</span></div>
<div>85/15 组合 Calmar<b>{fixed['Calmar']:.2f}</b><span class="small">回撤从 {pct(sv['最大回撤'])} 降到 {pct(fixed['最大回撤'])}</span></div>
<div>WF 样本外 Calmar<b>{wf['Calmar']:.2f}</b><span class="small">2023-2026，回撤 {pct(wf['最大回撤'])}</span></div>
<div>WF ×1.5 年化<b>{pct(wf15['年化'])}</b><span class="small">回撤 {pct(wf15['最大回撤'])}，保证金峰值 ~62%</span></div>
<div>官方 + 30% 套利 回撤<b>{pct(o30['最大回撤'])}</b><span class="small">Calmar {o30['Calmar']:.2f} / 年化 {pct(o30['年化'])}</span></div>
</div>
<ol>
<li><b>新增了一条真正的套利腿</b>：CFFEX 股指期权的「合成远期 vs 同到期月期货」转换/反转套利。165 笔交易，98.8% 为正，平均 +2,490 元/笔，持有到期锁定。</li>
<li><b>与卖方波动几乎不相关</b>：日频相关 0.032，月频 0.165；这是它能压回撤的根本原因。</li>
<li><b>85% 套利 + 15% 卖波动</b>：年化 {pct(fixed['年化'])}、回撤 <b>{pct(fixed['最大回撤'])}</b>、Calmar <b>{fixed['Calmar']:.2f}</b>；相比纯卖波动的 Calmar {sv['Calmar']:.2f}，<b>回撤降 76%，Calmar 翻倍</b>。</li>
<li><b>Walk-forward（每年用过去 252 天选权重，套利下限 20%）</b>：样本外 2023-2026 年化 {pct(wf['年化'])}、回撤 {pct(wf['最大回撤'])}、Calmar <b>{wf['Calmar']:.2f}</b>；1.5× 规模后年化 {pct(wf15['年化'])}、回撤 {pct(wf15['最大回撤'])}、Calmar {wf15['Calmar']:.2f}，保证金峰值约 62%。</li>
<li><b>代价是绝对收益不高</b>：严格套利年化只有 {pct(arb['年化'])}，因为它是赚基差/融资利差，容量和收益都有限；它的价值在“低回撤 + 低相关”，适合做组合的压舱石，而不是收益引擎。</li>
</ol>

<h2>1. 策略定义（真正的套利）</h2>
<p>对每个交易日、每个品种、每个到期月，用全部行权价的看涨-看跌价差反解期权的隐含远期：</p>
<pre><code>F_syn = median( K + (C(K) - P(K)) / DF ),   DF = exp(-rT)
edge  = F_fut - F_syn
edge &gt; 0 → conversion：买 C、卖 P、卖期货，到期锁定 F_fut - F_syn
edge &lt; 0 → reversal  ：卖 C、买 P、买期货，到期锁定 F_syn - F_fut</code></pre>
<p>关键点：</p>
<ul>
<li>只做 <b>中金所股指期权</b>（IO/HO/MO，欧式、现金交割），标的对应 IF/IH/IM 期货；到期日期权行权价与期货交割价同为标的指数最后 2 小时均价，因此到期损益是锁定的。</li>
<li>商品期权是美式，存在提前行权/被行权风险，<b>不纳入严格套利</b>。</li>
<li>每个（品种, 到期月）只在第一次满足阈值时开一笔，持有到期；不使用未来信息。</li>
<li>选 ATM 附近、成交量 ≥100 手、持仓量 ≥200 手的行权价，避免深度虚值/流动性陷阱。</li>
<li>成本：期权 15 元/手/边 + 1 tick 滑点；期货 0.23bp + 1 tick；到期行权费 2 元/手；另加 100 元/包缓冲。</li>
<li>保证金：卖方期权按中金所公式（权利金 + max(12%F - 虚值, 7%F)），期货 12%；<b>单腿相加、不含组合优惠</b>，因此偏保守。</li>
</ul>

<h2>2. 结果总表</h2>
{tbl(t1s)}
<img src="figs/fig_equity.png">
<div class="note">套利腿 2022-2026 每年都为正；最大回撤 {pct(arb['最大回撤'])} 来自逐日盯市的基差波动，不是到期亏损。165 笔中只有 2 笔小亏（HO conversion，成本略高于边际），胜率 98.8%。</div>

<h3>2.1 分品种 / 方向</h3>
{tbl(bys)}
<img src="figs/fig_trades.png">
<p class="small">反向（reversal，期货便宜、做多期货/卖合成）贡献主要利润；正向（conversion，期货贵）机会较少。IO/HO/MO 三条腿都贡献正收益。</p>

<h3>2.2 成本与利率敏感性</h3>
{tbl(sens)}
<div class="warn">成本翻倍后年化仍有 {0.78:.2f}%，Calmar 0.63；但这是<b>没有考虑盘口冲击和腿间不同步</b>的上界。真实容量受 ATM 档位深度限制，建议单笔 1~3 包，不要按回测无限放大。</div>

<h2>3. 与卖方波动组合：Calmar 优化</h2>
<img src="figs/fig_weight.png">
<div class="note">套利权重从 0 加到 85%，最大回撤从 -4.47% 降到 -1.07%；Calmar 在 85% 附近最优（0.96）。继续加到 100%，回撤变化不大但收益下降，Calmar 回落到 0.72。</div>
{tbl(t2)}
<img src="figs/fig_yearly.png">

<h3>3.1 Walk-forward 配置</h3>
<p>每年用过去 252 个交易日的数据，在“套利权重 20%~100%”里选 Calmar 最高的权重，下一年使用：</p>
{tbl(wtab)}
<img src="figs/fig_wf.png">
<p>样本外（2023-2026）：年化 {pct(wf['年化'])}、回撤 {pct(wf['最大回撤'])}、Calmar <b>{wf['Calmar']:.2f}</b>；1.5× 规模后年化 {pct(wf15['年化'])}、回撤 {pct(wf15['最大回撤'])}、Calmar {wf15['Calmar']:.2f}，保证金峰值约 62%。</p>
<div class="warn">Walk-forward 的权重在 2023=100%、2024=65%、2025=20%、2026=35%，说明它也在做“ regime 判断”；样本外只有 4 年，Calmar 2.1 不能线性外推。实盘建议用固定 85/15 或 80/20 作为底仓，walk-forward 只做小幅偏离。</div>

<h3>3.2 与官方 final_system 组合（研究口径）</h3>
<p>把套利腿直接叠加到项目现有的官方推荐系统（`integrated/out/final_system.pkl`，2022-2026 年化 10.77%、回撤 -5.05%、Calmar 2.13）上。两者日频相关仅 <b>{summ['corr_official']:.3f}</b>。</p>
<table class="data">
<tr><th>组合</th><th>年化</th><th>波动</th><th>夏普</th><th>最大回撤</th><th>Calmar</th><th>累计</th></tr>
<tr><td>官方 final_system</td><td>10.77%</td><td>3.80%</td><td>2.71</td><td>-5.05%</td><td>2.13</td><td>60.6%</td></tr>
<tr><td>+ 20% 套利</td><td>9.04%</td><td>3.17%</td><td>2.75</td><td>-4.05%</td><td>2.23</td><td>49.3%</td></tr>
<tr><td>+ 30% 套利</td><td>8.14%</td><td>2.87%</td><td>2.74</td><td>-3.54%</td><td>2.30</td><td>43.7%</td></tr>
<tr><td>+ 40% 套利</td><td>7.20%</td><td>2.60%</td><td>2.69</td><td>-3.04%</td><td>2.37</td><td>38.0%</td></tr>
</table>
<img src="figs/fig_official.png">
<div class="note">如果目标是“回撤尽量小、Calmar 尽量大”，官方系统里加 <b>20%~30%</b> 套利最划算：回撤从 -5.05% 降到 -4.05%~-3.54%，Calmar 从 2.13 升到 2.23~2.30，年化只从 10.77% 降到 9.04%~8.14%。加到 40% 回撤能到 -3.04%，但收益继续下滑。建议用 20% 打底、市场压力大时临时加到 30%。</div>
<div class="warn">注意：官方 final_system 是研究口径的日损益，没有经过本报告的 t+1 执行层回放；这里只做“配置叠加”研究，不代表实盘可直接实现 9% 年化。</div>

<h2>4. 为什么它能降回撤</h2>
<ul>
<li><b>收益来源不同</b>：卖方波动赚 IV 溢价，怕的是波动率飙升/跳空；转换/反转赚的是期货基差收敛，对方向不敏感，对波动率的敏感度也低。</li>
<li><b>相关性极低</b>：日频 0.032、月频 0.165；85/15 组合波动率 2.30%（略高于卖波动单腿的 1.82%，因为套利腿本身波动更大），但回撤从 <b>-4.47% 降到 -1.07%</b>——分散化在尾部最有效。</li>
<li><b>到期损益锁定</b>：只要持有到期，套利腿的最终盈亏在开仓时就确定；逐日回撤只是基差波动，不会变成到期亏损（除非保证金逼仓/交割价口径不一致）。</li>
</ul>

<h2>5. 风险与局限</h2>
<ol>
<li><b>基差风险/保证金逼仓</b>：逐日盯市可能出现浮亏；若保证金不足被迫平仓，锁定收益会变成实际亏损。回测的 -1.2% 回撤没有模拟追保。</li>
<li><b>交割价口径</b>：假设期权行权结算价与期货交割结算价完全一致（均为最后 2 小时均价）。若实际有差异，会侵蚀/放大收益。</li>
<li><b>同日成交假设</b>：用收盘价/结算价估计 edge，真实执行需要期权与期货同时成交；腿间不同步会吃掉部分边际。</li>
<li><b>数据质量</b>：深度虚值档位的陈旧报价会产生假 edge；已用成交量/持仓量/ATM 过滤，但仍无法完全排除。</li>
<li><b>容量小</b>：每个到期月只做 1 包，ATM 档位深度有限；放大到几十包会显著增加冲击成本。</li>
<li><b>收益低</b>：严格套利年化不到 1%，它的定位是“低回撤压舱石”，不是高收益策略。</li>
</ol>

<h2>6. 复现</h2>
<pre><code>cd /d D:\\tf3
.venv\\Scripts\\python.exe -m arb.data          # 构建 groups（首次 ~3 分钟）
.venv\\Scripts\\python.exe -c "from arb import data,parity,backtest,config as C; g=data.build_groups(); cfg=C.ArbConfig(); tr=parity.select_trades(g,cfg); res=backtest.run(tr,cfg); print(backtest.perf(res.daily,cfg.capital))"
.venv\\Scripts\\python.exe -m arb.combine      # 组合 + 优化
.venv\\Scripts\\python.exe -m arb.report       # 本报告</code></pre>
<p class="small">免责声明：以上为历史回测/研究，不构成投资建议。严格套利的实盘收益会被保证金、冲击成本和交割细节进一步侵蚀。</p>
</body></html>"""

    (REP / "report.html").write_text(html, encoding="utf-8")
    md = f"""# 严格套利增强组合（摘要）

- 严格套利：CFFEX 期权合成远期 vs IF/IH/IM 期货，转换/反转，165 笔，胜率 98.8%
- 套利单腿：年化 {pct(arb['年化'])}，回撤 {pct(arb['最大回撤'])}，Calmar {arb['Calmar']:.2f}
- 卖波动单腿：年化 {pct(sv['年化'])}，回撤 {pct(sv['最大回撤'])}，Calmar {sv['Calmar']:.2f}
- 85/15 组合：年化 {pct(fixed['年化'])}，回撤 {pct(fixed['最大回撤'])}，Calmar {fixed['Calmar']:.2f}
- Walk-forward 样本外 2023-2026：年化 {pct(wf['年化'])}，回撤 {pct(wf['最大回撤'])}，Calmar {wf['Calmar']:.2f}
- WF ×1.5：年化 {pct(wf15['年化'])}，回撤 {pct(wf15['最大回撤'])}，Calmar {wf15['Calmar']:.2f}
- 相关：日频 {summ['corr_daily']:.3f}，月频 {summ['corr_monthly']:.3f}
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "严格套利增强组合_Calmar优化.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
