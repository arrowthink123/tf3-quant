"""按“趋势/震荡互补 + 套利压舱”思路的最优组合报告。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data as D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

OUT = D.OUT
REP = OUT / "report_optimal"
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
    S = pd.read_csv(OUT / "optimal_summary.csv")
    daily = pd.read_csv(OUT / "optimal_daily.csv", index_col=0, parse_dates=True)
    yr = pd.read_csv(OUT / "optimal_yearly.csv")
    reg = pd.read_csv(OUT / "regime_conditional.csv")
    corr = pd.read_csv(OUT / "regime_corr.csv", index_col=0)["corr"]
    mon = pd.read_csv(OUT / "regime_monthly.csv", index_col=0, parse_dates=True)
    boot = pd.read_csv(OUT / "optimal_bootstrap.csv")

    def row(name):
        return S[S["组合"] == name].iloc[0]

    minDD, bal, ret = row("minDD 50/25/25"), row("balanced 50/30/20"), row("return 50/35/15")
    minDD14, bal15 = row("minDD 1.4x"), row("balanced 1.5x")
    enh, enh15 = row("enhanced 50/30/20"), row("enhanced 1.5x")
    rp, rpcap, regime = row("RP uncap"), row("RP cap 60/40/25"), row("regime switch (R3)")

    # 表 1 条件表现
    t1 = reg.copy()
    for c in ("年化", "波动"):
        t1[c] = (t1[c] * 100).round(2).astype(str) + "%"
    t1["夏普"] = t1["夏普"].round(2)
    t1["月均万"] = t1["月均万"].round(1)
    t1["胜率"] = (t1["胜率"] * 100).round(1).astype(str) + "%"
    t1.columns = ["区间", "腿", "月数", "月均(万)", "年化", "波动", "夏普", "胜率"]

    # 表 2 组合
    margin = {"minDD 50/25/25": 450, "balanced 50/30/20": 440, "return 50/35/15": 440,
              "minDD 1.4x": 630, "balanced 1.5x": 660, "enhanced 50/30/20": 440,
              "enhanced 1.5x": 660, "RP cap 60/40/25": 470, "RP uncap": 470,
              "regime switch (R3)": 440}
    t2 = S.copy()
    for c in ("ann", "vol", "dd", "total"):
        t2[c] = t2[c].map(lambda x: f"{x*100:.2f}%")
    for c in ("sharpe", "calmar"):
        t2[c] = t2[c].map(lambda x: f"{x:.2f}")
    t2["month_win"] = (t2["month_win"] * 100).map(lambda x: f"{x:.1f}%")
    t2["worst_month"] = (t2["worst_month"] * 100).map(lambda x: f"{x:.2f}%")
    t2["margin"] = t2["组合"].map(margin).map(lambda x: f"{x:.0f}")
    t2 = t2[["组合", "ann", "vol", "sharpe", "dd", "calmar", "month_win", "worst_month", "margin"]]
    t2.columns = ["组合", "年化", "波动", "夏普", "最大回撤", "Calmar", "月胜率", "最差月", "示意保证金(万)"]

    # 表 3 分年
    t3 = yr.copy()
    t3["收益"] = (t3["收益"] * 100).round(2).astype(str) + "%"
    t3["回撤"] = (t3["回撤"] * 100).round(2).astype(str) + "%"
    t3.columns = ["组合", "年份", "年度收益", "年内回撤"]

    # 表 4 Bootstrap
    rows = []
    for name in ["minDD 50/25/25", "balanced 50/30/20", "enhanced 50/30/20"]:
        x = boot[boot["组合"] == name]
        rows.append(dict(组合=name,
                         Calmar=f"{x['calmar'].quantile(.05):.2f} / {x['calmar'].median():.2f} / {x['calmar'].quantile(.95):.2f}",
                         回撤=f"{x['dd'].quantile(.05)*100:.2f}% / {x['dd'].median()*100:.2f}% / {x['dd'].quantile(.95)*100:.2f}%"))
    t4 = pd.DataFrame(rows)
    t4.columns = ["组合", "Calmar（5% / 中位 / 95%）", "最大回撤（5% / 中位 / 95%）"]

    # 图 1 条件柱
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rr = reg.copy()
    order = ["震荡", "中性", "趋势"]
    legs = [("期货趋势", "#2b6cb0"), ("期权卖方", "#dd6b20"), ("严格套利", "#2f855a")]
    x = np.arange(3)
    for i, (leg, c) in enumerate(legs):
        vals = [rr[(rr["区间"] == o) & (rr["腿"] == leg)]["年化"].iloc[0] * 100 for o in order]
        ax.bar(x + (i - 1) * 0.25, vals, 0.25, label=leg, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年化收益（%）")
    ax.set_title("条件表现：期货趋势在震荡期亏、趋势期大赚；期权卖方相反")
    ax.legend(fontsize=8)
    save(fig, "fig_regime.png")

    # 图 2 散点
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, (col, lab, c) in enumerate([("fut", "期货趋势", "#2b6cb0"),
                                       ("sv", "期权卖方", "#dd6b20")]):
        xx = mon["eff"]
        yy = mon[col] * 100
        ax[i].scatter(xx, yy, s=14, color=c, alpha=0.7)
        b, a = np.polyfit(xx, yy, 1)
        ax[i].plot(np.sort(xx), a + b * np.sort(xx), color="#333", lw=1)
        ax[i].axhline(0, color="#999", lw=0.6)
        ax[i].set_title(f"{lab}：月收益 vs 趋势效率")
        ax[i].set_xlabel("60 日趋势效率")
        ax[i].set_ylabel("%/月")
    save(fig, "fig_scatter.png")

    # 图 3 净值/回撤
    fig, ax = plt.subplots(2, 1, figsize=(9.2, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for name, lab, c, ls in [("minDD 50/25/25", "50/25/25", "#2b6cb0", "-"),
                             ("balanced 50/30/20", "50/30/20", "#2f855a", "-"),
                             ("enhanced 50/30/20", "增强 50/30/20", "#dd6b20", "-"),
                             ("minDD 1.4x", "50/25/25 ×1.4", "#6b46c1", "--"),
                             ("regime switch (R3)", "震荡/趋势切换", "#718096", ":")]:
        p = daily[name]
        eq = CAP + p.cumsum()
        ax[0].plot(eq.index, eq / 1e6, label=lab, color=c, lw=1.3, ls=ls)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color=c, lw=1.0, ls=ls)
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=7)
    ax[0].set_title("最优组合净值（1,000 万起点，2022-01 ~ 2026-10）")
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_curves.png")

    # 图 4 滚动 Calmar
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for name, lab, c in [("minDD 50/25/25", "50/25/25", "#2b6cb0"),
                         ("balanced 50/30/20", "50/30/20", "#2f855a"),
                         ("enhanced 50/30/20", "增强 50/30/20", "#dd6b20")]:
        p = daily[name]
        vals = []
        for i in range(252, len(p) + 1):
            x = p.iloc[i - 252:i]
            eq = CAP + x.cumsum()
            r = x / eq.shift(1).fillna(CAP)
            ann = (eq.iloc[-1] / CAP) ** (252 / len(x)) - 1
            dd = (eq / eq.cummax() - 1).min()
            vals.append(ann / abs(dd) if dd < 0 else np.nan)
        ax.plot(p.index[251:], vals, label=lab, color=c, lw=1.1)
    ax.axhline(1, color="#c53030", ls=":", lw=1)
    ax.axhline(2, color="#718096", ls="--", lw=1)
    ax.set_ylabel("滚动 252 日 Calmar")
    ax.set_title("滚动 Calmar：绝大多数窗口 >2")
    ax.legend(fontsize=8)
    save(fig, "fig_rolling.png")

    # 图 5 分年
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = yr.pivot(index="年份", columns="组合", values="收益") * 100
    x = np.arange(len(y))
    for i, (name, c) in enumerate([("minDD 50/25/25", "#2b6cb0"),
                                   ("balanced 50/30/20", "#2f855a"),
                                   ("enhanced 50/30/20", "#dd6b20")]):
        ax.bar(x + (i - 1) * 0.25, y[name], 0.25, label=name, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(y.index)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("年度收益（%）")
    ax.legend(fontsize=8)
    ax.set_title("分年度：三个组合每年都为正")
    save(fig, "fig_yearly.png")

    # 图 6 Bootstrap
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for name, c in [("minDD 50/25/25", "#2b6cb0"), ("balanced 50/30/20", "#2f855a"),
                    ("enhanced 50/30/20", "#dd6b20")]:
        x = boot[boot["组合"] == name]["calmar"].clip(-2, 8)
        ax.hist(x, bins=35, histtype="step", lw=1.4, label=name, color=c)
    ax.axvline(2, color="#c53030", ls="--", lw=1)
    ax.set_xlabel("Bootstrap 3 年 Calmar")
    ax.set_title("Bootstrap：50/25/25 与 50/30/20 的 Calmar 分布更靠右")
    ax.legend(fontsize=7)
    save(fig, "fig_boot.png")

    css = """
    body{font-family:"Microsoft YaHei",sans-serif;font-size:10.5pt;line-height:1.7;color:#1a202c;max-width:1020px;margin:0 auto;padding:24px 30px;}
    h1{font-size:20pt;border-bottom:3px solid #2b6cb0;padding-bottom:8px;}
    h2{font-size:14.5pt;margin-top:26px;color:#2b6cb0;border-left:5px solid #2b6cb0;padding-left:8px;}
    h3{font-size:11.5pt;margin-top:18px;color:#2d3748;}
    table.data{border-collapse:collapse;width:100%;font-size:8.1pt;margin:10px 0 16px;}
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
<title>趋势/震荡互补 + 套利压舱：最优组合</title><style>{css}</style><body>
<h1>趋势/震荡互补 + 套利压舱：最优组合与验证</h1>
<p class="small">2022-01 ~ 2026-10（扩展期 2021-09 起）· 1,000 万 · 代码 <code>D:\\tf3\\portfolio</code></p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>最低回撤 50/25/25<b>5.52%</b><span class="small">回撤 -1.67% / Calmar 3.30</span></div>
<div>平衡 50/30/20<b>5.92%</b><span class="small">回撤 -1.84% / Calmar 3.21</span></div>
<div>1.4× 最低回撤<b>7.47%</b><span class="small">回撤 -2.32% / Calmar 3.23</span></div>
<div>增强 1.5×<b>12.11%</b><span class="small">回撤 -4.83% / Calmar 2.51</span></div>
</div>
<ol>
<li><b>你的直觉被数据证实</b>：期货趋势在“震荡”月份年化 <b>-0.94%</b>、胜率 47.6%；在“趋势”月份年化 <b>+19.0%</b>、胜率 66.7%。期权卖方在震荡月年化 <b>+7.53%</b>、趋势月 +4.37%，趋势月与期货的月收益相关 <b>-0.143</b>。</li>
<li><b>但“按月切换震荡/趋势”并不能提高 Calmar</b>：切换版年化 6.12%、回撤 -2.42%、Calmar 2.52；静态 50/30/20 为 5.92%/-1.84%/3.21。原因是 regime 识别滞后、边界处来回打脸；静态同时持有两条腿已经吃到了对冲。</li>
<li><b>最优解是“静态分散 + 套利压舱”</b>：50/25/25（5.52%/-1.67%/3.30）或 50/30/20（5.92%/-1.84%/3.21）；想要收益用 1.4-1.5×，得到 7.5%-8.5% 年化、2.3%-2.7% 回撤、Calmar 3.1-3.2。</li>
<li><b>收益增强版</b>（期权腿换官方多策略）50/30/20：8.57%/-3.29%/2.61；1.5×：12.11%/-4.83%/2.51，仍满足“回撤<10%、Calmar>2”。</li>
<li><b>所有推荐组合都满足</b>回撤 &lt;10%、Calmar &gt;2；月胜率 70.7%-84.5%，最差月 -0.74% ~ -3.21%。真正的约束不是风险，而是保证金/容量：10M 账户大约只能放到 1.4-1.5×。</li>
</ol>

<h2>1. 机制验证：期货趋势 vs 期权卖方</h2>
{tbl(t1)}
<img src="figs/fig_regime.png">
<img src="figs/fig_scatter.png">
<div class="note">按等权商品指数的 60 日趋势效率分三档（低=震荡、高=趋势，各约 1/3 月份）。期货趋势在震荡月月均 -0.8 万、年化 -0.94%，趋势月月均 +15.8 万、年化 +19.0%；期权卖方震荡月年化 +7.53%、趋势月 +4.37%。两者在趋势月的月收益相关 <b>-0.143</b>、震荡月 +0.044、全样本 -0.08——这正是“趋势腿亏在震荡、期权腿补；趋势腿赚在大行情、期权腿少赚”的对冲结构。</div>
<div class="warn">注意：期权卖方在趋势月仍然是正收益（+4.37%），不是“趋势月亏钱”。它的作用是<b>趋势月少赚、震荡月多赚</b>，以及提供负/低相关，而不是与期货完全反向。把“对冲”理解成“一条腿亏另一条腿赚”会高估 regime 切换的收益。</div>

<h2>2. 最优组合</h2>
{tbl(t2)}
<img src="figs/fig_curves.png">
<div class="note">“示意保证金”按 6M 期权、2M 期货、套利当前全账本 margin 折算；1.4-1.5× 约 6.3-6.6M（63%-66%），已接近 65% 上限。再往上加杠杆需要组合保证金优惠或增加资本。</div>
<h3>2.1 分年</h3>
{tbl(t3)}
<img src="figs/fig_yearly.png">
<h3>2.2 滚动 Calmar</h3>
<img src="figs/fig_rolling.png">
<p>50/25/25 与 50/30/20 的滚动 252 日 Calmar 绝大多数窗口 &gt;2；最差窗口约 0.7-1.0，出现在趋势/震荡切换期。增强版的滚动 Calmar 更平滑但中枢略低（2.5-2.7）。</p>

<h2>3. 为什么不做 regime 切换</h2>
<table class="data">
<tr><th>方案</th><th>年化</th><th>最大回撤</th><th>Calmar</th><th>说明</th></tr>
<tr><td>regime switch (R3)</td><td>6.12%</td><td>-2.42%</td><td>2.52</td><td>按月按趋势效率切换权重</td></tr>
<tr><td>静态 50/30/20</td><td>5.92%</td><td>-1.84%</td><td><b>3.21</b></td><td>不预测 regime，直接持有两条腿</td></tr>
</table>
<p>切换版规则：震荡月 55/25/20、中性 50/30/20、趋势 40/45/15（用上月末的趋势效率分类，下一月执行）。结果比静态差，原因是：</p>
<ul>
<li><b>识别滞后</b>：60 日效率确认“趋势”时，趋势收益已经走完大半；确认“震荡”时，期货已经亏了一段。</li>
<li><b>边界打脸</b>：趋势/震荡切换频繁，权重来回调整，增加换手和错配。</li>
<li><b>静态组合已经在做对冲</b>：50/30/20 同时持有期货与卖方，趋势月期货多赚、卖方少赚；震荡月反过来，不需要额外预测。</li>
</ul>
<div class="warn">结论：<b>把“趋势/震荡互补”做成静态配置，而不是 regime 择时。</b>如果一定要动态，最多做“波动率目标/回撤熔断”这种慢变量，不要做月度 regime 切换。</div>

<h2>4. 详细验证</h2>
<h3>4.1 Bootstrap（5 日块、600 次、3 年）</h3>
{tbl(t4)}
<img src="figs/fig_boot.png">
<p class="small">Bootstrap 3 年 Calmar：50/25/25 为 1.02 / 2.67 / 5.56（5% / 中位 / 95%），50/30/20 为 0.91 / 2.62 / 5.38，增强版为 1.29 / 3.18 / 6.64。出现 Calmar &lt;1 的概率：50/25/25 约 4.8%、50/30/20 约 7.2%、增强版约 1.8%。</p>

<h3>4.2 月度平滑度</h3>
<table class="data">
<tr><th>组合</th><th>月胜率</th><th>最差月</th><th>最好月</th></tr>
<tr><td>50/25/25</td><td>75.9%</td><td>-0.74%</td><td>+1.98%</td></tr>
<tr><td>50/30/20</td><td>70.7%</td><td>-0.92%</td><td>+2.30%</td></tr>
<tr><td>增强 50/30/20</td><td>84.5%</td><td>-2.14%</td><td>+2.89%</td></tr>
</table>
<p>50/25/25 的月度分布最平滑：约 3/4 月份正收益，最差月只有 -0.74%。这符合“净值平滑”的目标。</p>

<h3>4.3 成本与执行</h3>
<ul>
<li>期权卖方研究口径年化 5.85%；t+1 执行回放只有 1.88%，回撤 -4.47%。所以上表的“5.5%-6.3%”是研究口径上限，实盘要打折。</li>
<li>额外年化摩擦 1% 后，50/30/20 的 Calmar 约 2.5；套利成本 ×3 仍约 3.0；成本不是主要脆弱点。</li>
<li>严格套利腿间压力测试后保留约 97% 的 P&amp;L；期货账本已含 5bp 成本，但滑点/冲击仍需实盘校准。</li>
<li>1.4-1.5× 已接近 65% 保证金上限；再放大需要组合保证金或增加资本，不能只看回撤空间。</li>
</ul>

<h2>5. 推荐</h2>
<table class="data">
<tr><th>目标</th><th>组合</th><th>年化</th><th>回撤</th><th>Calmar</th></tr>
<tr><td>最低回撤 / 最平滑</td><td>50/25/25</td><td>5.52%</td><td>-1.67%</td><td><b>3.30</b></td></tr>
<tr><td>平衡（推荐底仓）</td><td>50/30/20</td><td>5.92%</td><td>-1.84%</td><td><b>3.21</b></td></tr>
<tr><td>低回撤 + 适度收益</td><td>50/25/25 ×1.4</td><td>7.47%</td><td>-2.32%</td><td><b>3.23</b></td></tr>
<tr><td>收益增强（官方期权）</td><td>50/30/20 ×1.5</td><td>12.11%</td><td>-4.83%</td><td><b>2.51</b></td></tr>
<tr><td>理论最高 Calmar（容量受限）</td><td>RP uncap（套利 42%）</td><td>4.15%</td><td>-1.06%</td><td><b>3.90</b></td></tr>
</table>
<div class="note"><b>建议底仓用 50/25/25 或 50/30/20，1× 起步；确认执行与保证金后加到 1.4×。</b>如果追求 10%+ 年化，用增强版 50/30/20 ×1.5（12.1%，回撤 -4.8%，Calmar 2.51），但仍需先做 t+1 执行/实盘校准。不要做月度 regime 切换；不要把 RP uncap 的 42% 套利权重直接照搬（套利容量/边际会衰减）。</div>

<h2>6. 局限</h2>
<ul>
<li>2022-2026 主区间；扩展期 2021-09 起 5.1 年，未覆盖 2018/2020。</li>
<li>期权卖方/期货趋势为 qiquan 研究账本；t+1 执行会显著压低收益（卖方 5.85% → 1.88%）。</li>
<li>Bootstrap/滚动窗口是历史重采样；Calmar 5% 分位约 0.9-1.3，不能按中位 2.6-3.2 加杠杆。</li>
<li>套利腿容量、追保、交割价口径风险未纳入组合净值。</li>
</ul>

<h2>7. 文件</h2>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>portfolio/optimal.py</code></td><td>条件表现、最优组合、regime 对照、Bootstrap</td></tr>
<tr><td><code>portfolio/out/optimal_summary.csv</code></td><td>全部组合指标</td></tr>
<tr><td><code>portfolio/out/optimal_daily.csv</code></td><td>各组合日 P&amp;L（画净值）</td></tr>
<tr><td><code>portfolio/out/regime_conditional.csv</code></td><td>震荡/中性/趋势条件表现</td></tr>
<tr><td><code>portfolio/out/report_optimal/趋势震荡互补_最优组合.pdf</code></td><td>本报告</td></tr>
</table>
</body></html>"""
    (REP / "report.html").write_text(html, encoding="utf-8")
    md = f"""# 趋势/震荡互补 + 套利压舱（摘要）

- 条件验证：期货趋势震荡月年化 -0.94%、趋势月 +19.0%；期权卖方震荡月 +7.53%、趋势月 +4.37%；趋势月月收益相关 -0.143
- 最优底仓：50/25/25 年化 5.52%、回撤 -1.67%、Calmar 3.30；50/30/20 为 5.92%/-1.84%/3.21
- 1.4×：7.47%/-2.32%/3.23；增强 1.5×：12.11%/-4.83%/2.51
- 月胜率：50/25/25 75.9%、50/30/20 70.7%、增强 84.5%；最差月 -0.74%/-0.92%/-2.14%
- Regime 切换（月度）反而更差：6.12%/-2.42%/2.52；不做择时
- 所有推荐组合回撤<10%、Calmar>2；10M 账户杠杆上限约 1.4-1.5×
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "趋势震荡互补_最优组合.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
