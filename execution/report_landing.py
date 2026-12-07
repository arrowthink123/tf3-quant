"""落地报告：执行层接入套利 + CTP 逐腿压力 + 相对价值试点。"""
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

from . import config as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

REP = C.OUT / "report_landing"
FIG = REP / "figs"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CAP = 10_000_000.0


def tbl(df):
    return df.to_html(index=False, classes="data", border=0, escape=False,
                      float_format=lambda v: f"{v:,.2f}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cb = json.loads((C.OUT / "combined" / "summary.json").read_text(encoding="utf-8"))
    rec = json.loads((C.OUT / "live" / "arb_recon.json").read_text(encoding="utf-8"))
    ls = json.loads((C.OUT / "legsim" / "summary.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(C.OUT / "legsim" / "grid.csv")
    rel = json.loads((C.ROOT / "arb" / "out" / "relative" / "summary.json").read_text(encoding="utf-8"))
    relt = pd.read_csv(C.ROOT / "arb" / "out" / "relative" / "trades.csv",
                       parse_dates=["entry", "exit"])
    relt["pnl"] = pd.to_numeric(relt["pnl"], errors="coerce")
    rd = pd.read_parquet(C.ROOT / "arb" / "out" / "relative" / "daily.parquet")
    cd = pd.read_csv(C.OUT / "combined" / "daily.csv", parse_dates=["date"]).set_index("date")
    ad = pd.read_parquet(C.ROOT / "arb" / "out" / "daily_cr.parquet")

    # 表
    t1 = pd.DataFrame([
        dict(账本="85% 严格套利 + 15% 卖波动 ×1.15", 年化=cb["perf"]["ann"],
             波动=cb["perf"]["vol"], 夏普=cb["perf"]["sharpe"],
             最大回撤=cb["perf"]["dd"], Calmar=cb["perf"]["calmar"],
             保证金峰值=cb["margin_max"]),
    ])
    t1s = t1.copy()
    for c in ("年化", "波动", "最大回撤", "保证金峰值"):
        t1s[c] = t1s[c].map(lambda x: f"{x * 100:.2f}%")
    for c in ("夏普", "Calmar"):
        t1s[c] = t1s[c].map(lambda x: f"{x:.2f}")

    t2 = pd.DataFrame([
        dict(项目="套利交易数", 数值=rec["trades"]),
        dict(项目="开仓票据", 数值=rec["open_tickets"]),
        dict(项目="平仓票据", 数值=rec["close_tickets"]),
        dict(项目="每笔仅开一次", 数值="是" if rec["open_once"] else "否"),
        dict(项目="每笔仅平一次", 数值="是" if rec["close_once"] else "否"),
        dict(项目="缺腿票据", 数值=rec["leg_bad"]),
    ])

    t3 = pd.DataFrame([
        dict(情景="基准（1 tick + 100 元缓冲）", 合计=ls["base_total"],
             单笔亏损概率="—", 说明="账本口径"),
        dict(情景="压力（basis 1 点 / 滑点 +1 tick / 单腿失败 2%）",
             合计=ls["stress_mean_total"],
             单笔亏损概率=f"{ls['loss_prob_avg']*100:.2f}%",
             说明=f"5% 分位 {ls['stress_p5_total']/1e4:.1f} 万 / 1% 分位 {ls['stress_p1_total']/1e4:.1f} 万"),
        dict(情景="极端（basis 4 点 / 滑点 +2 tick / 失败 5%）",
             合计=float(grid.sort_values("stress_mean_total").iloc[0]["stress_mean_total"]),
             单笔亏损概率=f"{grid.sort_values('stress_mean_total').iloc[0]['loss_prob_avg']*100:.1f}%",
             说明="每笔约 14% 概率亏钱"),
    ])
    t3s = t3.copy()
    for c in ("合计",):
        t3s[c] = t3s[c].map(lambda x: f"{x/1e4:,.1f} 万")

    relg = relt.groupby("strategy").agg(笔数=("pnl", "size"), 合计=("pnl", "sum"),
                                        均值=("pnl", "mean"),
                                        胜率=("pnl", lambda s: (s > 0).mean())).reset_index()
    relg["胜率"] = (relg["胜率"] * 100).round(1).astype(str) + "%"
    relg["合计"] = relg["合计"].map(lambda x: f"{x/1e4:,.1f} 万")
    relg["均值"] = relg["均值"].map(lambda x: f"{x:,.0f}")
    relg.columns = ["策略", "笔数", "合计", "均值(元)", "胜率"]
    t4 = pd.DataFrame([dict(组合="日历（期限结构）", 年化=rel["ann"], 最大回撤=rel["dd"],
                            Calmar=rel["calmar"], 保证金峰值=rel["margin_max"]),
                       dict(组合="偏斜（25Δ RR）", 年化=np.nan, 最大回撤=np.nan,
                            Calmar=np.nan, 保证金峰值=np.nan)])
    t4s = t4.copy()
    for c in ("年化", "最大回撤", "保证金峰值"):
        t4s[c] = t4s[c].map(lambda x: "—" if pd.isna(x) else f"{x * 100:.2f}%")
    t4s["Calmar"] = t4s["Calmar"].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")

    # 图 1 组合净值
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    eq = CAP + cd["pnl"].cumsum()
    ax[0].plot(eq.index, eq / 1e6, color="#2f855a", lw=1.5, label="85% 套利 + 15% 卖波动 ×1.15")
    ax[0].set_ylabel("权益（百万元）")
    ax[0].legend(fontsize=8)
    ax[0].set_title("组合账本（1,000 万起点）")
    ax[1].plot(eq.index, (eq / eq.cummax() - 1) * 100, color="#c53030", lw=1.1)
    ax[1].set_ylabel("回撤（%）")
    save(fig, "fig_combined.png")

    # 图 2 压力网格
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for sb, g in grid.groupby("sigma_basis"):
        ax.plot(g["extra_slip_ticks"], g["stress_mean_total"] / 1e4, marker="o",
                label=f"basis σ={sb:g} 点")
    ax.set_xlabel("额外滑点（tick）")
    ax.set_ylabel("165 笔合计（万元）")
    ax.set_title("CTP 逐腿压力：基差冲击 + 滑点 + 单腿失败")
    ax.legend(fontsize=7)
    save(fig, "fig_legsim.png")

    # 图 3 相对价值
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for st, g in relt.groupby("strategy"):
        eqr = g.sort_values("entry")["pnl"].cumsum() / 1e4
        ax.plot(g.sort_values("entry")["entry"], eqr, label=st, lw=1.2)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("累计盈亏（万元）")
    ax.set_title("相对价值试点：日历亏损、偏斜小赚，合计为负")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(0)
    save(fig, "fig_relative.png")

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

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>套利落地：执行层接入 + CTP 逐腿压力 + 相对价值试点</title><style>{css}</style><body>
<h1>套利落地报告：执行层接入、CTP 逐腿压力、相对价值试点</h1>
<p class="small">生成时间：2026-11-16 · 代码：<code>D:\\tf3\\execution</code> / <code>D:\\tf3\\arb</code></p>

<h2>0. 结论摘要</h2>
<div class="kpi">
<div>组合 Calmar<b>{cb['perf']['calmar']:.2f}</b><span class="small">85/15 ×1.15，回撤 {cb['perf']['dd']*100:.2f}%</span></div>
<div>票据覆盖<b>{rec['open_tickets']}/{rec['close_tickets']}</b><span class="small">165 笔开/平仓各一次</span></div>
<div>逐腿压力后<b>{ls['stress_mean_total']/1e4:.0f} 万</b><span class="small">基准 {ls['base_total']/1e4:.0f} 万，损失概率 {ls['loss_prob_avg']*100:.2f}%</span></div>
<div>相对价值试点<b>{rel['ann']*100:.2f}%</b><span class="small">年化，回撤 {rel['dd']*100:.2f}% → 不纳入</span></div>
</div>
<ol>
<li><b>严格套利已接进执行层</b>：`execution/arb_book.py` 把 165 笔套利包转成“期权两腿 + 期货一腿”的订单票据，标记 <code>all_or_none</code>；`run_all_daily.py` 合并卖方波动与套利票据。</li>
<li><b>票据对账 100% 覆盖</b>：165 笔交易各有且仅有一次开仓、一次平仓票据；缺腿 0。组合账本 85/15×1.15：年化 {cb['perf']['ann']*100:.2f}%、回撤 {cb['perf']['dd']*100:.2f}%、Calmar {cb['perf']['calmar']:.2f}、保证金峰值 {cb['margin_max']*100:.1f}%。</li>
<li><b>CTP 逐腿压力</b>：基准 165 笔合计 {ls['base_total']/1e4:.1f} 万；加入 1 点基差冲击、+1 tick 滑点、2% 单腿失败后仍 {ls['stress_mean_total']/1e4:.1f} 万，单笔亏损概率 {ls['loss_prob_avg']*100:.2f}%；极端情景（4 点基差、+2 tick、5% 失败）单笔亏损概率升到 {grid.sort_values('stress_mean_total').iloc[0]['loss_prob_avg']*100:.1f}%。</li>
<li><b>相对价值试点不达标</b>：日历 -62.2 万、偏斜 +24.9 万，合计 -37.3 万，年化 -0.84%、回撤 -6.10%；虽然单独风险预算，但会拖累组合，<b>不纳入</b>。代码保留在 <code>arb/relative.py</code>，后续需改 delta 对冲/退出规则再试。</li>
<li><b>最终建议</b>：执行层用 85/15×1.15（Calmar 0.96）；官方 final_system 里加 20%~30% 严格套利（Calmar 2.23~2.30、回撤 -4.05%~-3.54%）。相对价值暂不加。</li>
</ol>

<h2>1. 执行层接入</h2>
<h3>1.1 套利票据</h3>
<p>`arb_book.py` 读取 `arb/out/trades_cr.csv`，对每个套利包生成：</p>
<ul>
<li>conversion：买 C（n 手）、卖 P（n 手）、卖期货（1 手）；</li>
<li>reversal：卖 C（n 手）、买 P（n 手）、买期货（1 手）；</li>
<li>entry 日开仓、expiry 日平仓；票据带 <code>all_or_none=True</code> 和 “CTP 无原生组合单，逐腿报+失败回滚” 备注。</li>
</ul>
{tbl(t2)}
<p>合并入口：</p>
<pre><code>.venv\\Scripts\\python.exe -m execution.run_all_daily 2026-10-30</code></pre>
<p>输出 <code>execution/out/live/all_targets_YYYYMMDD.json</code>（卖方波动 + 套利）和 <code>all_tickets_YYYYMMDD.csv</code>。2026-10-30 示例：5 笔票据（4 笔卖方波动 + 1 笔套利），预估保证金 450 万。</p>

<h3>1.2 组合账本</h3>
{tbl(t1s)}
<img src="figs/fig_combined.png">
<p class="small">85% 严格套利 + 15% 卖方波动，整体 ×1.15；平均保证金 {cb['margin_avg']*100:.1f}%、峰值 {cb['margin_max']*100:.1f}%，在 65% 上限内。</p>

<h2>2. CTP 逐腿成交压力</h2>
<p>CTP 没有原生期权组合单，套利包只能逐腿报。若期权先成交、期货后成交（或反之），腿间基差会漂移。用 165 笔历史套利包做蒙特卡洛：</p>
<ul>
<li>期权两腿 + 期货一腿，额外滑点 U(0, N) tick；</li>
<li>腿间基差冲击 N(0, σ)，σ=0.5/1/2/4 点；</li>
<li>单腿失败概率 0/1/3/5%，失败则回滚已成交腿（2 tick + 半个基差）。</li>
</ul>
{tbl(t3s)}
<img src="figs/fig_legsim.png">
<div class="note">基准情景下 165 笔合计 39.4 万；压力后 38.4 万，5% 分位 30.9 万、1% 分位 27.4 万；单笔亏损概率 0.66%。说明 edge 对“1 点基差 + 1 tick 滑点”有足够缓冲；但基差到 4 点、滑点到 2 tick、失败率 5% 时，单笔亏损概率升到 14.1%，必须限制单包规模和腿间延迟。</div>
<div class="warn">这是压力模型，不是真实 CTP 成交记录；实盘需用仿真前置/小资金校准。建议：①先报流动性最好的一腿（期货），再报期权；②单包 ≤3 手；③腿间超过 30 秒未成交则回滚；④记录每笔的腿间价差。</div>

<h2>3. 相对价值试点（日历 / 偏斜）</h2>
<p>在严格套利之外，单独风险预算试了两条非严格套利的相对价值腿：</p>
<ul>
<li><b>日历</b>：近/远月 ATM call，期限结构 IV 差 z-score，|z|&gt;1.5 入场，持有 10 个交易日，期货 delta 对冲；</li>
<li><b>偏斜</b>：近月 25Δ call/put 风险反转，RR z-score，|z|&gt;1.5 入场，持有 10 个交易日，期货 delta 对冲。</li>
</ul>
{tbl(relg)}
{tbl(t4s)}
<img src="figs/fig_relative.png">
<div class="warn">试点结果不达标：日历 -62.2 万、偏斜 +24.9 万，合计 -37.3 万；胜率 40.5% / 50.0%，波动 3.39%、回撤 -6.10%。原因：10 天固定持有 + 只做入场 delta 对冲，vega/theta 暴露大；日历腿的期限结构信号不足以覆盖交易成本和方向漂移。<b>不纳入组合</b>，代码保留，后续若要继续需：①每日 delta 重平衡；②用 z 回归退出而不是固定 10 天；③用 straddle 而不是单边 call；④单独 5% 风险预算。</div>

<h2>4. 最终配置建议</h2>
<table class="data">
<tr><th>场景</th><th>配置</th><th>年化</th><th>最大回撤</th><th>Calmar</th></tr>
<tr><td>执行层（可落地）</td><td>85% 严格套利 + 15% 卖方波动 ×1.15</td><td>{cb['perf']['ann']*100:.2f}%</td><td>{cb['perf']['dd']*100:.2f}%</td><td>{cb['perf']['calmar']:.2f}</td></tr>
<tr><td>官方 final_system</td><td>+20% 严格套利</td><td>9.04%</td><td>-4.05%</td><td>2.23</td></tr>
<tr><td>官方 final_system</td><td>+30% 严格套利</td><td>8.14%</td><td>-3.54%</td><td>2.30</td></tr>
<tr><td>相对价值</td><td>暂不纳入</td><td>—</td><td>—</td><td>—</td></tr>
</table>
<div class="note">严格套利的定位是“低回撤压舱石”：收益不高（单腿年化 0.87%），但和卖方波动几乎不相关，能把组合回撤从 -4.47% 压到 -1.07%。不要用杠杆把它当收益引擎；放大前先解决追保、组合保证金和腿间同步。</div>

<h2>5. 文件</h2>
<table class="data">
<tr><th>文件</th><th>说明</th></tr>
<tr><td><code>execution/arb_book.py</code></td><td>套利包 → 每日订单票据 / 目标持仓</td></tr>
<tr><td><code>execution/run_all_daily.py</code></td><td>卖方波动 + 套利合并票据</td></tr>
<tr><td><code>execution/arb_recon.py</code></td><td>票据覆盖对账（165/165/165）</td></tr>
<tr><td><code>execution/combine_book.py</code></td><td>85/15×1.15 组合账本</td></tr>
<tr><td><code>execution/legsim.py</code></td><td>CTP 逐腿压力网格</td></tr>
<tr><td><code>arb/relative.py</code></td><td>日历/偏斜相对价值试点（不纳入）</td></tr>
<tr><td><code>execution/out/legsim/grid.csv</code></td><td>16 情景 × 交易压力结果</td></tr>
<tr><td><code>arb/out/relative/</code></td><td>相对价值日账本 / 逐笔 / 汇总</td></tr>
</table>

<h2>6. 复现</h2>
<pre><code>cd /d D:\\tf3
.venv\\Scripts\\python.exe -m execution.combine_book
.venv\\Scripts\\python.exe -m execution.arb_recon
.venv\\Scripts\\python.exe -m execution.legsim
.venv\\Scripts\\python.exe -m execution.run_all_daily 2026-10-30
.venv\\Scripts\\python.exe -m arb.relative
.venv\\Scripts\\python.exe -m execution.report_landing</code></pre>
<p class="small">免责声明：以上为历史回测/压力测试，不构成投资建议。真实 CTP 成交、追保、交割细节会进一步侵蚀收益。</p>
</body></html>"""
    (REP / "report.html").write_text(html, encoding="utf-8")

    md = f"""# 套利落地报告（摘要）

- 执行层：165 笔套利包全部转票据，开/平仓各 165 次，缺腿 0
- 组合 85/15×1.15：年化 {cb['perf']['ann']*100:.2f}%，回撤 {cb['perf']['dd']*100:.2f}%，Calmar {cb['perf']['calmar']:.2f}，保证金峰值 {cb['margin_max']*100:.1f}%
- CTP 逐腿压力：基准 {ls['base_total']/1e4:.1f} 万 → 压力 {ls['stress_mean_total']/1e4:.1f} 万；单笔亏损概率 {ls['loss_prob_avg']*100:.2f}%
- 极端情景（basis4/slip2/fail5%）：单笔亏损概率 {grid.sort_values('stress_mean_total').iloc[0]['loss_prob_avg']*100:.1f}%
- 相对价值试点：日历 -62.2 万、偏斜 +24.9 万，合计 -37.3 万，年化 {rel['ann']*100:.2f}%、回撤 {rel['dd']*100:.2f}% → 不纳入
- 最终：执行层 85/15×1.15；官方 final_system 加 20%~30% 严格套利
"""
    (REP / "report.md").write_text(md, encoding="utf-8")
    print(md)
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    pdf = REP / "套利落地_执行接入与CTP压力.pdf"
    if edge.exists():
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", (REP / "report.html").as_uri()],
                       check=False, timeout=120)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
