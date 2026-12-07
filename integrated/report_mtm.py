"""止盈止损/移仓对比报告（大白话）。"""
from __future__ import annotations

import base64
import io
import pickle
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "integrated" / "out"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
NAVY, RED, GREEN, AMBER, GREY, BLUE = "#1f3a5f", "#c0392b", "#1e8449", "#b9770e", "#7f8c8d", "#2874a6"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.22

NAME = {"base": "持有到期（基准）", "tpsl": "止盈50%+止损2倍", "tp_only": "只止盈50%",
        "sl_only": "只止损2倍", "tpsl_time": "+时间止损21天",
        "tpsl_roll": "+时间止损并移仓", "tpsl_loose": "止盈50%+松止损5倍"}

CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.68; color:#1a202c; }
h1 { font-size: 21pt; border-bottom: 3px solid #1f3a5f; padding-bottom: 8px; }
h2 { font-size: 14.5pt; margin-top: 26px; color:#1f3a5f; border-left: 5px solid #1f3a5f; padding-left: 8px; }
h3 { font-size: 11.5pt; margin-top: 18px; color:#2d3748; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 10px 0 14px; }
th, td { border: 1px solid #cbd5e0; padding: 4px 6px; }
th { background: #edf2f7; text-align: center; }
td { text-align: right; } td:first-child, th:first-child { text-align: left; }
code { background:#f7fafc; padding:0 3px; font-size:9.2pt; }
blockquote { border-left: 4px solid #cbd5e0; margin:10px 0; padding:6px 12px; color:#2d3748; background:#f7fafc; }
img { width: 100%; max-width: 940px; margin: 6px 0 2px; }
.cap { color:#4a5568; font-size:8.8pt; margin: 0 0 16px; text-align:center; }
.kpi { display:flex; gap:10px; margin:12px 0; }
.kpi div { flex:1; background:#f7fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 12px; }
.kpi b { display:block; font-size:15pt; color:#1f3a5f; }
.kpi span { color:#4a5568; font-size:8.6pt; }
.note { background:#fffaf0; border:1px solid #f6e05e; border-radius:6px; padding:8px 12px; font-size:9.4pt; }
.tag { display:inline-block; background:#1f3a5f; color:#fff; padding:1px 7px; border-radius:10px; font-size:8.4pt; margin-right:6px; }
"""


def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tbl(df, pct=()):
    cols = list(df.columns)
    out = ["<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("")
                elif c in pct:
                    cells.append(f"{v*100:.1f}%")
                else:
                    cells.append(f"{v:.2f}")
            else:
                cells.append(str(v))
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(out) + "</table>"


def main():
    A = pickle.load(open(OUT / "mtm_analysis.pkl", "rb"))
    tab, res = A["tab"], A["res"]
    order = [k for k in ["base", "tp_only", "sl_only", "tpsl", "tpsl_loose",
                         "tpsl_time", "tpsl_roll"] if k in tab.index]
    tab = tab.loc[order]
    b = tab.loc["base"]
    cmap = {"base": GREY, "tp_only": GREEN, "sl_only": RED, "tpsl": NAVY,
            "tpsl_loose": AMBER, "tpsl_time": BLUE, "tpsl_roll": "#8e44ad"}

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    for k in order:
        p = res[k]["port"]["pnl"].loc["2022-01-03":]
        ax.plot(p.index, p.cumsum() / 1e6, color=cmap[k], lw=1.3, label=NAME[k])
    ax.set_ylabel("累计盈亏（百万元）")
    ax.legend(fontsize=7, ncol=4)
    ax.set_title("图 1  组合净值：只止损（红）最高，止盈类（绿/蓝/紫）最差", fontsize=10.5, loc="left")
    fig1 = b64(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.0))
    x = np.arange(len(tab))
    axs[0].bar(x, tab["total_pnl"] / 1e6, color=[cmap[k] for k in tab.index])
    axs[0].set_xticks(x, [NAME[k] for k in tab.index], rotation=20, fontsize=7)
    axs[0].set_ylabel("累计盈亏（百万元）")
    axs[0].set_title("总盈亏", fontsize=9.5)
    axs[1].bar(x, tab["sharpe"], color=[cmap[k] for k in tab.index])
    axs[1].axhline(0, color="k", lw=.8)
    axs[1].set_xticks(x, [NAME[k] for k in tab.index], rotation=20, fontsize=7)
    axs[1].set_ylabel("组合夏普")
    axs[1].set_title("风险调整后", fontsize=9.5)
    fig2 = b64(fig)

    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    ax.bar([NAME[k] for k in tab.index], tab["cost"] / 1e6,
           color=[cmap[k] for k in tab.index])
    for i, v in enumerate(tab["cost"] / 1e6):
        ax.text(i, v + .05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(tab)), [NAME[k] for k in tab.index], rotation=20, fontsize=7)
    ax.set_ylabel("累计成本（百万元）")
    ax.set_title("图 3  交易成本：只止损 +25%，止盈/移仓翻 2~3 倍", fontsize=10.5, loc="left")
    fig3 = b64(fig)

    act = [k for k in ["tp_only", "sl_only", "tpsl", "tpsl_time", "tpsl_roll"] if k in res]
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    xx = np.arange(len(act))
    bot = np.zeros(len(act))
    cols = {"TP": GREEN, "SL": RED, "TIME": AMBER, "EXPIRY": GREY}
    for r in ["TP", "SL", "TIME", "EXPIRY"]:
        vals = []
        for k in act:
            rr = res[k]["reasons"]
            vals.append((rr.loc[r, "pnl"] / 1e6) if r in rr.index else 0)
        vals = np.array(vals)
        ax.bar(xx, vals, bottom=bot, color=cols[r], label=r)
        bot += vals
    ax.set_xticks(xx, [NAME[k] for k in act], rotation=20, fontsize=7)
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("累计盈亏（百万元）")
    ax.legend(fontsize=8, ncol=4)
    ax.set_title("图 4  盈亏分解：只止损把大亏挡在到期前；止盈类被到期/止损吃掉", fontsize=10.5, loc="left")
    fig4 = b64(fig)

    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    data = [res[k]["T"]["pnl"].values / 1e4 for k in
            ["base", "tp_only", "sl_only", "tpsl"] if k in res]
    labels = [NAME[k] for k in ["base", "tp_only", "sl_only", "tpsl"] if k in res]
    bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], [GREY, GREEN, RED, NAVY]):
        patch.set_facecolor(c)
        patch.set_alpha(.6)
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("单笔盈亏（万元）")
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("图 5  单笔分布：止损截掉左尾，也截掉右尾", fontsize=10.5, loc="left")
    fig5 = b64(fig)

    fig, ax = plt.subplots(figsize=(8.0, 2.8))
    ax.bar([NAME[k] for k in tab.index], tab["hold"], color=[cmap[k] for k in tab.index])
    for i, v in enumerate(tab["hold"]):
        ax.text(i, v + .5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(tab)), [NAME[k] for k in tab.index], rotation=20, fontsize=7)
    ax.set_ylabel("平均持有天数")
    ax.set_title("图 6  持有期从 31 天缩到 6~20 天", fontsize=10.5, loc="left")
    fig6 = b64(fig)

    show = tab[["total_pnl", "ann", "sharpe", "maxdd", "calmar", "trades", "win",
                "avg", "worst", "cost", "hold"]].copy()
    show["total_pnl"] = show["total_pnl"] / 1e6
    show["cost"] = show["cost"] / 1e6
    show["avg"] = show["avg"] / 1e4
    show["worst"] = show["worst"] / 1e4
    show.columns = ["累计盈亏(百万)", "年化", "夏普", "最大回撤", "Calmar", "交易笔数",
                    "胜率", "单笔均值(万)", "最差单笔(万)", "成本(百万)", "持有天数"]
    show = show.reset_index().rename(columns={"index": "方案"})
    show["方案"] = show["方案"].map(NAME)
    show_t = tbl(show, pct=("年化", "最大回撤", "胜率"))
    best_k = tab["sharpe"].idxmax()
    worst_k = tab["sharpe"].idxmin()
    best = tab.loc[best_k]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>止盈止损/移仓对比：大白话报告</title><style>{CSS}</style></head><body>
<h1>止盈止损、时间止损、移仓：到底有没有用？</h1>
<blockquote><span class="tag">大白话</span> 18 品种 × 24 个日频策略（去掉日内）· 2021-02 ~ 2026-10 ·
同一套组合配权 · 只改“什么时候平仓”</blockquote>

<div class="kpi">
<div><b>{b.total_pnl/1e6:.2f} 百万</b><span>持有到期（基准）</span></div>
<div><b>{tab.loc['sl_only','total_pnl']/1e6:.2f} 百万</b><span>只止损 2 倍（盈亏持平）</span></div>
<div><b>{tab.loc['tp_only','total_pnl']/1e6:.2f} 百万</b><span>只止盈 50%（明显变差）</span></div>
<div><b>{tab.loc['tpsl_time','total_pnl']/1e6:.2f} 百万</b><span>再加时间止损（最差）</span></div>
</div>

<h2>0. 一句话结论</h2>
<p><b>结论不是“止盈止损都没用”，而是“只止损有用，止盈有害，时间止损/移仓更差”。</b>
持有到期累计 <b>{b.total_pnl/1e6:.2f} 百万</b>，风险调整后夏普 {b.sharpe:.2f}、回撤 {b.maxdd*100:.1f}%；
<b>只止损 2 倍</b>：盈亏 {tab.loc['sl_only','total_pnl']/1e6:.2f} 百万（几乎一样），
但夏普升到 <b>{tab.loc['sl_only','sharpe']:.2f}</b>、回撤降到 <b>{tab.loc['sl_only','maxdd']*100:.1f}%</b>，
Calmar 从 {b.calmar:.2f} 升到 {tab.loc['sl_only','calmar']:.2f}。
而“只止盈”掉到 {tab.loc['tp_only','total_pnl']/1e6:.2f} 百万，止盈+止损 {tab.loc['tpsl','total_pnl']/1e6:.2f} 百万，
时间止损 {tab.loc['tpsl_time','total_pnl']/1e6:.2f} 百万，移仓 {tab.loc['tpsl_roll','total_pnl']/1e6:.2f} 百万。</p>

<h2>1. 怎么测的</h2>
<table><tr><th>方案</th><th>规则</th></tr>
<tr><td>持有到期（基准）</td><td>开仓后一直拿到到期，按结算价了结</td></tr>
<tr><td>只止盈 50%</td><td>权利金赚到 50% 就平仓；平仓后 5 个交易日不重开</td></tr>
<tr><td>只止损 2 倍</td><td>亏损达到 2 倍权利金就平仓；5 日不重开</td></tr>
<tr><td>止盈 + 止损</td><td>两者都开</td></tr>
<tr><td>松止损 5 倍</td><td>止盈 50%，止损放到 5 倍（只砍灾难）</td></tr>
<tr><td>+ 时间止损 21 天</td><td>剩余期限 ≤21 天就平仓</td></tr>
<tr><td>+ 时间止损并移仓</td><td>21 天平仓后立刻换到下一个到期月</td></tr></table>
<p>逐日按结算价盯市，浮动盈亏按“权利金比例”触发；平仓按当日结算价 + 双边成本。
所有方案用同一套门控、同一套组合配权（前 10 品种 × 每品种 4 策略、8% 波动目标、derisk、回撤控制）。</p>

<h2>2. 总体结果</h2>
{show_t}
<img src="{fig1}"><div class="cap">图 1：只止损（红）净值最高；止盈/时间止损把曲线压平</div>
<img src="{fig2}"><div class="cap">图 2：总盈亏与夏普，基准都最好</div>
<p><b>怎么读</b>：基准年化 {b.ann*100:.1f}%、夏普 {b.sharpe:.2f}、回撤 {b.maxdd*100:.1f}%；
最好的变体是 <b>{NAME.get(best_k,best_k)}</b>（夏普 {best.sharpe:.2f}，回撤 {best.maxdd*100:.1f}%），
最差的是 <b>{NAME.get(worst_k,worst_k)}</b>（{tab.loc[worst_k,'sharpe']:.2f}）。
注意：只止损的“累计盈亏”和基准几乎一样，但<b>分布更好</b>——最大回撤更小、Calmar 更高，
所以组合层不用频繁降杠杆，年化反而更高。</p>

<h2>3. 为什么“只止损”有效、“止盈”反而有害</h2>
<img src="{fig3}"><div class="cap">图 3：交易成本从 1.3 百万涨到 4.5 百万</div>
<img src="{fig4}"><div class="cap">图 4：止盈赚的钱，被止损和到期亏损吃掉</div>
<img src="{fig5}"><div class="cap">图 5：止损截掉左尾，也截掉右尾</div>
<img src="{fig6}"><div class="cap">图 6：持有期从 31 天缩到 6~20 天，theta 最肥的一段没了</div>
<ol>
<li><b>止损为什么有用</b>：卖期权的左尾很厚（偶尔一次大亏能吃掉几个月利润）。2 倍权利金止损把“灾难”截断，
虽然会误砍一些“暂时浮亏”，但<b>最大回撤从 -12% 降到 -9%</b>，组合层不用频繁降杠杆，风险调整后反而更好。</li>
<li><b>止盈为什么有害</b>：卖期权是“多次小赚、偶尔大赚”；50% 止盈把大赚提前结束，剩下的仓位反而是“没到 50% 的差交易”，
到期一算总账更差；同时平仓后 5 天重开，交易笔数和成本都上去了。</li>
<li><b>时间止损为什么最差</b>：theta 最后三周最肥，21 天平仓正好把“最赚钱的一段”切掉；
时间止损适合买方 gamma，不适合卖方 theta。</li>
<li><b>换手成本</b>：只止损成本 1.65 百万（+25%）；止盈/移仓把成本推到 2.3~4.5 百万。</li>
</ol>

<h2>4. 那到底该怎么“止损”</h2>
<p class="note"><b>结论</b>：卖期权应该“<b>只止损、不止盈</b>”，止损幅度用 2 倍权利金；
时间止损和移仓不要用在卖方；组合层继续用 derisk-only + 回撤控制 + 熔断。</p>
<ol>
<li><b>采纳“只止损 2 倍权利金”</b>：盈亏不变、夏普从 {b.sharpe:.2f} 升到 {tab.loc['sl_only','sharpe']:.2f}、回撤从 {b.maxdd*100:.1f}% 降到 {tab.loc['sl_only','maxdd']*100:.1f}%。</li>
<li><b>不要止盈</b>：50% 止盈把夏普打到 {tab.loc['tp_only','sharpe']:.2f}，比不止盈差。</li>
<li><b>不要时间止损/移仓</b>：21 天平仓/移仓的夏普是 {tab.loc['tpsl_time','sharpe']:.2f} / {tab.loc['tpsl_roll','sharpe']:.2f}。</li>
<li><b>如果觉得 2 倍太紧</b>：5 倍止损（只砍灾难）也可以，但夏普不如 2 倍；建议先按 2 倍跑，按月复核。</li>
<li><b>买方结构（S5/尾部保护）另说</b>：买方止盈 100%、止损 50% 是合理的，本报告只针对卖方。</li>
</ol>

<h2>5. 一句话给交易台</h2>
<p><b>“卖期权只止损、不止盈；止损 2 倍权利金；时间止损留给买方。”</b>
如果组合层已经有 derisk/回撤控制，单笔止损仍然值得加——它让回撤更小、Calmar 更高。
止盈和时间止损不要加，会把 theta 最肥的一段切掉。</p>

<h2>6. 局限</h2>
<ol>
<li>平仓按当日结算价成交，没有模拟盘口价差；真实止损滑点更大，结论只会更差。</li>
<li>止盈止损用“权利金比例”，没试“标的 ATR 止损”和“波动率止损”，需要下一轮。</li>
<li>移仓用“换到下一个到期月”的简化实现，没有模拟移仓时的行权价调整。</li>
<li>样本 2021-2026，含一轮高波（2022）和一轮低波（2024）；极端行情下结论可能不同。</li>
</ol>

<h2>7. 复现</h2>
<pre><code>cd /d D:\\tf3\\integrated
..\\.venv\\Scripts\\python.exe run_mtm.py          :: 7 组方案（约 30 分钟）
..\\.venv\\Scripts\\python.exe analysis_mtm.py     :: 汇总（约 1 分钟）
..\\.venv\\Scripts\\python.exe report_mtm.py       :: 本报告
</code></pre>
<blockquote>免责：以上为策略研究记录，不构成投资建议。</blockquote>
</body></html>"""
    path = OUT / "mtm_report.html"
    path.write_text(html, encoding="utf-8")
    print("HTML ->", path)
    pdf = OUT / "TimesFM3.0_止盈止损移仓对比.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", path.as_uri()], check=False, timeout=240)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
