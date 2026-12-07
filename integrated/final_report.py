"""综合策略报告：品种库 + 策略库 + TimesFM + 推荐系统 + 回测效果。

    python final_report.py
"""
from __future__ import annotations

import base64
import io
import pickle
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import backtest as B

import data

OUT = data.OUT
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EQ = 10_000_000.0

NAVY, RED, GREEN, AMBER, GREY, BLUE = "#1f3a5f", "#c0392b", "#1e8449", "#b9770e", "#7f8c8d", "#2874a6"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.22

CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.68; color:#1a202c; }
h1 { font-size: 21pt; border-bottom: 3px solid #1f3a5f; padding-bottom: 8px; }
h2 { font-size: 14.5pt; margin-top: 26px; color:#1f3a5f; border-left: 5px solid #1f3a5f; padding-left: 8px; }
h3 { font-size: 11.5pt; margin-top: 18px; color:#2d3748; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 10px 0 14px; }
th, td { border: 1px solid #cbd5e0; padding: 4px 6px; }
th { background: #edf2f7; text-align: center; }
td { text-align: right; }
td:first-child, th:first-child { text-align: left; }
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
.step { display:flex; gap:10px; margin:8px 0; }
.step b { flex:0 0 26px; color:#1f3a5f; }
"""


def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tbl(df, pct=(), intc=()):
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
                elif c in intc:
                    cells.append(f"{v:,.0f}")
                else:
                    cells.append(f"{v:.2f}")
            else:
                cells.append(str(v))
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(out) + "</table>"


def main() -> None:
    F = pickle.load(open(OUT / "final_system.pkl", "rb"))
    FA = pickle.load(open(OUT / "final_analysis.pkl", "rb"))
    VA = pickle.load(open(OUT / "variants_analysis.pkl", "rb"))
    AN = pickle.load(open(OUT / "analysis.pkl", "rb"))
    GA = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    C = pd.read_parquet(data.DB / "tables" / "catalog.parquet")

    base = F["res"]["base"]
    r = base["r"]
    m = base["m"]
    start = "2022-01-03"
    x = r["pnl"].loc[start:]
    yr = x.groupby(x.index.year).sum() / EQ

    # ---------------- 图1 品种库
    ex = C.groupby("exchange").agg(n=("prod", "size"), fut=("fut_days", "count"),
                                   opt=("opt_days", "count"))
    fig, ax = plt.subplots(figsize=(7.8, 3.0))
    idx = ex.index.tolist()
    xx = np.arange(len(idx))
    ax.bar(xx - .2, ex["fut"], .38, color=NAVY, label="期货（逐合约）")
    ax.bar(xx + .2, ex["opt"], .38, color=AMBER, label="期权（全链）")
    ax.set_xticks(xx, idx)
    ax.set_ylabel("品种数")
    ax.set_title("图 1  品种库：83 个期货 + 52 个期权（44 个两者都有）", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig1 = b64(fig)

    # ---------------- 图2 策略族贡献
    aa = FA["attr_a"] / 1e4
    lab = {"short_vol": "卖波动", "long_vol": "买波动", "calendar": "日历/期限", "direction": "方向性"}
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.bar([lab.get(i, i) for i in aa.index], aa.values,
           color=[GREEN if v > 0 else RED for v in aa.values])
    for i, v in enumerate(aa.values):
        ax.text(i, v + (8 if v >= 0 else -16), f"{v:,.0f} 万", ha="center", fontsize=8)
    ax.set_ylabel("累计盈亏（万元）")
    ax.set_title("图 2  策略库的四大族：钱主要是“卖波动”赚的", fontsize=10.5, loc="left")
    fig2 = b64(fig)

    # ---------------- 图3 品种×策略族
    pa = FA["pa"].copy()
    keep = pa.abs().sum(axis=1).sort_values(ascending=False).head(14).index
    pa = pa.loc[keep]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    vmax = np.abs(pa.values).max()
    im = ax.imshow(pa.values / 1e4, aspect="auto", cmap="RdYlGn", vmin=-vmax / 1e4, vmax=vmax / 1e4)
    ax.set_xticks(range(len(pa.columns)), [lab.get(c, c) for c in pa.columns], rotation=0, fontsize=8)
    ax.set_yticks(range(len(pa.index)), pa.index, fontsize=8)
    for i in range(len(pa.index)):
        for j in range(len(pa.columns)):
            v = pa.values[i, j] / 1e4
            if abs(v) > vmax / 1e4 * .08:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("图 3  品种 × 策略族（万元）：不同品种适合的“武器”不一样", fontsize=10.5, loc="left")
    fig.colorbar(im, ax=ax, fraction=.02, pad=.01)
    fig3 = b64(fig)

    # ---------------- 图4 预测精度
    acc = AN["acc"]
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    fwd = rvw.iloc[::-1].rolling(20, min_periods=10).mean().iloc[::-1].shift(-1)
    pairs = []
    for p in fcw.columns:
        j = pd.concat([fcw[p].rename("hat"), fwd[p].rename("real")], axis=1, sort=True).dropna()
        pairs.append(j.assign(prod=p))
    pr = pd.concat(pairs)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))
    ax = axs[0]
    ax.scatter(pr["real"], pr["hat"], s=4, alpha=.25, color=NAVY)
    lim = [0, min(120, pr["real"].quantile(.995))]
    ax.plot(lim, lim, color=RED, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("未来 20 日实际 RV20（%）"); ax.set_ylabel("预测（%）")
    ax.set_title("预测 vs 实际", fontsize=9.5, loc="left")
    ax = axs[1]
    gain = (acc["gain"] * 100).sort_values()
    ax.barh(gain.index, gain.values, color=BLUE)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("MAE 相对“照抄当前”改善 %")
    ax.set_title("各品种预测增益", fontsize=9.5, loc="left")
    fig4 = b64(fig)

    # ---------------- 图5 8 项
    t = VA["tab"]
    ordv = ["预测门控（基线）", "① 软门控", "② 熔断", "③ 扩散门控",
            "④ h=40 预测", "⑤ 预测变化信号", "⑦ 集成预测", "⑨ 组合（熔断+扩散）"]
    tt = t.loc[ordv]
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.barh(range(len(tt)), tt["port_sharpe"] - t.loc["预测门控（基线）", "port_sharpe"],
            color=[GREY] + [GREEN if v > .05 else (AMBER if v > 0 else RED)
                            for v in (tt["port_sharpe"] - t.loc["预测门控（基线）", "port_sharpe"])[1:]])
    ax.set_yticks(range(len(tt)), tt.index)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Δ 全库夏普（相对预测门控基线）")
    ax.set_title("图 5  8 项改进：② 熔断、⑤ 变化信号最有效", fontsize=10.5, loc="left")
    fig5 = b64(fig)

    # ---------------- 图6 净值+回撤
    fig, axs = plt.subplots(2, 1, figsize=(9.2, 4.6), sharex=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1]))
    ax = axs[0]
    ax.plot(x.index, x.cumsum() / 1e6, color=NAVY, lw=1.6)
    ax.set_ylabel("累计盈亏（百万元）")
    ax.set_title("图 6  推荐系统：净值与回撤（2022-01 ~ 2026-10）", fontsize=10.5, loc="left")
    ax = axs[1]
    eq = x.cumsum(); dd = eq - eq.cummax()
    ax.fill_between(dd.index, dd / 1e6, 0, color=RED, alpha=.3)
    ax.plot(dd.index, dd / 1e6, color=RED, lw=1)
    ax.set_ylabel("回撤（百万元）")
    fig6 = b64(fig)

    # ---------------- 图7 分年
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    yrs = list(yr.index)
    vals = [yr[y] * 100 for y in yrs]
    ax.bar([str(y) for y in yrs], vals, color=[GREEN if v > 0 else RED for v in vals])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("年度收益 %")
    ax.set_title("图 7  分年收益：五年全部为正", fontsize=10.5, loc="left")
    fig7 = b64(fig)

    # ---------------- 图8 系统流程图
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    boxes = [
        (0.3, 2.8, "① 数据层\n91品种/52期权\nIV·RV·OI·期限"),
        (2.1, 2.8, "② 预测层\nTimesFM h=20\n未来1月RV"),
        (3.9, 2.8, "③ 信号层\nVRP=IV−预测RV\n分位/斜率/偏斜"),
        (5.7, 2.8, "④ 选品\n前10品种\n流动性过滤"),
        (7.5, 2.8, "⑤ 选策略\n每品种前4\n卖/买/日历"),
        (7.5, 1.4, "⑥ 配权\n1/σ + 8%波动\n上限3×"),
        (5.7, 1.4, "⑦ 风控\n熔断/derisk\n回撤控制"),
        (3.9, 1.4, "⑧ 执行\n周度调仓\n结算价成交"),
        (2.1, 1.4, "⑨ 监控\nVRP/滑点\n预测偏差"),
        (0.3, 1.4, "⑩ 复盘\n归因/滚动\n样本外验证"),
    ]
    for (x0, y0, txt) in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x0, y0), 1.55, .95,
                     boxstyle="round,pad=0.03", fc="#f7fafc", ec=NAVY, lw=1))
        ax.text(x0 + .77, y0 + .48, txt, ha="center", va="center", fontsize=7.2)
    for x0 in (1.85, 3.65, 5.45):
        ax.annotate("", xy=(x0 + .25, 3.27), xytext=(x0, 3.27),
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1))
    ax.annotate("", xy=(8.27, 2.35), xytext=(8.27, 2.75),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1))
    for x0 in (7.45, 5.65, 3.85, 2.05):
        ax.annotate("", xy=(x0, 1.87), xytext=(x0 + .25, 1.87),
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1))
    ax.set_title("图 8  推荐系统：从数据到复盘的 10 个环节", fontsize=10.5, loc="left")
    fig8 = b64(fig)

    # ---------------- 图9 敏感性
    sens = FA["sens"]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.8))
    for ax, p, ttl in zip(axs, ["K", "n_s"], ["品种数 K", "每品种策略数"]):
        g = sens[sens.param == p]
        ax.plot(g.value, g.sharpe, "o-", color=NAVY, lw=1.4)
        ax.set_title(ttl, fontsize=9.5); ax.set_xlabel("参数"); ax.set_ylabel("夏普")
    fig9 = b64(fig)

    # ---------------- 图10 门控A/B
    gn = GA["port_tab"]; gaff = GA["aff_tab"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    xx = np.arange(2)
    ax.bar(xx - .2, [gn.loc["now", "sharpe"], gaff.loc["now", "sharpe"]], .38,
           color=GREY, label="当期 RV 门控")
    ax.bar(xx + .2, [gn.loc["fc", "sharpe"], gaff.loc["fc", "sharpe"]], .38,
           color=NAVY, label="预测 RV 门控")
    ax.set_xticks(xx, ["全库组合", "核心4策略"])
    ax.set_ylabel("夏普")
    ax.set_title("图 10  预测门控本身：全库打平、核心 4 策略变好", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig10 = b64(fig)

    # ---------------- 表
    kpi = dict(ann=m["ann"], vol=m["vol"], sharpe=m["sharpe"],
               dd=m["maxdd"], calmar=m["calmar"], win=m["win"])
    mt = pd.DataFrame([dict(指标="年化收益", 值=f"{kpi['ann']*100:.1f}%"),
                       dict(指标="年化波动", 值=f"{kpi['vol']*100:.1f}%"),
                       dict(指标="夏普", 值=f"{kpi['sharpe']:.2f}"),
                       dict(指标="最大回撤", 值=f"{kpi['dd']*100:.1f}%"),
                       dict(指标="Calmar", 值=f"{kpi['calmar']:.2f}"),
                       dict(指标="日胜率", 值=f"{kpi['win']*100:.1f}%"),
                       dict(指标="样本", 值="2022-01 ~ 2026-10（1177 天）")])
    ytab = pd.DataFrame({"年份": [str(y) for y in yrs],
                         "收益": [yr[y] for y in yrs]})
    ytab_html = ("<table><tr><th>年份</th><th>收益</th></tr>"
                 + "".join(f"<tr><td>{r['年份']}</td><td>{r['收益']*100:.1f}%</td></tr>"
                           for _, r in ytab.iterrows()) + "</table>")
    one = t[["port_ann", "port_sharpe", "port_maxdd", "port_calmar"]].copy()
    one = one.loc[ordv]
    one["方案"] = one.index
    one = one[["方案", "port_ann", "port_sharpe", "port_maxdd", "port_calmar"]]
    one.columns = ["方案", "年化", "夏普", "最大回撤", "Calmar"]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>TimesFM 3.0 期权多策略综合策略报告</title><style>{CSS}</style></head><body>

<h1>TimesFM 3.0 期权多策略：综合策略报告</h1>
<blockquote>
<span class="tag">综合版</span> 品种库 91 个（83 期货 / 52 期权）· 策略库 18 品种 × 28 策略（442 条）·
TimesFM 3.0 周频波动率预测 · 1000 万账户 · 2022-01 ~ 2026-10
</blockquote>

<div class="kpi">
<div><b>{kpi['ann']*100:.1f}%</b><span>推荐系统年化</span></div>
<div><b>{kpi['sharpe']:.2f}</b><span>夏普</span></div>
<div><b>{kpi['dd']*100:.1f}%</b><span>最大回撤</span></div>
<div><b>{kpi['calmar']:.2f}</b><span>Calmar</span></div>
</div>

<h2>0. 一页看懂</h2>
<ol>
<li><b>品种库是“弹药库”</b>：91 个品种、83 个有逐合约期货、52 个有期权全链；
不是每个都做，按流动性和“期权贵不贵”筛出前 10 个。</li>
<li><b>策略库是“武器库”</b>：28 个期权结构，分成卖波动/买波动/日历/方向性四族；
不是每个品种都上 28 个，每品种只挑 4 个最适合当下状态的。</li>
<li><b>TimesFM 是“天气预报”</b>：预测未来一个月波动，主要价值在
<b>选品（VRP 排序）</b>、<b>买波动择时</b>、<b>熔断/降杠杆</b>；不适合直接当卖波动的 0/1 开关。</li>
<li><b>推荐系统 = 品种筛选 + 策略筛选 + 1/σ 配权 + 8% 波动目标 + 熔断 + 回撤控制</b>；
回测年化 <b>{kpi['ann']*100:.1f}%</b>、夏普 <b>{kpi['sharpe']:.2f}</b>、回撤 <b>{kpi['dd']*100:.1f}%</b>。</li>
<li><b>可落地的改进</b>：② 熔断、③ 扩散（直接采纳）；⑤ 变化信号只做风控触发器、⑦ 集成只用于核心仓；
阈值调参、早期样本外推都被证伪。</li>
</ol>

<h2>1. 品种库：91 个品种，怎么分层、怎么选</h2>
<p>品种库来自本地数据库（`D:\\tf3\\db`），全部日频、含结算价/成交量/持仓量/IV/delta：</p>
<table>
<tr><th>类别</th><th>数量</th><th>说明</th></tr>
<tr><td>品种总数</td><td>{len(C)}</td><td>期货 + 期权 + 仅有主连的品种</td></tr>
<tr><td>期货（逐合约）</td><td>{int(C.fut_days.notna().sum())}</td><td>2018+；中金所 2010+，含 OI/成交量</td></tr>
<tr><td>期权（全链）</td><td>{int(C.opt_days.notna().sum())}</td><td>2017-04+；52 个品种、含 IV/delta/OI</td></tr>
<tr><td>两者都有</td><td>{int((C.fut_days.notna() & C.opt_days.notna()).sum())}</td><td>可用“期货+期权”组合策略</td></tr>
</table>
<img src="{fig1}"><div class="cap">图 1：按交易所的品种覆盖（郑商所/上期所期权最全，大商所暂无期权）</div>
<p><b>怎么选（每天/每周）</b>：</p>
<ol>
<li><b>流动性硬门槛</b>：近月期权日成交 &gt; 1000 手、持仓 &gt; 5000 手，买卖价差 ≤ 4 个 tick；不满足直接不做。</li>
<li><b>数据完整</b>：IV、delta、标的价、持仓量四项齐全（缺一项就无法定价/配权）。</li>
<li><b>预测 VRP 排序</b>：<code>IV − 预测RV</code> 越高越优先（卖得贵），同时看近 63 日品种表现，取前 10。</li>
<li><b>分散约束</b>：单品种权重 ≤ 30%，同板块（贵金属/有色/黑色/能化/农产）不超过 3 个。</li>
</ol>

<h2>2. 策略库：28 个结构，四大族</h2>
<p>策略库是 qiquan 的 18 品种 × 28 策略（442 条日损益），按“赚什么钱”分四族：</p>
<table>
<tr><th>族</th><th>数量</th><th>代表策略</th><th>赚什么钱</th></tr>
<tr><td>卖波动</td><td>14</td><td>S1 卖跨式、S2 卖宽跨、S3 铁鹰、S4 卖 put、S12 铁蝶、S18 短期限宽跨</td><td>IV − RV 的溢价（收租）</td></tr>
<tr><td>买波动</td><td>7</td><td>S5 买跨式、S9/S19/S20 比率、S10/S17 尾部</td><td>实际波动 &gt; 付掉的时间价值</td></tr>
<tr><td>日历/期限</td><td>3</td><td>S7/S8 日历、S22 对角</td><td>期限结构斜率回归</td></tr>
<tr><td>方向性</td><td>4</td><td>S6/S13 垂直、S16 合成、I3 日内趋势</td><td>标的趋势（用期权表达）</td></tr>
</table>
<img src="{fig2}"><div class="cap">图 2：推荐系统里，卖波动贡献 +661 万，日历/买波动小幅负贡献</div>
<p><b>库的用法不是“全买”</b>：全库等权年化只有 6.7%、夏普 1.08；
真正赚钱的是“按状态挑 4 个/品种”，再按风险预算配权。</p>

<h2>3. 品种库 × 策略库：怎么配合</h2>
<p>同一个策略放到不同品种上，效果差别很大。图 3 是推荐系统里“品种 × 策略族”的盈亏：</p>
<img src="{fig3}"><div class="cap">图 3：CU/MO/RB/ZN 贡献最大；不是所有品种都适合卖波动</div>
<p><b>配合原则</b>：</p>
<ol>
<li><b>卖波动</b>放在 IV 长期偏贵、流动性好的品种（CU/MO/IO/AU/AG/RB）；</li>
<li><b>买波动</b>只在“预测 RV &gt; IV”时做，且仓位小（卫星仓）；</li>
<li><b>日历/对角</b>只在期限结构明显时做（近月-次月斜率分位 &gt; 80% 或 &lt; 20%）；</li>
<li><b>方向性</b>用 20 日趋势分位过滤，不占主要风险预算。</li>
</ol>

<h2>4. TimesFM 3.0 到底值多少</h2>
<h3>4.1 预测能力：比“照抄当前”好 5.9%</h3>
<img src="{fig4}"><div class="cap">图 4：左=预测 vs 未来 20 日实际；右=各品种 MAE 改善（0.5%~10%）</div>
<p>MAE 从 {AN['acc'].mae_last.mean():.2f} 降到 {AN['acc'].mae.mean():.2f}（-{(1-AN['acc'].mae.mean()/AN['acc'].mae_last.mean())*100:.1f}%），
相关性 {AN['acc']["corr"].mean():.3f}（照抄 {AN['acc']["corr_last"].mean():.3f}）。<b>结论：更好的指数平滑，没有独家信息</b>。</p>

<h3>4.2 用对地方：三处有效</h3>
<ol>
<li><b>选品</b>：用“IV − 预测RV”排序，比“IV − 当前RV”多 0.1~0.2 的横截面 IC；</li>
<li><b>买波动择时</b>：S5 买跨式从 4.6 万提到 18.0 万（×3.9），预测提前卡位有效；</li>
<li><b>熔断/降杠杆</b>：预测波动进入过去一年前 10% 时减仓，全库夏普 +0.33、回撤 -0.8pp。</li>
</ol>

<h3>4.3 用错地方：两处无效</h3>
<ol>
<li><b>直接当卖波动的 0/1 开关</b>：全库夏普只 +0.02，核心 4 策略虽好但总收益 -8.5 万；
因为 IV 长期高于 RV，77% 的时间本来就该卖，预测偏保守反而少做。</li>
<li><b>阈值调参 + 早期外推</b>：2021-2023 调阈值前段变好，2024-2026 立刻失效；
2018-2021 样本上预测门控夏普 0.99 vs 当期 1.56，明确证伪。</li>
</ol>

<h2>5. 最推荐的交易系统（一步一步）</h2>
<img src="{fig8}"><div class="cap">图 8：从数据到复盘的 10 个环节</div>
<div class="step"><b>①</b><div><b>数据</b>：每晚更新数据库（期货 OHLC/OI、期权链/IV/delta），保证 T 日收盘后可用。</div></div>
<div class="step"><b>②</b><div><b>预测</b>：每周五收盘后，对候选品种用 TimesFM 预测未来 20 日 RV（256 日上下文），写入信号表。</div></div>
<div class="step"><b>③</b><div><b>信号</b>：算 <code>VRP̂ = IV − RV̂</code>、IV 分位、偏斜分位、期限斜率、20 日趋势；
同时算 <code>预测RV/当前RV</code>（变化信号）和 <code>预测RV/一年中位数</code>（熔断信号）。</div></div>
<div class="step"><b>④</b><div><b>选品</b>：`0.5×z(VRP̂) + 1.0×z(近63日品种Sharpe)`，过流动性门槛，取前 10。</div></div>
<div class="step"><b>⑤</b><div><b>选策略</b>：每品种按 `0.5×z(近126日Sharpe) + 0.2×z(活跃度)` 取前 4；
卖波动族在“预测RV/IV ≤ 1.05”时优先，买波动族在“≥0.95”时优先。</div></div>
<div class="step"><b>⑥</b><div><b>配权</b>：品种内 1/σ，品种间 1/σ 并按分数倾斜；单品种 ≤30%；
目标年化波动 8%，杠杆上限 3×（平均 1.95×）。</div></div>
<div class="step"><b>⑦</b><div><b>风控（三层）</b>：<br>
· 熔断：预测 RV 进过去一年前 10% → 卖波动仓位 ×1/3；<br>
· derisk：加权“预测RV/一年中位数” &gt;1.15 降 40%、&gt;1.30 降 65%；<br>
· 回撤：净值回撤 &gt;8% 降 40%、&gt;12% 降 60%。</div></div>
<div class="step"><b>⑧</b><div><b>执行</b>：每周五收盘定权，下一交易日按结算价/开盘价成交；单笔滑点按 moneyness 取 1/2/4 tick，手续费 2~15 元/手。</div></div>
<div class="step"><b>⑨</b><div><b>监控</b>：每周看四个数——组合 VRP、单品种 IV 分位、预测 vs 实际偏差、每单位 vega 实际滑点。</div></div>
<div class="step"><b>⑩</b><div><b>复盘</b>：每月做归因（品种/策略族）、滚动 126 日夏普；每季度做一次样本外验证，连续两段失效则降杠杆或停用。</div></div>

<h2>6. 回测效果</h2>
<table>
<tr><th>指标</th><th>值</th></tr>
{''.join(f"<tr><td>{r['指标']}</td><td>{r['值']}</td></tr>" for _, r in mt.iterrows())}
</table>
<img src="{fig6}"><div class="cap">图 6：净值稳步上行，最大回撤 -5.6%</div>
<img src="{fig7}"><div class="cap">图 7：2022~2026 每年都为正</div>
<h3>分年</h3>
{ytab_html}
<h3>敏感性</h3>
<p>品种数 K 在 6~12、每品种策略数 2~4 之间，夏普 <b>{FA['sens'].sharpe.min():.2f}~{FA['sens'].sharpe.max():.2f}</b>，
年化 {FA['sens'].ann.min()*100:.1f}%~{FA['sens'].ann.max()*100:.1f}%。基准参数（K=10、4 个/品种）落在中间，
不是“挑出来最好”的那个。</p>
<img src="{fig9}"><div class="cap">图 9：参数敏感性（左=品种数，右=每品种策略数）</div>

<h3>8 项改进的结论</h3>
<img src="{fig5}"><div class="cap">图 5：② 熔断、⑤ 变化信号最有效；① 软门控、⑦ 集成只适合局部</div>
{one.pipe(tbl, pct=("年化","最大回撤"))}
<p><b>采纳</b>：② 熔断（进组合）、③ 扩散（可选增收）、⑤ 变化信号（只做风控触发器）、⑦ 集成（只用于核心仓）；
<b>不采纳</b>：⑥ 阈值调参、⑧ 早期外推；<b>备选</b>：① 软门控、④ h=40。</p>

<h2>7. 预测门控本身的效果（供对照）</h2>
<img src="{fig10}"><div class="cap">图 10：全库打平（2.47→2.50），核心 4 策略 1.31→1.57</div>
<p>这说明：<b>预测门控不是没用，而是只对“买波动/核心仓”有用</b>；全库层的价值要靠熔断和配权来释放。</p>

<h2>8. 实盘落地清单</h2>
<ol>
<li>用<b>真实报价</b>重算一遍期权链（现在是结算价+拟合 IV），确认每期毛收益仍 &gt; 成本；</li>
<li>实测 3 个品种、各 10 次开平的<b>真实滑点</b>，把回测成本从 1 tick 调到真实值；</li>
<li>确认<b>保证金</b>：同时持仓 25~40 个策略、3× 杠杆约需 6 成保证金，按交易所组合优惠重算；</li>
<li>加<b>尾部保护</b>（远端虚值 put）或硬止损，卖波动不能裸奔；</li>
<li>设<b>熔断开关</b>：组合 VRP 转负、或预测 RV 分位 &gt;90% 连续 2 周，降杠杆 50%；</li>
<li>小资金跑 <b>1~2 个月</b>，对比“无脑全卖”基准，确认择时与配权确实加分；</li>
<li>每季度做一次<b>滚动前推</b>，样本外连续两段失效就停用。</li>
</ol>

<h2>9. 风险与局限</h2>
<ol>
<li><b>卖波动负偏</b>：平时小赚、极端大亏；回测是逐日结算，看不到单日跳空/保证金追缴。</li>
<li><b>成本偏乐观</b>：商品期权深度虚值真实价差可能吃掉 1~2 个波动率点。</li>
<li><b>策略库有拟合</b>：28 个策略本身是研究产物，含幸存者偏差；实盘按 6~8 折预期。</li>
<li><b>预测只在 2021+ 有效</b>：2018-2021 样本上证伪，不能假设长期稳定。</li>
<li><b>容量</b>：3× 杠杆经常触顶；资金量再大要按品种容量分批。</li>
</ol>

<h2>10. 附录：文件与复现</h2>
<pre><code>cd /d D:\\tf3\\integrated
..\\.venv\\Scripts\\python.exe forecast.py          :: 周频 RV 预测
..\\.venv\\Scripts\\python.exe variants.py --variant v2_circuit  :: 熔断版策略库
..\\.venv\\Scripts\\python.exe final_system.py      :: 推荐系统组合回测
..\\.venv\\Scripts\\python.exe final_analysis.py    :: 归因/敏感性
..\\.venv\\Scripts\\python.exe final_report.py      :: 本报告
</code></pre>
<p>数据表：`D:\\tf3\\db\\tables\\`；策略库：`D:\\qiquan\\...\\multi18_results.pkl`；
预测缓存：`out/fc.parquet`；本报告：`TimesFM3.0_综合策略报告.pdf`。</p>

<blockquote>免责：以上为模型与策略研究记录，不构成投资建议。历史回测不代表未来表现。</blockquote>
</body></html>"""

    path = OUT / "final_report.html"
    path.write_text(html, encoding="utf-8")
    print("HTML ->", path)
    pdf = OUT / "TimesFM3.0_综合策略报告.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", path.as_uri()],
                   check=False, timeout=240)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
