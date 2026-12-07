"""8 项改进的逐项报告（大白话版）。

    python variants_report.py
"""
from __future__ import annotations

import base64
import io
import pickle
import subprocess

import matplotlib
matplotlib.use("Agg")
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
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.7; color:#1a202c; }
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
.v { display:inline-block; padding:1px 8px; border-radius:10px; color:#fff; font-size:8.6pt; }
.ok { background:#1e8449; } .mid { background:#b9770e; } .no { background:#c0392b; }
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
    A = pickle.load(open(OUT / "variants_analysis.pkl", "rb"))
    GA = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    caps = GA["caps"]
    tab = A["tab"]
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    rvl = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)

    base = tab.loc["预测门控（基线）"]
    now = tab.loc["当期门控"]
    start = "2021-02-01"
    AFF = ["S1", "S5", "S12", "S18"]

    def book(D):
        D = D.loc[start:]
        R = D.div(caps[[c for c in D.columns if c in caps.index]], axis=1).fillna(0)
        ac = [c for c in D.columns if c.split("|")[1] in AFF]
        Wa = pd.DataFrame(1 / len(ac), index=R.index, columns=ac)
        ea = B.run(D, R, Wa, target_vol=0.08, derisk=False, dd_control=False)
        W = B.build_weights(R, D, st, fcl, K=10, n_s=4, use_fc=True, w_v=0.5,
                            w_s=1.0, w_sv=0.0, w_ss=0.5, w_act=0.2)
        ep = B.run(D, R, W, target_vol=0.08, derisk=True, dd_control=True, rvp=rvl)
        return ea["pnl"], ep["pnl"]

    series = {}
    for name, f in [("预测门控（基线）", "gated_fc.pkl"),
                    ("② 熔断", "var_v2_circuit.pkl"),
                    ("③ 扩散门控", "var_v3_extend.pkl"),
                    ("⑤ 预测变化信号", "var_v5_change.pkl"),
                    ("⑦ 集成预测", "var_v7_ens.pkl"),
                    ("⑨ 组合（熔断+扩散）", "var_v9_combo.pkl")]:
        D = pickle.load(open(OUT / f, "rb"))["daily"]
        D = D[[c for c in D.columns if c in caps.index]]
        series[name] = book(D)
        print("book", name, flush=True)

    # ---------------- 图1/2 条形
    order = ["当期门控", "预测门控（基线）", "① 软门控", "② 熔断", "③ 扩散门控",
             "④ h=40 预测", "⑤ 预测变化信号", "⑦ 集成预测", "⑨ 组合（熔断+扩散）"]
    t = tab.loc[order]
    colors = [GREY, NAVY] + [BLUE] * (len(order) - 2)
    colors[3] = GREEN
    colors[5] = AMBER
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.barh(range(len(t)), t["port_sharpe"], color=colors)
    ax.set_yticks(range(len(t)), t.index)
    ax.invert_yaxis()
    ax.axvline(base["port_sharpe"], color=RED, ls="--", lw=1, label=f"基线 {base['port_sharpe']:.2f}")
    for i, v in enumerate(t["port_sharpe"]):
        ax.text(v + .02, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("全库组合夏普（同一配权）")
    ax.set_title("图 1  每一项改进对全库夏普的影响", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig1 = b64(fig)

    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.barh(range(len(t)), t["aff_sharpe"], color=colors)
    ax.set_yticks(range(len(t)), t.index)
    ax.invert_yaxis()
    ax.axvline(base["aff_sharpe"], color=RED, ls="--", lw=1, label=f"基线 {base['aff_sharpe']:.2f}")
    for i, v in enumerate(t["aff_sharpe"]):
        ax.text(v + .02, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("4 个受影响策略的夏普（等权）")
    ax.set_title("图 2  每一项改进对「卖/买波动核心策略」的影响", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig2 = b64(fig)

    # ---------------- 图3 四象限
    d_aff = t["aff_sharpe"] - base["aff_sharpe"]
    d_port = t["port_sharpe"] - base["port_sharpe"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.axhline(0, color="k", lw=.8); ax.axvline(0, color="k", lw=.8)
    ax.scatter(d_aff, d_port, s=46, color=NAVY)
    for j, k in enumerate(d_aff.index):
        ax.annotate(k.split(" ")[0], (d_aff[k], d_port[k]), fontsize=8,
                    xytext=(4, 4 + 7 * (j % 3)), textcoords="offset points")
    ax.set_xlabel("Δ 核心策略夏普")
    ax.set_ylabel("Δ 全库夏普")
    ax.set_title("图 3  两个层面是否同向", fontsize=10.5, loc="left")
    fig3 = b64(fig)

    # ---------------- 图4 核心策略净值
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    for name, c in [("预测门控（基线）", GREY), ("② 熔断", GREEN),
                    ("③ 扩散门控", BLUE), ("⑤ 预测变化信号", AMBER),
                    ("⑦ 集成预测", NAVY)]:
        p = series[name][0]
        ax.plot(p.index, p.cumsum() / 1e6, color=c, lw=1.3, label=name)
    ax.set_title("图 4  4 个核心策略（S1/S5/S12/S18）等权组合", fontsize=10.5, loc="left")
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_ylabel("累计盈亏（百万元）")
    fig4 = b64(fig)

    # ---------------- 图5 全库净值
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    for name, c in [("预测门控（基线）", GREY), ("② 熔断", GREEN),
                    ("⑤ 预测变化信号", AMBER), ("⑨ 组合（熔断+扩散）", BLUE)]:
        p = series[name][1]
        ax.plot(p.index, p.cumsum() / 1e6, color=c, lw=1.3, label=name)
    ax.set_title("图 5  全库组合（同一配权）", fontsize=10.5, loc="left")
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_ylabel("累计盈亏（百万元）")
    fig5 = b64(fig)

    # ---------------- 图6 V8
    v8 = A["v8"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    names = ["当期门控", "预测门控"]
    sh = [v8[k]["aff"]["sharpe"] for k in names]
    an = [v8[k]["aff"]["ann"] * 100 for k in names]
    x = np.arange(2)
    ax.bar(x - .18, sh, .34, color=[GREY, RED], label="夏普")
    ax2 = ax.twinx()
    ax2.bar(x + .18, an, .34, color=[GREY, RED], alpha=.45, label="年化%")
    ax.set_xticks(x, names)
    ax.set_ylabel("夏普")
    ax2.set_ylabel("年化 %")
    for i, v in enumerate(sh):
        ax.text(i - .18, v + .03, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_title("图 6  扩到 2018-2021：预测门控反而更差（SR/CF/TA/MA）", fontsize=10.5, loc="left")
    fig6 = b64(fig)

    # ---------------- 图7 校准
    calib = A["calib"]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    x = np.arange(len(calib))
    ax.plot(x, calib["前段夏普"], "o-", color=NAVY, label="2021-2023（调参段）")
    ax.plot(x, calib["后段夏普"], "s-", color=RED, label="2024-2026（验证段）")
    ax.set_xticks(x, [i.replace("shift=", "") for i in calib.index])
    ax.set_ylabel("核心策略夏普")
    ax.set_title("图 7  阈值校准：前段变好、后段变差", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig7 = b64(fig)

    # ---------------- 总表
    show = t[["累计盈亏", "aff_sharpe", "aff_maxdd", "port_sharpe", "port_maxdd", "port_calmar"]].copy()
    show.columns = ["累计盈亏（万）", "核心夏普", "核心回撤", "全库夏普", "全库回撤", "全库 Calmar"]
    show = show.reset_index().rename(columns={"index": "方案"})
    show_t = tbl(show, pct=("核心回撤", "全库回撤"))

    def row(name):
        return t.loc[name]

    # ---------------- 文本用数字
    n, b = now, base
    v1, v2, v3, v4, v5, v7, v9 = (row(x) for x in
        ["① 软门控", "② 熔断", "③ 扩散门控", "④ h=40 预测",
         "⑤ 预测变化信号", "⑦ 集成预测", "⑨ 组合（熔断+扩散）"])
    cal = A["calib"]
    v8n, v8f = A["v8"]["当期门控"], A["v8"]["预测门控"]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>8 项改进逐项回测：大白话报告</title><style>{CSS}</style></head><body>

<h1>8 项改进，逐项回测</h1>
<blockquote>
<span class="tag">逐项 A/B</span> 18 品种 × 28 策略 · 2021-02 ~ 2026-10 ·
每个版本只改一处，其余完全一样 · 基准 =「预测门控」版（全库夏普 {b.port_sharpe:.2f}）
</blockquote>

<div class="kpi">
<div><b>{b.port_sharpe:.2f} → {max(t['port_sharpe']):.2f}</b><span>全库夏普（最好的一项）</span></div>
<div><b>{b.aff_sharpe:.2f} → {max(t['aff_sharpe']):.2f}</b><span>核心策略夏普（最好的一项）</span></div>
<div><b>{b.port_maxdd*100:.1f}% → {t['port_maxdd'].max()*100:.1f}%</b><span>全库最大回撤（最好的一项）</span></div>
<div><b>3 / 8</b><span>值得采纳的项（②③，另 ⑤ 可作风控）</span></div>
</div>

<h2>0. 先看结论：8 项里哪些有用</h2>
<table>
<tr><th>#</th><th>改进</th><th>一句话结论</th><th>判决</th></tr>
<tr><td>①</td><td>软门控（改仓位）</td><td>全库略好（夏普 +{v1.port_sharpe-b.port_sharpe:.2f}），核心策略反而变差（{v1.aff_sharpe:.2f} vs {b.aff_sharpe:.2f}），总收益少 {b.累计盈亏-v1.累计盈亏:.0f} 万</td><td><span class="v mid">效果有限</span></td></tr>
<tr><td>②</td><td>熔断（预测要爆就减仓）</td><td>全库夏普 {b.port_sharpe:.2f}→<b>{v2.port_sharpe:.2f}</b>、回撤 {v2.port_maxdd*100:.1f}%、Calmar {v2.port_calmar:.2f}；核心策略回撤 -20.4%→{v2.aff_maxdd*100:.1f}%</td><td><span class="v ok">最推荐</span></td></tr>
<tr><td>③</td><td>扩散到另外 10 个策略</td><td>总收益 {b.累计盈亏:.0f}→<b>{v3.累计盈亏:.0f} 万</b>，全库夏普 {b.port_sharpe:.2f}→{v3.port_sharpe:.2f}，回撤略增</td><td><span class="v ok">小幅有效</span></td></tr>
<tr><td>④</td><td>预测周期 h=40</td><td>全库夏普 {b.port_sharpe:.2f}→{v4.port_sharpe:.2f}，但核心策略 {b.aff_sharpe:.2f}→{v4.aff_sharpe:.2f}</td><td><span class="v mid">两面性</span></td></tr>
<tr><td>⑤</td><td>用“预测变化”信号</td><td>全库夏普最高 <b>{v5.port_sharpe:.2f}</b>、回撤最低 {v5.port_maxdd*100:.1f}%；核心策略最差 {v5.aff_sharpe:.2f}</td><td><span class="v mid">只能当风控</span></td></tr>
<tr><td>⑥</td><td>阈值分样本校准</td><td>调参段 {cal.iloc[2]['前段夏普']:.2f} 好于基线 {cal.iloc[0]['前段夏普']:.2f}，验证段 {cal.iloc[2]['后段夏普']:.2f} 差于基线 {cal.iloc[0]['后段夏普']:.2f}</td><td><span class="v no">不采纳</span></td></tr>
<tr><td>⑦</td><td>预测集成（TimesFM+EWMA）</td><td>核心策略最好 <b>{v7.aff_sharpe:.2f}</b>，全库反而 {v7.port_sharpe:.2f}（低于基线）</td><td><span class="v mid">只适合核心仓</span></td></tr>
<tr><td>⑧</td><td>扩到 2018-2021</td><td>2018-2021 上预测门控夏普 {v8f['aff']['sharpe']:.2f}，远差于当期门控 {v8n['aff']['sharpe']:.2f}</td><td><span class="v no">证伪</span></td></tr>
</table>

<p class="note"><b>大白话总结</b>：把“天气预报”直接当卖波动的开关（预测门控）本身并不稳；
真正有用的是把它当<b>刹车</b>（②熔断）和<b>筛子</b>（③扩散）。
⑤“预测变化”是全库最好的风控信号，但会牺牲核心策略；⑥调阈值和⑧扩样本都说明：
这套东西在 2021 年前不成立，实盘必须滚动验证。</p>

<h2>1. 实验怎么做</h2>
<p>上一轮我们把 4 个策略（S1 卖跨式、S5 买跨式、S12 铁蝶、S18 短期限宽跨）的入场条件
从“过去 20 天波动 vs IV”换成了“预测未来 20 天波动 vs IV”，结果是全库打平、核心 4 策略变好。
这一轮在它的基础上，<b>每一项只改一个地方</b>，分别跑 18 品种 × 28 策略，互不干扰。</p>
<table>
<tr><th>项</th><th>具体改法</th></tr>
<tr><td>基准</td><td>预测门控：S1/S5/S12/S18 用 <code>预测RV/IV</code> 做 0/1 开关</td></tr>
<tr><td>① 软门控</td><td>去掉 0/1 开关，仓位 = <code>clip((1−预测RV/IV)/0.3, 0, 1)</code>；买波动同理反过来</td></tr>
<tr><td>② 熔断</td><td>入场规则不变；当预测 RV 处于过去一年 90% 分位以上时，卖波动仓位 ×1/3</td></tr>
<tr><td>③ 扩散</td><td>S2/S3/S11/S15/S21/S24 加“预测RV/IV ≤ 1.05”；S10/S17/S19/S20 加“≥ 0.95”</td></tr>
<tr><td>④ h=40</td><td>预测目标从未来 20 天改成未来 40 天（对齐 30~60 天持仓）</td></tr>
<tr><td>⑤ 变化信号</td><td>不看“贵不贵”，看“要变吵还是变安静”：<code>预测RV/当前RV</code></td></tr>
<tr><td>⑥ 校准</td><td>阈值整体平移 +0.05 / +0.10，用 2021-2023 选、2024-2026 验</td></tr>
<tr><td>⑦ 集成</td><td>预测 = 0.5×TimesFM + 0.5×EWMA(0.94)</td></tr>
<tr><td>⑧ 扩样本</td><td>SR/CF/TA/MA 从 2018-08 开始重跑（比 2021 多 2.5 年）</td></tr>
</table>

<h2>2. 总表（都是同一套配权、同一段 2021-02~2026-10）</h2>
{show_t}
<img src="{fig1}"><div class="cap">图 1：全库夏普——②⑤ 最高，① 基本不动</div>
<img src="{fig2}"><div class="cap">图 2：核心 4 策略夏普——⑦ 最好，⑤ 最差</div>
<img src="{fig3}"><div class="cap">图 3：横轴核心策略、纵轴全库；不在右上角=有取舍</div>

<h2>3. 逐项结论</h2>

<h3>① 软门控：把“做不做”改成“做多少”</h3>
<p><b>结果</b>：全库夏普 {b.port_sharpe:.2f}→{v1.port_sharpe:.2f}（+{v1.port_sharpe-b.port_sharpe:.2f}），
回撤 {b.port_maxdd*100:.1f}%→{v1.port_maxdd*100:.1f}%；但核心 4 策略 {b.aff_sharpe:.2f}→{v1.aff_sharpe:.2f}，
总收益少 {b.累计盈亏-v1.累计盈亏:.0f} 万。</p>
<p><b>为什么</b>：软门控把仓位整体调小，波动和回撤都降了一点，但卖波动的收益也被一起砍掉；
而核心策略本来就靠“卖贵保险”赚钱，仓位一小，单位收益就下来了。</p>
<p><b>结论</b> <span class="v mid">效果有限</span>：可以当“降波动工具”，别指望它提高收益。</p>

<h3>② 熔断：入场照旧，预测要爆就减仓</h3>
<p><b>结果</b>：全库夏普 {b.port_sharpe:.2f}→<b>{v2.port_sharpe:.2f}</b>，回撤 {v2.port_maxdd*100:.1f}%，
Calmar {b.port_calmar:.2f}→<b>{v2.port_calmar:.2f}</b>；核心 4 策略夏普 {v2.aff_sharpe:.2f}（基本不变），
但回撤从 {b.aff_maxdd*100:.1f}% 降到 <b>{v2.aff_maxdd*100:.1f}%</b>。总收益少 {b.累计盈亏-v2.累计盈亏:.0f} 万。</p>
<p><b>为什么</b>：它不改变“什么时候进场”，只在“预测要变吵”时把仓位降到 1/3。
卖波动最怕的就是波动突然放大，这一刀正好砍在风险上，收益少一点但回撤改善明显。</p>
<p><b>结论</b> <span class="v ok">最推荐</span>：8 项里唯一同时改善夏普和回撤、且核心策略不受损的。</p>

<h3>③ 扩散：把预测门槛加到另外 10 个策略</h3>
<p><b>结果</b>：总收益 {b.累计盈亏:.0f}→<b>{v3.累计盈亏:.0f} 万</b>（+{v3.累计盈亏-b.累计盈亏:.0f} 万），
全库夏普 {b.port_sharpe:.2f}→{v3.port_sharpe:.2f}，回撤 {v3.port_maxdd*100:.1f}%（略增）。</p>
<p><b>为什么</b>：卖波动族（S2/S3/S11/S15/S21/S24）在“预测要变吵”时少做几笔，
买尾部族（S10/S17/S19/S20）在“预测要变吵”时多做几笔，方向是对的；但门槛是 0/1，会误伤一部分好交易。</p>
<p><b>结论</b> <span class="v ok">小幅有效</span>：收益增加、夏普小升，可作为“增收”插件。</p>

<h3>④ 预测周期 h=40：看得更远</h3>
<p><b>结果</b>：全库夏普 {b.port_sharpe:.2f}→{v4.port_sharpe:.2f}（+{v4.port_sharpe-b.port_sharpe:.2f}），
但核心 4 策略 {b.aff_sharpe:.2f}→{v4.aff_sharpe:.2f}（-{b.aff_sharpe-v4.aff_sharpe:.2f}），回撤 {v4.aff_maxdd*100:.1f}%。</p>
<p><b>为什么</b>：40 天预测更平滑、更慢，卖波动会“进场更晚、错过一小段”，
但全库的其他策略（尤其方向性/日历）受益于更稳的波动估计。</p>
<p><b>结论</b> <span class="v mid">两面性</span>：全库用 h=40 可以，核心卖波动还是 h=20。</p>

<h3>⑤ 预测变化信号：不看“贵不贵”，看“要变吵”</h3>
<p><b>结果</b>：全库夏普 <b>{v5.port_sharpe:.2f}</b>（最高）、回撤 <b>{v5.port_maxdd*100:.1f}%</b>（最低）、
Calmar {v5.port_calmar:.2f}；但核心 4 策略 {v5.aff_sharpe:.2f}（最差）、回撤 {v5.aff_maxdd*100:.1f}%。</p>
<p><b>为什么</b>：“要变吵”这个信号对<b>风控</b>很灵，对<b>卖波动择时</b>不灵：
它会让卖波动在“预测要变吵”时退出（该退），但也会在“预测要变安静”时错过（该进没进）。</p>
<p><b>结论</b> <span class="v mid">只能当风控</span>：建议作为组合级 derisk 的触发器，不要替代入场门控。</p>

<h3>⑥ 阈值分样本校准：调参能不能外推</h3>
<p><b>结果</b>：2021-2023 上调 +0.10 后夏普 {cal.iloc[2]['前段夏普']:.2f}（基线 {cal.iloc[0]['前段夏普']:.2f}），
但 2024-2026 掉到 {cal.iloc[2]['后段夏普']:.2f}（基线 {cal.iloc[0]['后段夏普']:.2f}）。</p>
<p><b>为什么</b>：阈值是最容易过拟合的参数。前段多放进来几笔赚钱的交易，
后段同样的阈值就放进来了坏交易——典型的“样本内好看、样本外失效”。</p>
<p><b>结论</b> <span class="v no">不采纳</span>：保持原始阈值，不要为了前段收益去调它。</p>

<h3>⑦ 集成预测：TimesFM + EWMA</h3>
<p><b>结果</b>：核心 4 策略夏普 <b>{v7.aff_sharpe:.2f}</b>（最高），回撤 {v7.aff_maxdd*100:.1f}%；
全库夏普 {v7.port_sharpe:.2f}（低于基线）。</p>
<p><b>为什么</b>：集成让预测更稳、更少极端值，对“卖/买波动的核心仓”更友好；
但全库配权里其他策略不喜欢这种“更平滑”的信号，选出来的组合反而差一点。</p>
<p><b>结论</b> <span class="v mid">只适合核心仓</span>：如果只做 S1/S5/S12/S18，用集成；做全库则不必。</p>

<h3>⑧ 扩到 2018-2021：最刺眼的一条</h3>
<p><b>结果</b>：同样 4 个品种、同样代码，2018-08~2021-01 上
当期门控夏普 <b>{v8n['aff']['sharpe']:.2f}</b>、年化 {v8n['aff']['ann']*100:.1f}%；
预测门控只有 <b>{v8f['aff']['sharpe']:.2f}</b>、年化 {v8f['aff']['ann']*100:.1f}%。</p>
<p><b>为什么</b>：早期预测的上下文短（150~250 天）、2018-2020 的波动结构和 2021 后不一样，
模型还没“见过”足够多的极端行情；预测在早期更像噪声。</p>
<p><b>结论</b> <span class="v no">证伪</span>：预测门控只在 2021 年之后有效，不能当“长期稳定”的开关；
实盘上线前必须做滚动前推，不能拿 2021 后的结论外推到更早。</p>

<h3>⑨ 组合版（熔断 + 扩散）</h3>
<p><b>结果</b>：全库夏普 {v9.port_sharpe:.2f}（与 ② 的 {v2.port_sharpe:.2f} 几乎一样），
但回撤 {v9.port_maxdd*100:.1f}%（② 是 {v2.port_maxdd*100:.1f}%）、Calmar {v9.port_calmar:.2f}（② 是 {v2.port_calmar:.2f}）；
总收益 {v9.累计盈亏:.0f} 万（高于 ② 的 {v2.累计盈亏:.0f} 万）——风险调整后不如 ② 单独用。</p>
<p><b>为什么</b>：③ 扩散本身会增加回撤，叠在 ② 上把 ② 的回撤优势吃掉了；两个“各自有效”的东西不一定能叠加。</p>
<p><b>结论</b> <span class="v no">不叠加</span>：二选一，优先 ②。</p>

<h2>4. 最终建议（按优先级）</h2>
<ol>
<li><b>先上 ② 熔断</b>：入场规则不动，只在“预测波动进入过去一年前 10%”时把卖波动仓位降到 1/3。
这是唯一同时改善夏普（+{v2.port_sharpe-b.port_sharpe:.2f}）、回撤（{b.port_maxdd*100:.1f}%→{v2.port_maxdd*100:.1f}%）
且不伤核心策略的改动。</li>
<li><b>想增收再上 ③ 扩散</b>：总收益 +{v3.累计盈亏-b.累计盈亏:.0f} 万、夏普 +{v3.port_sharpe-b.port_sharpe:.2f}，
但回撤会略增；不要和 ② 叠加。</li>
<li><b>⑤ 变化信号单独做风控层</b>：不进入场门控，作为组合级 derisk 的第二触发器
（例如“预测要变吵”且“IV 分位 >80%”时降杠杆）。</li>
<li><b>⑦ 集成只用于核心仓</b>：如果只做卖/买波动 4 个策略，用集成预测；做全库不必。</li>
<li><b>① 软门控、④ h=40</b> 作为备选：前者降波动、后者对全库友好，但都会牺牲核心策略，需分账户使用。</li>
<li><b>⑥ 阈值校准、⑧ 早期外推</b>：明确不采纳。任何阈值调整都要 2021-2023 选、2024-2026 验，
连续两段都改善才用。</li>
</ol>

<h2>5. 局限</h2>
<ol>
<li>软门控/熔断用“仓位系数”实现（小数手），实盘要按整数手和保证金约束落地。</li>
<li>熔断只在<b>入场时</b>生效，持仓期间预测突然变吵不会动态减仓——下一步应做逐日减仓。</li>
<li>“预测 RV 分位”用过去 252 个交易日滚动，样本早期不稳定。</li>
<li>所有结论止于 2026-10，策略库和预测都有拟合成分，实盘按 6~8 折看。</li>
</ol>

<h2>6. 复现</h2>
<pre><code>cd /d D:\\tf3\\integrated
..\\.venv\\Scripts\\python.exe gated.py build          :: 构建 chain/state + 各版预测字段
..\\.venv\\Scripts\\python.exe forecast.py --h 40      :: h=40 预测（约 8 分钟）
..\\.venv\\Scripts\\python.exe variants.py --variant v2_circuit   :: 逐项跑（每项约 6 分钟）
..\\.venv\\Scripts\\python.exe variants_analysis.py    :: 汇总（约 8 分钟）
..\\.venv\\Scripts\\python.exe variants_report.py      :: 本报告
</code></pre>

<blockquote>免责：以上为模型与策略研究记录，不构成投资建议。策略损益为历史回测，含拟合与幸存者偏差。</blockquote>
</body></html>"""

    html_path = OUT / "variants_report.html"
    html_path.write_text(html, encoding="utf-8")
    print("HTML ->", html_path)
    pdf = OUT / "TimesFM3.0_八项改进逐项回测.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", html_path.as_uri()],
                   check=False, timeout=240)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
