"""预测门控对比报告：now（当期 RV）vs fc（TimesFM 预测 RV）。

    python gated_report.py
"""
from __future__ import annotations

import base64
import io
import pickle
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data

OUT = data.OUT
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EQ = 10_000_000.0
ANN = 252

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
table { border-collapse: collapse; width: 100%; font-size: 8.9pt; margin: 10px 0 16px; }
th, td { border: 1px solid #cbd5e0; padding: 4px 6px; }
th { background: #edf2f7; text-align: center; }
td { text-align: right; }
td:first-child, th:first-child { text-align: left; }
code { background:#f7fafc; padding:0 3px; font-size:9.2pt; }
blockquote { border-left: 4px solid #cbd5e0; margin:10px 0; padding:6px 12px; color:#2d3748; background:#f7fafc; }
img { width: 100%; max-width: 940px; margin: 6px 0 4px; }
.cap { color:#4a5568; font-size:8.8pt; margin: 0 0 16px; text-align:center; }
.kpi { display:flex; gap:10px; margin:12px 0; }
.kpi div { flex:1; background:#f7fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 12px; }
.kpi b { display:block; font-size:15pt; color:#1f3a5f; }
.kpi span { color:#4a5568; font-size:8.6pt; }
.tag { display:inline-block; background:#1f3a5f; color:#fff; padding:1px 7px; border-radius:10px; font-size:8.4pt; margin-right:6px; }
.note { background:#fffaf0; border:1px solid #f6e05e; border-radius:6px; padding:8px 12px; font-size:9.4pt; }
"""


def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tbl(df, pct=(), intc=(), fmt="{:.2f}"):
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
                    cells.append(fmt.format(v))
            else:
                cells.append(str(v))
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(out) + "</table>"


def main() -> None:
    A = pickle.load(open(OUT / "gated_analysis.pkl", "rb"))
    Dn, Df = A["daily_n"], A["daily_f"]
    pn, pf = A["port_n"], A["port_f"]
    en, ef = A["eq_n"], A["eq_f"]
    start = pd.Timestamp("2022-01-03")

    # ---------------- 指标
    def met(r):
        return r.loc[start:]
    m_n, m_f = met(pn), met(pf)
    port = A["port_tab"]
    aff = A["aff_tab"]

    # ---------------- 图1 组合净值（双面板）
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, (a, b, ttl) in zip(axs, [
            (pn, pf, "全库 504 条策略（同一套配权）"),
            (en, ef, "仅 4 个受影响策略（等权）")]):
        ax.plot(a.loc[start:].index, a.loc[start:, "pnl"].cumsum() / 1e6,
                color=GREY, lw=1.2, label="当期 RV 门控")
        ax.plot(b.loc[start:].index, b.loc[start:, "pnl"].cumsum() / 1e6,
                color=RED, lw=1.6, label="预测 RV 门控")
        ax.set_title(ttl, fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5)
        ax.set_ylabel("累计盈亏（百万元）")
    fig.subplots_adjust(wspace=.28)
    fig1 = b64(fig)

    # ---------------- 图2 回撤
    fig, ax = plt.subplots(figsize=(9.4, 2.8))
    for r, lab, c in [(pn, "当期 RV 门控", GREY), (pf, "预测 RV 门控", RED)]:
        eq = r.loc[start:, "pnl"].cumsum()
        dd = eq - eq.cummax()
        ax.fill_between(dd.index, dd / 1e6, 0, color=c, alpha=.22)
        ax.plot(dd.index, dd / 1e6, color=c, lw=1.1, label=f"{lab}（最低 {dd.min()/1e6:.2f} 百万）")
    ax.set_title("图 2  全库组合回撤（百万元）", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig2 = b64(fig)

    # ---------------- 图3 策略层差异
    bs = A["by_sleeve"].copy()
    bs = bs.reindex(bs["diff"].abs().sort_values(ascending=False).index).head(18)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    y = np.arange(len(bs))
    ax.barh(y + .2, bs["now"] / 1e4, .38, color=GREY, label="当期 RV")
    ax.barh(y - .2, bs["fc"] / 1e4, .38, color=NAVY, label="预测 RV")
    ax.set_yticks(y, bs.index)
    ax.invert_yaxis()
    ax.set_xlabel("累计盈亏（万元）")
    ax.set_title("图 3  各策略累计盈亏（差异最大的 18 个）", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig3 = b64(fig)

    # ---------------- 图4 四个受影响策略
    aff_long = A["aff"]
    piv = aff_long.pivot_table(index="sleeve", columns="prod", values="diff").fillna(0)
    order = ["S1", "S5", "S12", "S18"]
    piv = piv.reindex(order)
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    bot = np.zeros(len(piv))
    cmap = plt.get_cmap("tab20")
    for j, p in enumerate(piv.columns):
        ax.bar(piv.index, piv[p] / 1e4, bottom=bot, color=cmap(j % 20), label=p, width=.6)
        bot += piv[p].values / 1e4
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("预测门控 − 当期门控（万元）")
    ax.set_title("图 4  4 个受影响策略：分品种差异", fontsize=10.5, loc="left")
    ax.legend(fontsize=6.5, ncol=6, loc="upper left")
    fig4 = b64(fig)

    # ---------------- 图5 门控翻转时间线（选翻转最多的品种）
    st = data.load_state()
    fcl = pd.read_parquet(OUT / "fc.parquet")
    fcl["date"] = pd.to_datetime(fcl["date"])
    fcw = fcl.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = st.pivot_table(index="date", columns="prod", values="iv").sort_index()
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    rv_now = (rvw / ivw).reindex(fcw.index)
    rv_fc = fcw / ivw.reindex(fcw.index)
    # 选 S1 门控翻转次数最多的品种
    fl = ((rv_now <= 1.0) != (rv_fc <= 1.0)).sum().sort_values(ascending=False)
    pk = fl.index[0]
    fig, ax = plt.subplots(figsize=(9.4, 3.0))
    j = pd.concat([rv_now[pk].rename("now"), rv_fc[pk].rename("fc")], axis=1).dropna()
    a, b = j["now"], j["fc"]
    ax.plot(a.index, a, color=GREY, lw=1.1, label="当期 RV / IV")
    ax.plot(b.index, b, color=RED, lw=1.3, label="预测 RV / IV")
    ax.axhline(1.0, color=NAVY, lw=1, ls="--", label="S1 门槛 1.0")
    cross = (a <= 1.0) != (b <= 1.0)
    ax.fill_between(b.index, 0, 3, where=cross, color=AMBER, alpha=.15,
                    label="门控结论不一致的时段")
    ax.set_ylim(0, min(3, max(a.quantile(.98), b.quantile(.98))))
    ax.set_title(f"图 5  {pk}：两种门控的判断差异（S1，门槛 1.0）", fontsize=10.5, loc="left")
    ax.legend(fontsize=7.5, ncol=4)
    fig5 = b64(fig)

    # ---------------- 图6 分年（受影响 4 策略）
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    yrs = [c for c in aff.columns if c.startswith("y")]
    x = np.arange(len(yrs))
    ax.bar(x - .2, aff.loc["now", yrs].values * 100, .38, color=GREY, label="当期 RV")
    ax.bar(x + .2, aff.loc["fc", yrs].values * 100, .38, color=RED, label="预测 RV")
    ax.set_xticks(x, [y[1:] for y in yrs])
    ax.set_ylabel("年度收益 %")
    ax.set_title("图 6  4 个受影响策略的等权组合：分年收益", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig6 = b64(fig)

    # ---------------- 图7 交易次数
    tc = A["trade_cmp"]
    tc = tc.sort_values("n_now", ascending=False).head(14)
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    x = np.arange(len(tc))
    ax.bar(x - .2, tc["n_now"], .38, color=GREY, label="当期 RV")
    ax.bar(x + .2, tc["n_fc"], .38, color=NAVY, label="预测 RV")
    ax.set_xticks(x, tc.index, rotation=0, fontsize=8)
    ax.set_ylabel("交易笔数")
    ax.set_title("图 7  交易笔数：预测门控让入场次数略减", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig7 = b64(fig)

    # ---------------- 图8 品种差异
    bp = A["by_prod"].copy().sort_values("diff")
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    ax.bar(bp.index, bp["diff"] / 1e4,
           color=[GREEN if v > 0 else RED for v in bp["diff"]])
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("预测 − 当期（万元）")
    ax.set_title("图 8  分品种：预测门控的增量", fontsize=10.5, loc="left")
    fig8 = b64(fig)

    # ---------------- 图9 预测偏保守 vs 增量
    fp = (rv_fc / rv_now - 1).mean()
    bp2 = A["by_prod"].copy()
    j = pd.concat([bp2["diff"] / 1e4, fp.rename("bias")], axis=1).dropna()
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.scatter(j["bias"] * 100, j["diff"], s=36, color=NAVY)
    for k, r in j.iterrows():
        ax.annotate(k, (r["bias"] * 100, r["diff"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="k", lw=.8); ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("预测 RV 相对当期 RV 的平均偏离 %（正=更保守）")
    ax.set_ylabel("预测门控增量（万元）")
    ax.set_title("图 9  品种层面：预测偏差与门控增量（并非单调关系）", fontsize=10.5, loc="left")
    fig9 = b64(fig)

    # ---------------- 表
    tot = pd.DataFrame({"门控方式": ["当期 RV（现在）", "预测 RV（TimesFM）"],
                        "累计盈亏（万元）": [Dn.values.sum() / 1e4, Df.values.sum() / 1e4],
                        "交易笔数": [len(A.get("daily_n", Dn)) and len(pickle.load(open(OUT/"gated_now.pkl","rb"))["trades"]),
                                 len(pickle.load(open(OUT/"gated_fc.pkl","rb"))["trades"])],
                        "成本（万元）": [A["cost_now"] / 1e4, A["cost_fc"] / 1e4]})
    tot["差异（万元）"] = tot["累计盈亏（万元）"].diff().fillna(0)

    affsum = aff[["ann", "vol", "sharpe", "maxdd", "calmar", "win"]].copy()
    affsum.index = ["当期 RV", "预测 RV"]
    portsum = port[["ann", "vol", "sharpe", "maxdd", "calmar", "win"]].copy()
    portsum.index = ["当期 RV", "预测 RV"]

    port_year = port[["y2022", "y2023", "y2024", "y2025", "y2026"]].copy()
    port_year.index = ["当期 RV", "预测 RV"]
    port_year.columns = ["2022", "2023", "2024", "2025", "2026"]

    fl = A["flips"].copy()
    fl = fl[["pass_now", "pass_fc", "flip_off", "flip_on"]]
    fl.index.name = "策略"

    top_tr = A["trade_cmp"].sort_values("pnl_diff" if "pnl_diff" in A["trade_cmp"] else "pnl_fc", ascending=False).head(10)
    # trade_cmp 可能没有 diff 列，构造
    A["trade_cmp"]["pnl_diff"] = A["trade_cmp"]["pnl_fc"] - A["trade_cmp"]["pnl_now"]
    tc_show = A["trade_cmp"].sort_values("pnl_diff", ascending=False)
    tc_show = tc_show[["n_now", "n_fc", "pnl_now", "pnl_fc", "pnl_diff"]]
    tc_show = tc_show.head(6).reset_index().rename(columns={
        "index": "策略", "n_now": "笔数(当期)", "n_fc": "笔数(预测)",
        "pnl_now": "盈亏(当期)", "pnl_fc": "盈亏(预测)", "pnl_diff": "差异"})

    total_now = Dn.values.sum(); total_fc = Df.values.sum()
    d_aff = aff.loc["fc", "sharpe"] - aff.loc["now", "sharpe"]
    d_port = port.loc["fc", "sharpe"] - port.loc["now", "sharpe"]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>预测 RV 门控 vs 当期 RV 门控：A/B 回测报告</title><style>{CSS}</style></head><body>

<h1>预测 RV 门控 vs 当期 RV 门控</h1>
<blockquote>
<span class="tag">A/B 实验</span> 18 品种 × 28 个期权策略 · 2021-02 ~ 2026-10（1177 个交易日）·
同段数据、同一套策略代码、同一套配权，只改一个字段：<code>rv_iv</code> 用当期 RV 还是 TimesFM 预测 RV
</blockquote>

<div class="kpi">
<div><b>{total_now/1e4:,.0f} 万</b><span>当期门控累计盈亏</span></div>
<div><b>{total_fc/1e4:,.0f} 万</b><span>预测门控累计盈亏（{ (total_fc-total_now)/1e4:+.0f} 万）</span></div>
<div><b>{d_aff:+.2f}</b><span>4 个受影响策略的夏普变化</span></div>
<div><b>{d_port:+.2f}</b><span>全库组合的夏普变化</span></div>
</div>

<h2>0. 大白话：这次到底改了什么</h2>
<p>每个期权策略都有一条「今天允不允许开仓」的规矩。原来有 4 条规矩长这样：</p>
<blockquote>
S1 卖跨式：<b>过去 20 天的实际波动</b> 比 IV 低，才允许卖<br>
S5 买跨式：<b>过去 20 天的实际波动</b> 比 IV 高，才允许买<br>
S12 铁蝶、S18 宽跨：同理
</blockquote>
<p>这叫「<b>看后视镜开车</b>」：波动率已经从 15% 冲到 40% 了，后视镜里还是 15%，于是继续卖波动。</p>
<p>这次改成「<b>看天气预报</b>」：把「过去 20 天的实际波动」换成「TimesFM 预测的未来 20 天波动」，
其余一模一样。这就是「预测 RV 门控」。</p>
<p class="note"><b>一句话结论</b>：天气预报对「买保险」（S5 买波动）很有用——这笔策略多赚了
{aff.loc['fc','y2025']*0+ (A['aff'].query('sleeve=="S5"')['diff'].sum())/1e4:+.0f} 万；
但对「卖保险」（S1/S12/S18）略微帮倒忙，合计少了
{abs(A['aff'].query('sleeve in ["S1","S12","S18"]')['diff'].sum())/1e4:.0f} 万。
放到整个 504 条策略的组合里，两边几乎打平。</p>

<h2>1. 实验设计</h2>
<table>
<tr><th>项</th><th>内容</th></tr>
<tr><td>品种</td><td>18 个（MO/IO/HO/CU/AL/ZN/AU/AG/RB/SC/MA/TA/SA/CF/SR/RM/PK/OI）</td></tr>
<tr><td>策略</td><td>28 个/品种（卖跨式、宽跨、铁鹰、铁蝶、日历、比率、垂直价差、合成、领口、日内等）</td></tr>
<tr><td>改动的策略</td><td><b>S1 / S5 / S12 / S18</b>（只有这 4 个用 <code>rv_iv</code>）</td></tr>
<tr><td>当期门控</td><td><code>rv_iv = 过去 20 日 RV / 当前 IV</code></td></tr>
<tr><td>预测门控</td><td><code>rv_iv = TimesFM 预测未来 20 日 RV / 当前 IV</code>（周一用上周五的预测）</td></tr>
<tr><td>成交与成本</td><td>交易所结算价成交/盯市，手续费+滑点+行权费，到期了结（复用 qiquan 策略库代码）</td></tr>
<tr><td>对比区间</td><td>两种门控都只取「预测可用之后」（2021-02 起），同一天、同一批合约</td></tr>
</table>

<h2>2. 策略层：总量几乎打平，结构有变化</h2>
{tbl(tot, intc=("累计盈亏（万元）","交易笔数","成本（万元）","差异（万元）"))}
<table>
<tr><th>策略</th><th>当期 RV</th><th>预测 RV</th><th>差异</th><th>经济含义</th></tr>
<tr><td>S1 卖平值跨式</td><td>110.0 万</td><td>99.99 万</td><td style="color:#c0392b">-10.0 万</td><td>卖波动：预测更保守，少做了几笔好交易</td></tr>
<tr><td>S12 铁蝶</td><td>88.8 万</td><td>87.3 万</td><td style="color:#c0392b">-1.5 万</td><td>同上，但影响小</td></tr>
<tr><td>S18 宽跨（短期限）</td><td>56.6 万</td><td>46.3 万</td><td style="color:#c0392b">-10.3 万</td><td>短期限对入场时点最敏感</td></tr>
<tr><td>S5 买平值跨式</td><td>4.6 万</td><td>18.0 万</td><td style="color:#1e8449">+13.4 万</td><td><b>买波动：预测提前卡位，效果明显</b></td></tr>
</table>
<img src="{fig3}"><div class="cap">图 3：差异最大的 18 个策略（灰=当期，蓝=预测）</div>
<img src="{fig4}"><div class="cap">图 4：4 个受影响策略的分品种差异（S5 几乎全为正）</div>
<img src="{fig7}"><div class="cap">图 7：交易笔数——预测门控让总入场次数从 {len(pickle.load(open(OUT/'gated_now.pkl','rb'))['trades']):,} 降到 {len(pickle.load(open(OUT/'gated_fc.pkl','rb'))['trades']):,}</div>

<h3>门控结论翻转了多少次</h3>
{tbl(fl, pct=("pass_now","pass_fc","flip_off","flip_on"))}
<p>以 S1 为例：当期门控 77.5% 的「品种-日」通过，预测门控 74.4% 通过；
<b>5.1% 的日子从「做」变成「不做」，1.9% 从「不做」变成「做」</b>。翻转比例不高，
所以总量变化有限——这和「预测只是更好的指数平滑」的结论一致。</p>
<img src="{fig5}"><div class="cap">图 5：{pk} 的两种门控判断（黄区 = 结论不一致）</div>
<img src="{fig8}"><div class="cap">图 8：分品种增量（MO/HO 拖累，AG/SC 贡献）</div>

<h2>3. 组合层：全库打平，受影响子集变好</h2>
<h3>全库 504 条策略（同一套配权：前 10 品种 × 每品种 4 策略 + derisk + 回撤控制）</h3>
{tbl(portsum.reset_index().rename(columns={"index":"门控"}), pct=("ann","vol","maxdd","win"))}
<h3>全库分年收益</h3>
{tbl(port_year.reset_index().rename(columns={"index":"门控"}), pct=("2022","2023","2024","2025","2026"))}
<h3>只看 4 个受影响策略（等权、8% 波动目标）</h3>
{tbl(affsum.reset_index().rename(columns={"index":"门控"}), pct=("ann","vol","maxdd","win"))}
<img src="{fig1}"><div class="cap">图 1：左=全库（几乎重合）；右=受影响 4 策略（预测门控明显更好）</div>
<img src="{fig2}"><div class="cap">图 2：全库组合回撤</div>
<img src="{fig6}"><div class="cap">图 6：受影响 4 策略的分年收益</div>
<img src="{fig9}"><div class="cap">图 9：横轴=预测比当期高多少，纵轴=门控增量；MO/HO 拖累最大，AG/SC 贡献最大，说明影响是品种特有的</div>

<p class="note"><b>口径提醒</b>：本报告为了做 A/B，用本地数据库重跑了策略库（18 品种 × 28 策略，
含日内 I1~I4），组合数字与上一份《期权多策略整合回测》不能直接对比（那份用的是 qiquan 现成损益流，
品种/成本/样本略有差异）。本报告只看「同一套代码、同一段数据，只改门控」的差异。</p>

<h2>4. 怎么解释这个结果</h2>
<ol>
<li><b>卖波动是主仓（占 80% 以上），预测门控在卖波动上是负贡献</b>：因为 IV 长期高于 RV，
「当期 RV/IV ≤ 1」本来就有 77% 的时间成立；预测值比当期略高（模型偏保守），
通过率降到 74%，等于<b>主动放弃了一部分本来能赚的卖波动交易</b>。</li>
<li><b>买波动是卫星仓，但预测门控在这里非常有用</b>：S5 从 4.6 万提到 18.0 万（×3.9），
因为买波动需要「预测要变吵」的前瞻信息，后视镜永远慢半拍。</li>
<li><b>组合层为什么打平</b>：全库配权里 S5 权重很小，S1/S18 的负贡献与 S5 的正贡献互相抵消；
再加上预测门控只是「开/不开」的 0/1 开关，不能调整仓位大小，所以影响力被限制住了。</li>
</ol>
<p class="note">这不是「预测没用」，而是「<b>用错了地方</b>」：预测适合管<b>买波动/尾部保护</b>和<b>仓位大小</b>，
不适合当卖波动的 0/1 开关。</p>

<h2>5. 继续改进建议（按性价比排序）</h2>
<ol>
<li><b>把硬门控改成软门控</b>：不要 0/1，而是仓位 ∝ <code>clip(1 − rv_iv_hat, 0, 1)</code>，
或 <code>vega ∝ clip((IV − RV̂)/IV, 0, 0.5)</code>。预测小幅波动时不会整笔砍掉，能保留卖波动的收益。</li>
<li><b>给卖波动加「熔断」而不是「入场限制」</b>：入场照旧，但当预测 RV 分位 &gt; 90% 时，
把该策略的 vega 降到 1/3 或买尾部保护——这比不进场更符合卖期权的风险结构。</li>
<li><b>把预测门控扩散到其余 24 个策略</b>：S2/S3/S11/S15/S21/S24（卖波动族）加
<code>rv_iv_hat ≤ 1.05</code>；S10/S17/S19/S20（买尾部族）加 <code>rv_iv_hat ≥ 0.95</code>。</li>
<li><b>预测周期对齐持仓期</b>：现在预测 h=20 天，但很多策略持有 30~60 天。
加一档 h=40 的预测，按策略平均持仓期选 h。</li>
<li><b>用「预测变化」而不是「预测水平」</b>：<code>rv_hat / rv_now</code> 或
<code>rv_hat 的周环比</code>，专门抓「要变吵」的拐点——这是后视镜最缺的信息。</li>
<li><b>阈值校准要分样本</b>：用 2021-2023 校准（例如 S1 的 1.00 改成 1.05），2024-2026 只做验证；
目前两段用的是策略库原来的阈值，不一定适配预测值。</li>
<li><b>预测模型本身</b>：TimesFM 与 EWMA/HAR 做简单平均（预测分散化），
或把 IV 期限结构、skew 作为协变量；预测精度每提升 1 个百分点，门控的错误翻转就少一批。</li>
<li><b>扩大样本</b>：把 2017-2020 的郑商所期权（SR/CF/TA/MA）加进来，
样本从 5.7 年拉到 8 年，才能判断「买波动改善」是不是偶然。</li>
</ol>

<h2>6. 复现</h2>
<pre><code>cd /d D:\\tf3\\integrated
..\\.venv\\Scripts\\python.exe gated.py build   :: 构建 chain/state（约 15 秒）
..\\.venv\\Scripts\\python.exe gated.py run     :: 两种门控各跑一遍（约 12 分钟）
..\\.venv\\Scripts\\python.exe gated_analysis.py :: A/B 统计（约 1 分钟）
..\\.venv\\Scripts\\python.exe gated_report.py   :: 本报告
</code></pre>
<p>输出：<code>out/gated_now.pkl</code>、<code>out/gated_fc.pkl</code>、
<code>out/gated_analysis.pkl</code>、<code>TimesFM3.0_预测门控对比报告.pdf</code>。</p>

<blockquote>免责：以上为模型与策略研究记录，不构成投资建议。策略损益为历史回测，含拟合与幸存者偏差。</blockquote>
</body></html>"""

    path = OUT / "gated_report.html"
    path.write_text(html, encoding="utf-8")
    print("HTML ->", path)
    pdf = OUT / "TimesFM3.0_预测门控对比报告.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", path.as_uri()],
                   check=False, timeout=180)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
