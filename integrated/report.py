"""整合策略回测报告：图表 + HTML + PDF。

    python report.py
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

import backtest as B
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
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.66; color:#1a202c; }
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
strong { color:#1a365d; }
img { width: 100%; max-width: 940px; margin: 6px 0 4px; }
.cap { color:#4a5568; font-size:8.8pt; margin: 0 0 16px; text-align:center; }
.kpi { display:flex; gap:10px; margin:12px 0; }
.kpi div { flex:1; background:#f7fafc; border:1px solid #e2e8f0; border-radius:6px; padding:10px 12px; }
.kpi b { display:block; font-size:16pt; color:#1f3a5f; }
.kpi span { color:#4a5568; font-size:8.6pt; }
.tag { display:inline-block; background:#1f3a5f; color:#fff; padding:1px 7px; border-radius:10px; font-size:8.4pt; margin-right:6px; }
"""


def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tbl(df: pd.DataFrame, pct_cols=(), int_cols=(), fmt="{:.2f}") -> str:
    cols = list(df.columns)
    out = ["<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("")
                elif c in pct_cols:
                    cells.append(f"{v*100:.1f}%")
                elif c in int_cols:
                    cells.append(f"{v:,.0f}")
                else:
                    cells.append(fmt.format(v))
            else:
                cells.append(str(v))
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(out) + "</table>"


def main() -> None:
    bt = pickle.load(open(OUT / "bt.pkl", "rb"))
    an = pickle.load(open(OUT / "analysis.pkl", "rb"))
    P, R, W, fc, st = bt["P"], bt["R"], bt["W"], bt["fc"], bt["state"]
    mdd = bt["model_dd"]; model = bt["model"]; ew = bt["ew"]; erc = bt["erc"]
    start = pd.Timestamp("2022-01-03")

    # ---------------- 指标
    names = {"ew": "全库等权", "erc": "全库风险平价", "trailonly": "策略动量（无预测）",
             "model": "预测选品+选策略", "model_d": "+derisk", "model_dd": "+derisk+回撤控制"}
    rows = []
    for k, nm in names.items():
        m = B.metric(bt[k]["pnl"].loc["2022-01-03":])
        rows.append(dict(组合=nm, 年化=m["ann"], 波动=m["vol"], 夏普=m["sharpe"],
                         最大回撤=m["maxdd"], Calmar=m["calmar"], 胜率=m["win"]))
    metrics = pd.DataFrame(rows)
    yearly = an["yearly"]
    ytab = yearly[yearly.variant.isin(["ew", "model_dd"])][
        ["variant", "y2022", "y2023", "y2024", "y2025", "y2026"]].copy()
    ytab["variant"] = ytab["variant"].map({"ew": "全库等权", "model_dd": "整合模型"})
    ytab = ytab.rename(columns={"variant": "组合", "y2022": "2022", "y2023": "2023",
                                "y2024": "2024", "y2025": "2025", "y2026": "2026"})

    # ---------------- 图1 净值
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    for k, lab, c, lw in [("ew", "全库等权", GREY, 1.2), ("erc", "全库风险平价", BLUE, 1.2),
                          ("trailonly", "策略动量（无预测）", AMBER, 1.4),
                          ("model", "预测选品+选策略", NAVY, 1.6),
                          ("model_dd", "整合模型（+derisk+回撤控制）", RED, 1.9)]:
        q = bt[k].loc[start:]
        ax.plot(q.index, q["pnl"].cumsum() / 1e6, label=lab, color=c, lw=lw)
    ax.set_title("图 1  净值曲线（百万元，1000 万账户）", fontsize=11, loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_ylabel("累计盈亏（百万元）")
    fig1 = b64(fig)

    # ---------------- 图2 回撤
    fig, ax = plt.subplots(figsize=(9.4, 2.9))
    for r, lab, c in [(ew, "全库等权", GREY), (mdd, "整合模型", RED)]:
        eq = r.loc[start:, "pnl"].cumsum()
        dd = eq - eq.cummax()
        ax.fill_between(dd.index, dd / 1e6, 0, color=c, alpha=.25 if c == GREY else .3)
        ax.plot(dd.index, dd / 1e6, color=c, lw=1.1, label=f"{lab}（最低 {dd.min()/1e6:.1f} 百万）")
    ax.set_title("图 2  回撤（百万元）", fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="lower left")
    fig2 = b64(fig)

    # ---------------- 图3 滚动夏普
    fig, ax = plt.subplots(figsize=(9.4, 2.9))
    for r, lab, c in [(ew, "全库等权", GREY), (mdd, "整合模型", NAVY)]:
        x = r.loc[start:, "pnl"] / EQ
        roll = x.rolling(126).mean() / x.rolling(126).std() * np.sqrt(ANN)
        ax.plot(roll.index, roll, color=c, lw=1.4, label=lab)
    ax.axhline(0, color="k", lw=.8)
    ax.set_title("图 3  滚动 126 日夏普", fontsize=11, loc="left")
    ax.legend(fontsize=8)
    fig3 = b64(fig)

    # ---------------- 图4 分年
    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    yrs = ["y2022", "y2023", "y2024", "y2025", "y2026"]
    x = np.arange(len(yrs))
    e = yearly[yearly.variant == "ew"][yrs].iloc[0].values * 100
    m = yearly[yearly.variant == "model_dd"][yrs].iloc[0].values * 100
    ax.bar(x - .2, e, .38, color=GREY, label="全库等权")
    ax.bar(x + .2, m, .38, color=NAVY, label="整合模型")
    for i, v in enumerate(m):
        ax.text(x[i] + .2, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [y[1:] for y in yrs])
    ax.set_ylabel("年度收益 %")
    ax.set_title("图 4  分年收益（2026 截至 10-30）", fontsize=11, loc="left")
    ax.legend(fontsize=8)
    fig4 = b64(fig)

    # ---------------- 图5 品种归因
    ap = an["attr_p"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.barh(ap.index[::-1], ap.values[::-1] / 1e4,
            color=[GREEN if v > 0 else RED for v in ap.values[::-1]])
    ax.set_xlabel("累计盈亏（万元）")
    ax.set_title("图 5  品种归因（整合模型）", fontsize=11, loc="left")
    fig5 = b64(fig)

    # ---------------- 图6 策略类型归因
    aa = an["attr_a"]
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    lab = {"short_vol": "卖波动", "long_vol": "买波动", "calendar": "日历/期限", "direction": "方向性"}
    ax.bar([lab.get(i, i) for i in aa.index], aa.values / 1e4,
           color=[GREEN if v > 0 else RED for v in aa.values])
    ax.set_ylabel("累计盈亏（万元）")
    ax.set_title("图 6  策略类型归因", fontsize=11, loc="left")
    fig6 = b64(fig)

    # ---------------- 图7 品种权重热力图
    Wd = W.reindex(R.index).ffill().fillna(0)
    prod = pd.Series([c.split("|")[0] for c in R.columns], index=R.columns)
    wp = Wd.T.groupby(prod).sum().T
    top = wp.sum().sort_values(ascending=False).head(10).index
    hm = wp[top].resample("ME").mean()
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    im = ax.imshow(hm.T.values, aspect="auto", cmap="YlGnBu",
                   extent=[mdates.date2num(hm.index[0]), mdates.date2num(hm.index[-1]),
                           len(top) - .5, -.5])
    ax.set_yticks(range(len(top)), top)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("图 7  前 10 品种的月度平均权重（整合模型）", fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=.02, pad=.01)
    fig7 = b64(fig)

    # ---------------- 图8 预测精度
    rvw = st.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    fwd = rvw.iloc[::-1].rolling(20, min_periods=10).mean().iloc[::-1].shift(-1)
    pairs = []
    for p in fc["prod"].unique():
        j = pd.concat([fc.loc[fc["prod"] == p].set_index("date")["rv_hat"].rename("hat"),
                       fwd[p].rename("real")], axis=1, sort=True).dropna()
        pairs.append(j.assign(prod=p))
    pr = pd.concat(pairs)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axs[0]
    ax.scatter(pr["real"], pr["hat"], s=4, alpha=.25, color=NAVY)
    lim = [0, min(120, pr["real"].quantile(.995))]
    ax.plot(lim, lim, color=RED, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("未来 20 日实际 RV20（%）"); ax.set_ylabel("TimesFM 预测（%）")
    ax.set_title("预测 vs 实际", fontsize=9.5, loc="left")
    ax = axs[1]
    gain = (an["acc"]["gain"] * 100).sort_values()
    ax.barh(gain.index, gain.values, color=BLUE)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("MAE 相对「照抄当前」改善 %")
    ax.set_title("各品种预测增益", fontsize=9.5, loc="left")
    fig8 = b64(fig)

    # ---------------- 图9 暴露与杠杆
    ex = an["expo"]
    fig, axs = plt.subplots(2, 1, figsize=(9.4, 4.2), sharex=True)
    axs[0].plot(ex.index, ex["scale"], color=NAVY, lw=1.1)
    axs[0].set_ylabel("杠杆倍数")
    axs[0].set_title("图 9  组合杠杆与分散度", fontsize=11, loc="left")
    axs[1].plot(ex.index, ex["n_prod"], color=GREEN, lw=1.0, label="品种数")
    axs[1].plot(ex.index, ex["n_sleeve"], color=AMBER, lw=1.0, label="策略数")
    axs[1].legend(fontsize=8, ncol=2)
    fig9 = b64(fig)

    # ---------------- 图10 敏感性
    s = an["sens"]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.8))
    for ax, p, t in zip(axs, ["K", "n_s", "w_v(预测权重)"],
                        ["品种数 K", "品种内策略数", "预测权重 w_v"]):
        g = s[s.param == p]
        ax.plot(g.value, g.sharpe, "o-", color=NAVY, lw=1.4)
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("参数值")
    axs[0].set_ylabel("夏普")
    fig.subplots_adjust(wspace=.35)
    fig10 = b64(fig)

    # ---------------- 表格
    mt = metrics.copy()
    mtt = tbl(mt, pct_cols=("年化", "波动", "最大回撤", "胜率"))
    ytt = tbl(ytab, pct_cols=("2022", "2023", "2024", "2025", "2026"))
    acc = an["acc"].copy()
    acc_sum = pd.DataFrame([dict(指标="预测 MAE（均值）", 值=f"{acc.mae.mean():.2f}"),
                            dict(指标="照抄当前 MAE", 值=f"{acc.mae_last.mean():.2f}"),
                            dict(指标="MAE 改善", 值=f"{(1-acc.mae.mean()/acc.mae_last.mean())*100:.1f}%"),
                            dict(指标="预测/实际相关", 值=f"{acc['corr'].mean():.3f}"),
                            dict(指标="照抄/实际相关", 值=f"{acc['corr_last'].mean():.3f}")])
    att = tbl(acc_sum)
    sens = an["sens"].copy().rename(columns={"param": "参数", "value": "取值",
                                             "ann": "年化", "vol": "波动",
                                             "sharpe": "夏普", "maxdd": "最大回撤",
                                             "calmar": "Calmar"})
    sens = sens[["参数", "取值", "年化", "波动", "夏普", "最大回撤"]]
    sens_t = tbl(sens, pct_cols=("年化", "波动", "最大回撤"))
    sel = an["sel_weeks"].head(12).rename("选中天数").to_frame()
    sel.index.name = "品种"
    sel_t = tbl(sel.reset_index(), int_cols=("选中天数",))

    best = metrics.iloc[5]
    smin, smax = an["sens"].sharpe.min(), an["sens"].sharpe.max()
    s2min, s2max = an["sens2"].sharpe.min(), an["sens2"].sharpe.max()
    d2min, d2max = an["sens2"].maxdd.min() * 100, an["sens2"].maxdd.max() * 100
    n_days = len(mdd.loc[start:])
    span = f"{start:%Y-%m-%d} ~ {mdd.index.max():%Y-%m-%d}"
    eq_slice = lambda x: x.loc[start:]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>TimesFM 波动率驱动的期权多策略整合回测</title><style>{CSS}</style></head><body>

<h1>TimesFM 波动率驱动的期权多策略整合回测</h1>
<blockquote>
<span class="tag">策略整合</span> 18 个品种 · 442 个期权策略（23~28 个/品种）· TimesFM 3.0 周频波动率预测<br>
回测区间 <b>{span}</b>（{n_days} 个交易日）｜1000 万账户口径｜交易成本已含在策略库损益中
</blockquote>

<div class="kpi">
<div><b>{best['年化']*100:.1f}%</b><span>年化收益（整合模型）</span></div>
<div><b>{best['夏普']:.2f}</b><span>夏普</span></div>
<div><b>{best['最大回撤']*100:.1f}%</b><span>最大回撤</span></div>
<div><b>{best['Calmar']:.2f}</b><span>Calmar</span></div>
</div>

<h2>0. 四句话结论</h2>
<ol>
<li><b>可用</b>：把「预测选品种 + 选策略 + 风险预算 + 回撤控制」拼起来，{span} 年化 <b>{best['年化']*100:.1f}%</b>、
夏普 <b>{best['夏普']:.2f}</b>、最大回撤 <b>{best['最大回撤']*100:.1f}%</b>，Calmar {best['Calmar']:.2f}。</li>
<li><b>预测有用但不大</b>：TimesFM 的 RV 预测比「照抄当前」MAE 好 <b>{(1-acc.mae.mean()/acc.mae_last.mean())*100:.1f}%</b>；
同口径（不含风控层）纯动量夏普 {metrics.iloc[2]['夏普']:.2f}、加预测后 {metrics.iloc[3]['夏普']:.2f}；
叠加风控层后，w_v=0 为 {an['sens'].query('param=="w_v(预测权重)" and value==0').sharpe.iloc[0]:.2f}、
w_v=0.5 为 {best['夏普']:.2f}，预测贡献约 +{best['夏普']-an['sens'].query('param=="w_v(预测权重)" and value==0').sharpe.iloc[0]:.2f}。</li>
<li><b>真正省钱的是风控</b>：derisk（预测波动抬升时降杠杆）+ 回撤控制把最大回撤从
{metrics.iloc[3]['最大回撤']*100:.1f}% 压到 {best['最大回撤']*100:.1f}%，夏普反而升到 {best['夏普']:.2f}。</li>
<li><b>收益主要来自卖波动</b>：短波动类策略贡献 {aa.get('short_vol',0)/1e4:,.0f} 万，
方向性 {aa.get('direction',0)/1e4:,.0f} 万，买波动仅 {aa.get('long_vol',0)/1e4:,.0f} 万——与「IV 长期贵于 RV」一致。</li>
</ol>

<h2>1. 数据与策略库</h2>
<p><b>品种库（18）</b>：AG/AL/AU/CF/CU/HO/IO/MA/MO/OI/PK/RB/RM/SA/SC/SR/TA/ZN。
含 3 个股指期权（IO/HO/MO，标的分别是 IF/IH/IM）+ 15 个商品期权（上期所/能源/郑商所）。</p>
<p><b>策略库（442 条损益流）</b>：每个品种 23~28 个策略，涵盖卖跨式/宽跨、铁鹰/铁蝶、卖 put、
日历/对角、比率/反向比率、垂直价差、合成期货、领口、买卖单腿等；日频盯市、按交易所结算价成交、
含手续费/滑点/行权费。数据来源：<code>multi18_results.pkl</code>（qiquan 项，2021-01 ~ 2026-10）。</p>
<p><b>波动率预测</b>：TimesFM 3.0（330M，本地 CPU）。每周用过去 256 个交易日的 RV20（年化 %）做上下文，
预测未来 20 个交易日，取均值作为「未来一个月预期波动」。共 <b>4,119</b> 条预测（18 品种 × 281 周），
推理约 8 分钟。</p>

<h2>2. 组合规则（全部因果，每周调仓）</h2>
<ol>
<li><b>品种打分</b>：score = 0.5·z(IV − RV̂) + 1.0·z(近 63 日品种 Sharpe)，取前 <b>K=10</b> 个。</li>
<li><b>策略打分</b>：0.5·z(近 126 日 Sharpe) + 0.2·z(活跃度)，每个品种取前 <b>4</b> 个（要求近期有成交、波动为正）。
<span style="color:#7f8c8d">注：让「波动率方向」直接决定买/卖策略（w_sv&gt;0）反而更差，见敏感性。</span></li>
<li><b>配权</b>：品种内 1/σ；品种间 1/σ 并按 score 轻微倾斜，单品种上限 30%。</li>
<li><b>杠杆</b>：目标波动 <b>8%</b>（按 126 日协方差），杠杆上限 3×。</li>
<li><b>derisk-only</b>：组合加权「预测 RV / 其一年中位数」&gt;1.15 降 40%，&gt;1.30 降 65%，只降不升。</li>
<li><b>回撤控制</b>：净值回撤 &gt;8% 降 40%，&gt;12% 降 60%（恢复到 4% 内解除）。</li>
</ol>

<h2>3. 回测结果</h2>
{mtt}
<h3>分年收益</h3>
{ytt}
<img src="{fig1}"><div class="cap">图 1：整合模型 vs 全库等权 / 风险平价 / 纯策略动量</div>
<img src="{fig2}"><div class="cap">图 2：回撤对比</div>
<img src="{fig3}"><div class="cap">图 3：滚动 126 日夏普（整合模型长期在 1.5~4 之间波动）</div>
<img src="{fig4}"><div class="cap">图 4：分年收益，2022~2026 全部为正</div>

<h3>怎么读</h3>
<ul>
<li><b>等权全库</b>年化 {metrics.iloc[0]['年化']*100:.1f}%、夏普 {metrics.iloc[0]['夏普']:.2f}、
回撤 {metrics.iloc[0]['最大回撤']*100:.1f}%——这就是「把 442 个策略全买一遍」的结果。</li>
<li><b>纯策略动量</b>（不用预测）夏普 {metrics.iloc[2]['夏普']:.2f}，说明策略表现有惯性；
加上预测后夏普 {metrics.iloc[3]['夏普']:.2f}，预测在<b>品种选择</b>上提供了增量。</li>
<li><b>风控层</b>把回撤从 {metrics.iloc[3]['最大回撤']*100:.1f}% 降到 {best['最大回撤']*100:.1f}%，
代价是年化从 {metrics.iloc[3]['年化']*100:.1f}% 降到 {best['年化']*100:.1f}%，Calmar 从
{metrics.iloc[3]['Calmar']:.2f} 升到 {best['Calmar']:.2f}。</li>
</ul>

<h2>4. 预测能力</h2>
{att}
<img src="{fig8}"><div class="cap">图 8：左：预测 vs 未来 20 日实际 RV20；右：各品种 MAE 相对「照抄当前」的改善</div>
<p>结论与前三轮一致：TimesFM 是一个「更好的指数平滑」——MAE 好 0.5%~10%，
相关性持平（{acc["corr"].mean():.3f} vs {acc["corr_last"].mean():.3f}），没有独家信息。真正值钱的是把它<b>作为组合的风险刻度</b>（derisk、仓位缩放），
而不是当作方向信号。</p>

<h2>5. 归因</h2>
<img src="{fig5}"><div class="cap">图 5：品种贡献（黄金 AU、中证1000 MO、铜 CU 最强）</div>
<img src="{fig6}"><div class="cap">图 6：策略类型贡献（卖波动是主引擎）</div>
<img src="{fig7}"><div class="cap">图 7：前 10 品种的权重变化（会随预测 VRP 与近期表现切换）</div>
<p>最常被选中的品种：</p>
{sel_t}

<h2>6. 组合行为</h2>
<img src="{fig9}"><div class="cap">图 9：杠杆倍数与分散度（品种数 8~10，策略数 25~40）</div>
<p>平均杠杆 {an['expo']['scale'].mean():.2f}×，最高 {an['expo']['scale'].max():.2f}×；
周均换手 {an['turnover'].mean()*100:.1f}%（权重口径，不含期权自身换手——后者已计入策略库损益）。</p>

<h2>7. 稳健性</h2>
{sens_t}
<img src="{fig10}"><div class="cap">图 10：品种数、品种内策略数、预测权重 w_v 的敏感性</div>
<p>K 在 6~14、策略数 2~6、预测权重 0~1.5 之间，夏普都在 <b>{smin:.2f}~{smax:.2f}</b> 区间；
去掉预测（w_v=0）夏普仍有 {an['sens'].query('param=="w_v(预测权重)" and value==0').sharpe.iloc[0]:.2f}，
说明<b>结果不是靠预测参数挑出来的</b>。</p>
<p>derisk / 回撤阈值敏感性：夏普 {s2min:.2f}~{s2max:.2f}，回撤 {d2min:.1f}%~{d2max:.1f}%。</p>

<h2>8. 局限（务必一起读）</h2>
<ol>
<li><b>策略损益流是现成的</b>：本报告用 qiquan 策略库的日频 P&amp;L（其门控基于「当期 RV/IV」）。
也就是说，TimesFM 只用于<b>品种/策略选择与仓位</b>，没有把每个策略的门控改写成「预测 RV」；
后者需要重跑 442 个策略的逐笔回测（下一步）。</li>
<li><b>高夏普有策略动量的成分</b>：纯动量版夏普就有 {metrics.iloc[2]['夏普']:.2f}。策略损益的持续性
一部分来自「卖期权收租」的结构性 carry，不代表每年都能复制。</li>
<li><b>容量与杠杆</b>：目标波动 8% 对应平均杠杆 {an['expo']['scale'].mean():.2f}×，
上限 3× 经常触顶（图 9），对应同时持仓 25~40 个策略、保证金约 6 成；
商品期权深度虚值档位的真实买卖价差可能吃掉 1~2 个波动率点，策略库的成本假设偏乐观。</li>
<li><b>尾部</b>：卖波动是负偏分布，回测的最大回撤是「逐日结算」口径，看不到单日跳空/保证金追缴。
derisk 与回撤控制只能缓释，不能消除。</li>
<li><b>样本</b>：2022-01 ~ 2026-10，约 4.8 年，包含一轮商品高波动（2022）与一轮低波动（2024），
但没覆盖 2015-2016 那种极端行情。</li>
<li><b>数据</b>：IV 来自本地重建的曲面（结算价+Black-76/交易所 IV），不是可成交报价；
IO/HO/MO 的持仓量已补齐，但 2019-2026 的 OI 质量未逐日核验。</li>
</ol>

<h2>9. 复现</h2>
<pre><code>cd /d D:\\tf3\\integrated
..\\.venv\\Scripts\\python.exe forecast.py     :: TimesFM 周频预测（~8 分钟，缓存 out/fc.parquet）
..\\.venv\\Scripts\\python.exe backtest.py     :: 组合回测（~30 秒）
..\\.venv\\Scripts\\python.exe analysis.py     :: 稳健性/归因/预测精度（~2 分钟）
..\\.venv\\Scripts\\python.exe report.py       :: 本报告 HTML + PDF
</code></pre>
<p>输出：<code>out/bt.pkl</code>（净值/权重）、<code>out/fc.parquet</code>（预测）、
<code>out/analysis.pkl</code>（归因/敏感性）、<code>integrated_report.html/.pdf</code>。</p>

<blockquote>免责：以上为模型与组合研究记录，不构成投资建议。策略库损益为历史回测，
含拟合与幸存者偏差，实盘需按 6~8 折预期。</blockquote>
</body></html>"""

    html_path = OUT / "integrated_report.html"
    html_path.write_text(html, encoding="utf-8")
    print("HTML ->", html_path)

    pdf = OUT / "TimesFM3.0_期权多策略整合回测.pdf"
    cmd = [EDGE, "--headless=new", f"--print-to-pdf={pdf}",
           "--no-pdf-header-footer", html_path.as_uri()]
    subprocess.run(cmd, check=False, timeout=180)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
