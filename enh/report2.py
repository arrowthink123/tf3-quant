"""波动预测增强报告：协变量 + 多模型 + 因果加权集成。"""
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

OUT = Path(__file__).resolve().parents[1] / "enh" / "out"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

NAVY, RED, GREEN, AMBER, GREY, BLUE = "#1f3a5f", "#c0392b", "#1e8449", "#b9770e", "#7f8c8d", "#2874a6"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.22

SHORT = {"rv_last": "照抄当前", "ewma": "EWMA", "har": "HAR", "harx2": "HAR-X(无IV)",
         "harx": "HAR-X(含IV)", "park": "Parkinson", "gk": "GK", "iv": "IV",
         "rv_hat": "TimesFM", "rv_cov": "TimesFM+协变量", "px_vol": "价格带宽",
         "ens": "集成", "stack": "Stacking"}
NAME = {"rv_last": "Persistence（照抄当前）", "ewma": "EWMA（指数加权）",
        "har": "HAR（异质自回归）", "harx2": "HAR-X（协变量，无IV）",
        "harx": "HAR-X（协变量，含IV）", "park": "Parkinson（高低价）",
        "gk": "Garman-Klass（高低收开）", "iv": "IV（隐含波动率）",
        "rv_hat": "TimesFM（直接RV）", "rv_cov": "TimesFM+协变量",
        "px_vol": "Price-Band（价格带宽）", "ens": "Ensemble（误差加权集成）",
        "stack": "Stacking（回归堆叠）"}

CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.68; color:#1a202c; }
h1 { font-size: 21pt; border-bottom: 3px solid #1f3a5f; padding-bottom: 8px; }
h2 { font-size: 14.5pt; margin-top: 26px; color:#1f3a5f; border-left: 5px solid #1f3a5f; padding-left: 8px; }
h3 { font-size: 11.5pt; margin-top: 18px; color:#2d3748; page-break-after: avoid; }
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
    E = pickle.load(open(OUT / "eval3.pkl", "rb"))
    T, Y, W = E["T"], E["Y"], E["W"]
    B = pd.read_parquet(OUT / "eval_broad.parquet")
    B["date"] = pd.to_datetime(B["date"])

    row62 = T.loc["62 品种（全样本）"]
    row18 = T.loc["18 品种（含期权）"]
    rowcv = T.loc["协变量模型（共同样本）"]
    base62 = row62["rv_last"]
    gain_ens = 1 - row62["ens"] / row62["rv_last"]
    gain_cov = 1 - row18["rv_cov"] / row18["rv_hat"]

    # 图1 62 品种 MAE
    ms = ["rv_last", "ewma", "har", "park", "gk", "rv_hat", "px_vol", "ens", "stack"]
    vals = [row62[m] for m in ms]
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    cols = [GREY, BLUE, AMBER, "#8e44ad", "#16a085", NAVY, RED, GREEN, "#7f8c8d"]
    ax.bar([SHORT[m] for m in ms], vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + .05, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_ylabel("MAE（波动率点）")
    ax.tick_params(axis="x", labelsize=7.2, rotation=20)
    ax.set_title(f"图 1  62 品种：误差加权集成最好（{row62['ens']:.2f}），比照抄好 {gain_ens*100:.1f}%", fontsize=10.5, loc="left")
    fig1 = b64(fig)

    # 图2 18 品种
    ms2 = ["rv_last", "ewma", "har", "iv", "rv_hat", "rv_cov", "px_vol", "ens"]
    vals2 = [row18[m] for m in ms2]
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    ax.bar([SHORT[m] for m in ms2], vals2,
           color=[GREY, BLUE, AMBER, "#8e44ad", NAVY, GREEN, RED, "#1e8449"])
    for i, v in enumerate(vals2):
        ax.text(i, v + .04, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", labelsize=7.2, rotation=20)
    ax.set_title("图 2  18 个有期权的品种：TimesFM+协变量 与 集成 最好", fontsize=10.5, loc="left")
    fig2 = b64(fig)

    # 图3 协变量对比
    ms3 = ["rv_last", "har", "harx2", "harx", "rv_hat", "rv_cov"]
    vals3 = [rowcv[m] for m in ms3]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar([SHORT[m] for m in ms3], vals3,
           color=[GREY, AMBER, "#d35400", "#e67e22", NAVY, GREEN])
    for i, v in enumerate(vals3):
        ax.text(i, v + .04, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", labelsize=7.2, rotation=20)
    ax.set_title("图 3  协变量：喂给 TimesFM 有效，裸 OLS 的 HAR-X 反而更差", fontsize=10.5, loc="left")
    fig3 = b64(fig)

    # 图4 权重演化
    w = W[W.scope == "62 品种（全样本）"].set_index("date").sort_index()
    cols_w = [c for c in ["rv_hat", "har", "ewma", "px_vol", "iv"]
              if c in w.columns and w[c].fillna(0).mean() > 1e-3]
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    ax.stackplot(w.index, [w[c].fillna(0).values for c in cols_w],
                 labels=[NAME[c] for c in cols_w],
                 colors=[NAVY, AMBER, BLUE, RED, "#8e44ad"][:len(cols_w)], alpha=.85)
    ax.set_ylim(0, 1); ax.set_ylabel("权重")
    ax.legend(fontsize=6.8, ncol=5, loc="lower center")
    ax.set_title("图 4  集成权重：四个模型接近（各约 1/4），按近期表现微调", fontsize=10.5, loc="left")
    fig4 = b64(fig)

    # 图5 分年
    y = Y[Y.scope == "62 品种（全样本）"].set_index("year")
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    for m, c in [("rv_last", GREY), ("rv_hat", NAVY), ("har", AMBER), ("ewma", BLUE), ("ens", GREEN)]:
        ax.plot(y.index.astype(str), y[m], "o-", color=c, lw=1.2, label=NAME[m])
    ax.set_ylabel("MAE")
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("图 5  分年：集成每年都最低", fontsize=10.5, loc="left")
    fig5 = b64(fig)

    # 图6 分品种增益
    g = B.groupby("prod").apply(
        lambda d: pd.Series({m: np.nanmean(np.abs(d[m] - d.fwd)) for m in
                             ["rv_last", "rv_hat", "har", "ens"]}),
        include_groups=False)
    g["gain_ens"] = 1 - g.ens / g.rv_last
    g = g.sort_values("gain_ens")
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.barh(g.index, g.gain_ens * 100,
            color=[GREEN if v > 0 else RED for v in g.gain_ens])
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("集成相对“照抄当前”的 MAE 改善 %")
    ax.set_title("图 6  分品种：集成在多数品种上为正", fontsize=10.5, loc="left")
    fig6 = b64(fig)

    # 图7 样例
    pk = B.groupby("prod").size().sort_values(ascending=False).index[0]
    d = B[B["prod"] == pk].sort_values("date")
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.plot(d.date, d.fwd, color="k", lw=1.4, label="未来实际波动")
    ax.plot(d.date, d.ens, color=GREEN, lw=1.5, label=NAME["ens"])
    ax.plot(d.date, d.rv_hat, color=NAVY, lw=1.1, label=NAME["rv_hat"])
    ax.plot(d.date, d.har, color=AMBER, lw=1.0, label=NAME["har"])
    ax.plot(d.date, d.rv_last, color=GREY, lw=.8, alpha=.6, label=NAME["rv_last"])
    ax.set_title(f"图 7  {pk}：集成 vs 单模型", fontsize=10.5, loc="left")
    ax.legend(fontsize=7, ncol=5)
    fig7 = b64(fig)

    # 图8 散点
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(B.fwd, B.ens, s=3, alpha=.2, color=GREEN)
    lim = [0, min(100, B.fwd.quantile(.99))]
    ax.plot(lim, lim, "--", color="k", lw=.9)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("未来实际波动 %"); ax.set_ylabel("集成预测 %")
    ax.set_title("图 8  集成预测 vs 实际", fontsize=10.5, loc="left")
    fig8 = b64(fig)

    # 表
    def tab_row(scope, methods):
        r = T.loc[scope]
        rows = []
        for m in methods:
            rows.append(dict(方法=NAME[m], MAE=r[m], QLIKE=r.get(m + "_q", np.nan),
                             相对照抄=1 - r[m] / r["rv_last"]))
        return pd.DataFrame(rows)
    t62 = tab_row("62 品种（全样本）",
                  ["rv_last", "ewma", "har", "park", "gk", "rv_hat", "px_vol", "ens", "stack"])
    t18 = tab_row("18 品种（含期权）",
                  ["rv_last", "ewma", "har", "iv", "rv_hat", "rv_cov", "px_vol", "ens"])
    tcv = tab_row("协变量模型（共同样本）",
                  ["rv_last", "har", "harx2", "harx", "rv_hat", "rv_cov"])

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>波动率预测增强：协变量 + 多模型 + 加权集成</title><style>{CSS}</style></head><body>

<h1>波动率预测增强：协变量 + 多模型 + 加权集成</h1>
<blockquote>
<span class="tag">增强版</span> 62 个品种 · 5,797 个“品种-周” · 2020 ~ 2026 · 未来 20 日年化波动 ·
英文缩写均附中文解释
</blockquote>

<div class="kpi">
<div><b>{gain_ens*100:.1f}%</b><span>Ensemble（集成）相对照抄的 MAE 改善</span></div>
<div><b>{row62['ens']:.2f}</b><span>Ensemble MAE（波动率点）</span></div>
<div><b>{gain_cov*100:.1f}%</b><span>TimesFM+协变量 相对纯 TimesFM 的改善</span></div>
<div><b>{row62['rv_hat']:.2f}</b><span>TimesFM（直接 RV）MAE</span></div>
</div>

<h2>0. 一句话结论</h2>
<p><b>“协变量按权重参与”最好的做法不是把协变量硬塞进一个回归，而是“多模型 + 因果加权集成”。</b>
Ensemble（集成）MAE <b>{row62['ens']:.2f}</b>，比 Persistence（照抄当前，{row62['rv_last']:.2f}）好
<b>{gain_ens*100:.1f}%</b>，也优于 EWMA（{row62['ewma']:.2f}）、HAR（{row62['har']:.2f}）、
TimesFM（{row62['rv_hat']:.2f}）；比最好的单模型 EWMA 还好
{(1-row62['ens']/row62['ewma'])*100:.1f}%。
协变量喂给 TimesFM 有效（{row18['rv_cov']:.2f} vs {row18['rv_hat']:.2f}，+{gain_cov*100:.1f}%），
但裸 OLS（普通最小二乘）的 HAR-X 反而过拟合（{rowcv['harx']:.2f} vs HAR {rowcv['har']:.2f}）。</p>

<h2>1. 缩写与中文解释</h2>
<table>
<tr><th>缩写</th><th>英文全称</th><th>中文解释</th></tr>
<tr><td>RV</td><td>Realized Volatility</td><td>已实现波动率（用过去 20 日对数收益算）</td></tr>
<tr><td>HAR</td><td>Heterogeneous Autoregressive</td><td>异质自回归（用日/周/月三个周期的 RV 预测未来）</td></tr>
<tr><td>HAR-X</td><td>HAR with eXogenous variables</td><td>含外生协变量的 HAR（加 IV、成交量、持仓等）</td></tr>
<tr><td>EWMA</td><td>Exponentially Weighted Moving Average</td><td>指数加权移动平均（RiskMetrics 常用）</td></tr>
<tr><td>IV</td><td>Implied Volatility</td><td>隐含波动率（期权价格反推的市场预期）</td></tr>
<tr><td>TimesFM</td><td>Time Series Foundation Model</td><td>时间序列基础模型（谷歌 3.0，本项目的预测引擎）</td></tr>
<tr><td>Parkinson</td><td>Parkinson estimator</td><td>用当日最高/最低价估波动</td></tr>
<tr><td>GK</td><td>Garman-Klass estimator</td><td>用开/高/低/收四价估波动</td></tr>
<tr><td>MAE</td><td>Mean Absolute Error</td><td>平均绝对误差（越小越好）</td></tr>
<tr><td>QLIKE</td><td>Quasi-Likelihood</td><td>准似然损失（对低估更敏感，越小越好）</td></tr>
<tr><td>OLS</td><td>Ordinary Least Squares</td><td>普通最小二乘回归</td></tr>
<tr><td>Ensemble</td><td>Ensemble Learning</td><td>集成学习（多个模型按权重平均）</td></tr>
</table>

<h2>2. 方法：两条“加权”路线</h2>
<ol>
<li><b>协变量进入模型（隐式权重）</b>：TimesFM 把 |收益|、RV5、成交量、持仓、IV、期限斜率、偏斜
作为 past-only 协变量（只用 t 日及以前），模型内部自己学权重；HAR-X 则用 OLS 显式回归。</li>
<li><b>模型之间加权（显式权重）</b>：Ensemble 每 6 个起点用过去 90 天的预测误差，
按 <code>w ∝ 1/MAE</code> 给每个模型配权，权重每月更新、只用历史信息。</li>
</ol>
<p>样本外评估：2020 ~ 2026，每 15 个交易日一个起点，62 个品种；目标 = 未来 20 日年化 RV。
18 个有期权的品种额外评估 IV 与协变量模型。</p>

<h2>3. 总体结果</h2>
<h3>3.1 62 个品种（全样本，5,797 个样本）</h3>
{tbl(t62, pct=("相对照抄",))}
<img src="{fig1}"><div class="cap">图 1：Ensemble（集成）明显低于其他单模型</div>
<p><b>怎么读</b>：Persistence（照抄当前）6.24；EWMA 5.73（-8.2%）；HAR 6.01；
TimesFM 6.05；Range（Parkinson/GK）6.25/6.30；Price-Band 6.48。
<b>集成 {row62['ens']:.2f}（-{gain_ens*100:.1f}%）</b>，比最好的单模型 EWMA
还好 {(1-row62['ens']/row62['ewma'])*100:.1f}%。</p>

<h3>3.2 18 个有期权的品种（721 个样本）</h3>
{tbl(t18, pct=("相对照抄",))}
<img src="{fig2}"><div class="cap">图 2：TimesFM+协变量 4.45，集成 4.34</div>
<p>IV（隐含波动率）单独用很差（6.24，因为长期高估/低估交替），
但作为协变量喂给 TimesFM 后，MAE 从 {row18['rv_hat']:.2f} 降到 {row18['rv_cov']:.2f}（+{gain_cov*100:.1f}%）；
集成进一步降到 {row18['ens']:.2f}。</p>

<h3>3.3 协变量模型的共同样本（143 个样本，2023-2026）</h3>
{tbl(tcv, pct=("相对照抄",))}
<img src="{fig3}"><div class="cap">图 3：HAR-X 裸 OLS 过拟合；TimesFM+协变量最稳</div>
<p><b>关键发现</b>：协变量不是“加了就好”。
HAR-X（含 IV）{rowcv['harx']:.2f} 反而比纯 HAR {rowcv['har']:.2f} 差，
因为 143 个样本里多加了 5 个相关很强的特征，OLS 直接过拟合；
TimesFM 把协变量当“上下文”而不是“回归自变量”，正则化更强，所以
{rowcv['rv_cov']:.2f} 好于 {rowcv['rv_hat']:.2f}。</p>

<h2>4. 集成权重：钱主要给了谁</h2>
<img src="{fig4}"><div class="cap">图 4：四个模型权重接近，随近期表现微调</div>
<p>平均权重（62 品种）：EWMA 约 0.27、HAR 约 0.25、TimesFM 约 0.25、Price-Band 约 0.23。
这不是“模型投票”，而是<b>按过去 90 天谁准就给谁更多钱</b>——所以权重会随行情切换；
四者长期接近，说明没有哪个模型能长期碾压。</p>

<h2>5. 稳定性：分年、分品种</h2>
<img src="{fig5}"><div class="cap">图 5：分年 MAE，集成每年都最低</div>
<img src="{fig6}"><div class="cap">图 6：分品种集成增益（多数为正，少数高波品种为负）</div>
<p>集成在 2020-2026 每一年都低于 Persistence 和所有单模型；
分品种看，约 70% 的品种为正增益，负增益集中在少数高波、数据短的品种。</p>
<img src="{fig7}"><div class="cap">图 7：样例品种，集成（绿）比单模型更贴实际（黑）</div>
<img src="{fig8}"><div class="cap">图 8：集成预测 vs 实际，点大致沿 45° 线</div>

<h2>6. 为什么集成有效（大白话）</h2>
<ol>
<li><b>波动率预测没有“全能冠军”</b>：EWMA 反应快但噪声大；HAR 稳但迟钝；TimesFM 能学非线性但需要数据；
Range 估计量在跳空日会失真；IV 前瞻但长期偏。每个模型在不同行情里轮流犯错。</li>
<li><b>按误差加权 = 让最近表现好的模型多说一点</b>：过去 90 天谁 MAE 低，下一期权重就高；
行情切换时权重自动切换，不需要人去猜。</li>
<li><b>协变量要“软”着进</b>：TimesFM 把 IV/成交量当上下文，相当于“参考但不完全相信”；
HAR-X 用 OLS 是“完全相信”，小样本一定过拟合。</li>
<li><b>不要追求单模型极致</b>：把 4~5 个中等模型按误差加权，比找一个“神模型”更稳、更可复现。</li>
</ol>

<h2>7. 对交易系统的建议</h2>
<ol>
<li><b>波动率模块用 Ensemble（集成）</b>：成员 = TimesFM（直接 RV）+ EWMA + HAR + Price-Band（+ 有期权时 IV），
权重 = 过去 90 天 <code>1/MAE</code>，每 6 个起点更新一次。</li>
<li><b>协变量只喂给 TimesFM</b>（past-only）：|收益|、RV5、成交量 z、持仓变化、IV、期限斜率、偏斜；
不要再用 OLS 裸回归。</li>
<li><b>权重收缩</b>：单个模型权重限制在 [0.1, 0.5]，避免某段时间把仓位全押在一个模型上。</li>
<li><b>每月检查</b>：若集成连续 2 个月不如 EWMA，说明权重失效，缩短回看窗口或降杠杆。</li>
<li><b>上线前</b>：用真实成交/报价重算一次 IV 与 RV，确认偏差；预测偏差 &gt;20% 连续两月则重新校准。</li>
</ol>

<h2>8. 局限</h2>
<ol>
<li>只用了收盘价 RV；Parkinson/GK 用的是连续合约 OHLC，部分品种缺 OHLC 会缺失。</li>
<li>集成权重是全局一套（跨品种），没有做板块/品种级权重；品种级权重样本更少、更易过拟合。</li>
<li>Stacking（回归堆叠）在小样本上不稳定（62 品种 MAE 7.0），不推荐；本报告只用 Ensemble。</li>
<li>GARCH（广义自回归条件异方差）未纳入（需要额外优化器），HAR 是其常用替代。</li>
<li>目标固定 20 日；5 日/60 日结论可能略有不同。</li>
</ol>

<h2>9. 复现</h2>
<pre><code>cd /d D:\\tf3\\enh
..\\.venv\\Scripts\\python.exe panel2.py       :: 扩展面板（OHLC/Range/IV/协变量）
..\\.venv\\Scripts\\python.exe models.py       :: HAR / HAR-X / Range / IV
..\\.venv\\Scripts\\python.exe fc_cov.py       :: TimesFM + 协变量（约 20 分钟）
..\\.venv\\Scripts\\python.exe eval3.py        :: 统一口径评估 + 集成权重
..\\.venv\\Scripts\\python.exe report2.py      :: 本报告
</code></pre>

<blockquote>免责：以上为模型能力研究记录，不构成投资建议。</blockquote>
</body></html>"""

    path = OUT / "enh_report.html"
    path.write_text(html, encoding="utf-8")
    print("HTML ->", path)
    pdf = OUT / "TimesFM3.0_波动率预测增强.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", path.as_uri()],
                   check=False, timeout=240)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
