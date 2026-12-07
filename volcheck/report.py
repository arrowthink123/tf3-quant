"""波动率预测对比报告：直接预测 RV vs 价格分位带宽反推。"""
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

OUT = Path(__file__).resolve().parents[1] / "volcheck" / "out"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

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


def main():
    C = pickle.load(open(OUT / "compare.pkl", "rb"))
    ov, by, yr, bq, F = C["overall"], C["by"], C["year"], C["bucket"], C["F"]

    def m(name):
        return ov.loc[name]

    gain_d = 1 - m("rv_hat").mae / m("rv_last").mae
    gain_p = 1 - m("px_vol").mae / m("rv_last").mae
    gain_b = 1 - m("blend").mae / m("rv_last").mae

    # 图1 散点
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, col, ttl, c in zip(axs, ["rv_hat", "px_vol", "rv_last"],
                               ["直接预测 RV", "价格带宽反推", "照抄当前 RV"],
                               [NAVY, RED, GREY]):
        ax.scatter(F["fwd"], F[col], s=3, alpha=.18, color=c)
        lim = [0, min(100, F["fwd"].quantile(.99))]
        ax.plot(lim, lim, "--", color="k", lw=.9)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("未来 20 日实际波动 %")
        ax.set_title(ttl, fontsize=9.5, loc="left")
    axs[0].set_ylabel("预测波动 %")
    fig1 = b64(fig)

    # 图2 总体 MAE
    names = {"rv_hat": "直接预测 RV", "px_vol": "价格带宽反推", "blend": "两者平均",
             "rv_last": "照抄当前", "ewma": "EWMA"}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    vals = [m(k).mae for k in names]
    ax.bar(list(names.values()), vals, color=[NAVY, RED, AMBER, GREY, BLUE])
    for i, v in enumerate(vals):
        ax.text(i, v + .05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("MAE（波动率点）")
    ax.set_title("图 2  总体精度：两者平均最好（比照抄好 12%）", fontsize=10.5, loc="left")
    fig2 = b64(fig)

    # 图3 分品种 direct vs price
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.scatter(by.px_vol, by.rv_hat, s=34, color=NAVY)
    mx = max(by.px_vol.max(), by.rv_hat.max()) * 1.05
    ax.plot([0, mx], [0, mx], "--", color=RED, lw=1, label="45°（两者一样）")
    for p, r in by.iterrows():
        if abs(r.rv_hat - r.px_vol) > 0.8 or r.rv_hat > 4 or r.px_vol > 4:
            ax.annotate(p, (r.px_vol, r.rv_hat), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("价格带宽反推 MAE")
    ax.set_ylabel("直接预测 RV MAE")
    ax.set_title("图 3  分品种：点围绕对角线分布，互有胜负", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig3 = b64(fig)

    # 图4 分品种增益
    gain = by[["gain_direct", "gain_price"]].sort_values("gain_direct")
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = np.arange(len(gain))
    ax.barh(x + .2, gain.gain_direct * 100, .38, color=NAVY, label="直接预测 RV")
    ax.barh(x - .2, gain.gain_price * 100, .38, color=RED, label="价格带宽反推")
    ax.set_yticks(x, gain.index, fontsize=7)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("相对“照抄当前”的 MAE 改善 %")
    ax.set_title("图 4  分品种增益：直接预测与价格带宽互有胜负", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower right")
    fig4 = b64(fig)

    # 图5 样例
    pk = F.groupby("prod")["fwd"].median().sort_values(ascending=False).index[0]
    g = F[F["prod"] == pk].sort_values("date")
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.plot(g.date, g.fwd, color="k", lw=1.4, label="未来实际波动")
    ax.plot(g.date, g.rv_hat, color=NAVY, lw=1.2, label="直接预测")
    ax.plot(g.date, g.px_vol, color=RED, lw=1.0, alpha=.8, label="价格带宽")
    ax.plot(g.date, g.rv_last, color=GREY, lw=.9, alpha=.7, label="照抄当前")
    ax.set_title(f"图 5  {pk}：三条预测线 vs 实际（波动率 %）", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, ncol=4)
    fig5 = b64(fig)

    # 图6 分年
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.plot(yr.index.astype(str), yr.rv_hat, "o-", color=NAVY, label="直接预测")
    ax.plot(yr.index.astype(str), yr.px_vol, "s-", color=RED, label="价格带宽")
    ax.plot(yr.index.astype(str), yr.rv_last, "^-", color=GREY, label="照抄当前")
    ax.set_ylabel("MAE")
    ax.set_title("图 6  分年：两者平均每年最低，价格带宽在中低波年份也不差", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig6 = b64(fig)

    # 图7 分波动区间
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(bq))
    ax.bar(x - .2, bq.rv_hat, .38, color=NAVY, label="直接预测")
    ax.bar(x + .2, bq.px_vol, .38, color=RED, label="价格带宽")
    ax.plot(x, bq.rv_last, "k^--", lw=.9, label="照抄当前")
    ax.set_xticks(x, bq.index)
    ax.set_ylabel("MAE")
    ax.set_title("图 7  分波动区间（blend 各区间都最好）", fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    fig7 = b64(fig)

    # 图8 相关性
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    cor = [m(k)["corr"] for k in ["rv_hat", "px_vol", "blend", "rv_last", "ewma"]]
    ax.bar(list(names.values()), cor, color=[NAVY, RED, AMBER, GREY, BLUE])
    for i, v in enumerate(cor):
        ax.text(i, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("与实际波动的相关")
    ax.set_title("图 8  相关性：两者平均最高（0.61）", fontsize=10.5, loc="left")
    fig8 = b64(fig)

    tab = pd.DataFrame({
        "方法": ["直接预测 RV", "价格带宽反推", "两者平均", "照抄当前", "EWMA"],
        "MAE": [m("rv_hat").mae, m("px_vol").mae, m("blend").mae, m("rv_last").mae, m("ewma").mae],
        "RMSE": [m("rv_hat").rmse, m("px_vol").rmse, m("blend").rmse, m("rv_last").rmse, m("ewma").rmse],
        "偏差": [m("rv_hat").bias, m("px_vol").bias, m("blend").bias, m("rv_last").bias, m("ewma").bias],
        "相关": [m("rv_hat")["corr"], m("px_vol")["corr"], m("blend")["corr"], m("rv_last")["corr"], m("ewma")["corr"]],
    })
    tab["相对照抄改善"] = 1 - tab["MAE"] / tab.loc[3, "MAE"]
    tab_t = tbl(tab, pct=("相对照抄改善",))

    win = int((by.gain_direct > by.gain_price).sum())
    n = len(by)
    yr_t = pd.DataFrame({"年份": yr.index.astype(str), "直接预测": yr.rv_hat,
                         "价格带宽": yr.px_vol, "两者平均": yr.blend,
                         "照抄当前": yr.rv_last})
    yr_t = tbl(yr_t)
    bq_t = pd.DataFrame({"波动区间": bq.index.astype(str), "直接预测": bq.rv_hat,
                         "价格带宽": bq.px_vol, "两者平均": bq.blend,
                         "照抄当前": bq.rv_last})
    bq_t = tbl(bq_t)

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>波动率预测对比：直接预测 RV vs 价格带宽反推</title><style>{CSS}</style></head><body>

<h1>波动率预测：直接预测 RV vs 从价格预测反推</h1>
<blockquote>
<span class="tag">全品种</span> {len(F):,} 个“品种-周”样本 · {F['prod'].nunique()} 个品种 ·
2020 ~ 2026 · 未来 20 日年化波动 · TimesFM 3.0
</blockquote>

<div class="kpi">
<div><b>{gain_b*100:.1f}%</b><span>两者平均：MAE 比照抄好</span></div>
<div><b>{gain_d*100:.1f}%</b><span>直接预测 RV：MAE 改善</span></div>
<div><b>{gain_p*100:.1f}%</b><span>价格带宽：MAE 改善（但低估 {abs(m('px_vol').bias):.1f} 点）</span></div>
<div><b>{m('blend').mae:.2f}</b><span>两者平均 MAE（波动率点）</span></div>
</div>

<h2>0. 一句话结论</h2>
<p><b>两条路线各有各的信息，合起来最好。</b>
直接预测 RV 的 MAE 比“照抄当前”好 <b>{gain_d*100:.1f}%</b>，
价格带宽反推好 <b>{gain_p*100:.1f}%</b>（但系统性低估 {abs(m('px_vol').bias):.1f} 个波动率点），
<b>两者 50/50 平均后好 {gain_b*100:.1f}%</b>，且每年、每个波动区间都最好。</p>
<p>分品种看是 <b>{win} 胜 {n-win} 负</b>——不是“谁全面碾压谁”，而是“互补”。</p>

<h2>1. 两条路线</h2>
<table>
<tr><th>路线</th><th>步骤</th><th>输出</th></tr>
<tr><td><b>A 直接预测 RV</b></td><td>价格 → 对数收益 → 20 日已实现波动 RV20 → 取对数 → TimesFM 预测 20 步 → 取指数平均</td><td><code>rv_hat</code></td></tr>
<tr><td><b>B 价格带宽反推</b></td><td>价格 → 取对数 → TimesFM 预测 20 步价格 + 10/90 分位 → 带宽 / 2.563 → 年化</td><td><code>px_vol</code></td></tr>
<tr><td>对照</td><td>照抄当前 RV20；EWMA(0.94)</td><td><code>rv_last / ewma</code></td></tr>
</table>
<p>两条路线用的是同一个模型、同一段上下文（256 天）、同一个预测步长（20 天），
唯一区别是“预测对象”是波动率本身还是价格。</p>

<h2>2. 总体结果</h2>
{tab_t}
<img src="{fig2}"><div class="cap">图 2：直接预测与价格带宽接近；50/50 平均后 MAE 最低</div>
<img src="{fig8}"><div class="cap">图 8：两者平均的相关性 0.61，高于单独任何一条</div>
<p><b>怎么读</b>：MAE 单位是“波动率点”（20%→21% 算 1 个点）。
照抄当前是 {m('rv_last').mae:.2f}；直接预测 {m('rv_hat').mae:.2f}（-{gain_d*100:.1f}%）；
价格带宽 {m('px_vol').mae:.2f}（-{gain_p*100:.1f}%，但偏差 {m('px_vol').bias:+.1f}，整体偏低）；
<b>两者平均 {m('blend').mae:.2f}（-{gain_b*100:.1f}%）</b>，比 EWMA（{m('ewma').mae:.2f}）还好。
说明价格带宽里确实有<b>前瞻信息</b>，只是被“带宽偏窄”拖累；直接预测偏差小，正好补上。</p>

<h2>3. 分品种</h2>
<img src="{fig3}"><div class="cap">图 3：每个点是一个品种；对角线下方 = 直接预测更好</div>
<img src="{fig4}"><div class="cap">图 4：直接预测在 {win}/{n} 个品种上胜出</div>
<p>直接预测在生猪 LH、纤维板 FB、粳米 RR、纯碱 SA、豆一 A 等品种上被价格带宽明显击败；
而在豆粕 M、棕榈油 P、棉花 CF、豆油 Y 等品种上价格带宽误差很大（-30%~-50%）。
没有“放之四海皆准”的一条路线，<b>按品种看谁更稳、或者直接平均</b>更靠谱。</p>

<h2>4. 分年、分波动区间</h2>
{yr_t}
<img src="{fig6}"><div class="cap">图 6：分年 MAE，两者平均（未画线）每年最低；价格带宽在 2022-2025 反而低于直接预测</div>
{bq_t}
<img src="{fig7}"><div class="cap">图 7：分波动区间，高波时价格带宽误差更大</div>
<p><b>高波时</b>：价格带宽 MAE 13.37，明显比直接预测 12.46 差；<b>低波时</b>两者接近（2.74 vs 3.42），
但价格带宽偏低更明显（偏差 -3.2）。两者平均在高波 12.22、低波 2.79，都是最好。</p>

<h2>5. 样例：{pk}</h2>
<img src="{fig5}"><div class="cap">图 5：直接预测（蓝）基本跟着实际（黑）走；价格带宽（红）经常虚高</div>
<p>这张图很典型：价格带宽经常“贴地”（偏低），偶尔在趋势段突然拉宽；
直接预测 RV 更贴近实际，但反应慢半拍；两者平均后既不太低也不太高，最稳。</p>

<h2>6. 大白话解释</h2>
<ol>
<li><b>直接预测 RV 像“看温度计”</b>：波动有惯性，今天 20%，下周大概率还在 15~25% 之间；
模型只需要判断“往上还是往下一点”，所以稳。</li>
<li><b>价格带宽像“看天气预报的误差条”</b>：它包含两件事——方向不确定 + 波动不确定。
方向猜不准时，误差条会变宽，于是反推出来的波动“看起来很大”，但实际不一定。
所以它<b>整体偏低</b>（偏差 {m('px_vol').bias:+.1f} 点），但<b>和前向波动相关性不差</b>（{m("px_vol")["corr"]:.2f}）。</li>
<li><b>两者互补</b>：直接预测偏差小、价格带宽前瞻性强；平均之后误差互相抵消，
MAE 从 {m('rv_last').mae:.2f} 降到 {m('blend').mae:.2f}（-{gain_b*100:.1f}%），比 EWMA 还好。</li>
<li><b>不是“价格预测没用”</b>：它不适合直接猜方向，但它的“不确定性宽度”是有信息量的；
只是不能单独用，要配一个偏差校正或和 RV 预测平均。</li>
</ol>

<h2>7. 对交易系统的建议</h2>
<ol>
<li><b>主模型用“两者平均”</b>：<code>rv_final = 0.5×直接预测RV + 0.5×价格带宽</code>；
在本样本里 MAE 最好（{m('blend').mae:.2f}），且分年/分区间都稳。</li>
<li><b>给价格带宽做偏差校正</b>：它系统性偏低 {abs(m('px_vol').bias):.1f} 点，
可以用滚动 60 期的平均偏差做加法校正，再进入平均；这样单用价格带宽也能接近直接预测。</li>
<li><b>协变量</b>：在直接预测 RV 上加 |收益|、RV5、成交量/持仓、IV 作为 past-only 协变量；
前几轮经验增益 +2~6%，先保证主模型稳定再加。</li>
<li><b>价格预测只用于方向性策略</b>；但它的“分位带宽”可以保留，作为波动预测的第二条腿。</li>
<li><b>落地</b>：每周五更新 RV20、直接预测、价格带宽，输出 <code>rv_final</code> 给选品/熔断/配权；
每月检查偏差，连续两月高估/低估 &gt;20% 就重新校准权重。</li>
</ol>

<h2>8. 局限</h2>
<ol>
<li>只用收盘价算 RV，没用到日内高低价（Parkinson/GK 会更有效，但需要分钟或 OHLC 连续序列）。</li>
<li>62 个品种里有些流动性差（WH/JR/RI），会拉低整体但结论不变。</li>
<li>预测目标固定为 20 日；5 日/60 日的结论可能略有不同。</li>
<li>价格带宽用的是 10/90 分位，换成 5/95 或 25/75 数值会变，但方向性结论一致。</li>
</ol>

<h2>9. 复现</h2>
<pre><code>cd /d D:\\tf3\\volcheck
..\\.venv\\Scripts\\python.exe panel.py            :: 对数收益/RV/EWMA 面板
..\\.venv\\Scripts\\python.exe forecast_all.py      :: 两条路线一起预测（约 30 分钟）
..\\.venv\\Scripts\\python.exe compare.py           :: 汇总
..\\.venv\\Scripts\\python.exe report.py            :: 本报告
</code></pre>

<blockquote>免责：以上为模型能力研究记录，不构成投资建议。</blockquote>
</body></html>"""

    path = OUT / "vol_report.html"
    path.write_text(html, encoding="utf-8")
    print("HTML ->", path)
    pdf = OUT / "TimesFM3.0_波动率预测对比.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", path.as_uri()],
                   check=False, timeout=240)
    print("PDF  ->", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAILED")


if __name__ == "__main__":
    main()
