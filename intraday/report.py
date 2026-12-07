"""分钟级试点报告：60 分钟多品种 + ag 15 分钟 Gamma 开关。"""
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

OUT = Path(__file__).resolve().parents[1] / "intraday" / "out"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
NAVY, RED, GREEN, AMBER, GREY, BLUE = "#1f3a5f", "#c0392b", "#1e8449", "#b9770e", "#7f8c8d", "#2874a6"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = .22

CSS = """@page{size:A4;margin:14mm 12mm}body{font-family:"Microsoft YaHei";font-size:10.5pt;line-height:1.68;color:#1a202c}h1{font-size:21pt;border-bottom:3px solid #1f3a5f;padding-bottom:8px}h2{font-size:14.5pt;margin-top:26px;color:#1f3a5f;border-left:5px solid #1f3a5f;padding-left:8px}table{border-collapse:collapse;width:100%;font-size:8.9pt;margin:10px 0 14px}th,td{border:1px solid #cbd5e0;padding:4px 6px}th{background:#edf2f7;text-align:center}td{text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%;max-width:940px;margin:6px 0 2px}.cap{color:#4a5568;font-size:8.8pt;margin:0 0 16px;text-align:center}.note{background:#fffaf0;border:1px solid #f6e05e;border-radius:6px;padding:8px 12px;font-size:9.4pt}.tag{display:inline-block;background:#1f3a5f;color:#fff;padding:1px 7px;border-radius:10px;font-size:8.4pt;margin-right:6px}"""


def b64(f):
    b = io.BytesIO()
    f.savefig(b, format="png", dpi=150, facecolor="white")
    plt.close(f)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def tbl(d, pct=()):
    cs = list(d.columns)
    out = ["<table><tr>" + "".join(f"<th>{c}</th>" for c in cs) + "</tr>"]
    for _, r in d.iterrows():
        cells = []
        for c in cs:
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
    E = pickle.load(open(OUT / "eval60.pkl", "rb"))
    T, B = E["T"], E["B"]
    A = pd.read_parquet(OUT / "ag15_eval.parquet")
    R = pd.read_parquet(OUT / "ag15_fc.parquet")
    R["datetime"] = pd.to_datetime(R["datetime"])

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.0))
    for ax, h in zip(axs, [4, 8]):
        d = T[T.h == h]
        x = np.arange(len(d))
        ax.bar(x, d.mae, color=[GREY, BLUE, AMBER, NAVY, GREEN][:len(d)])
        ax.set_xticks(x, d.method, rotation=15, fontsize=7)
        ax.set_ylabel("MAE（波动率点）")
        ax.set_title(f"未来 {h} 根（约 {h} 小时）", fontsize=9.5)
        for i, v in enumerate(d.mae):
            ax.text(i, v + .1, f"{v:.1f}", ha="center", fontsize=7)
    fig1 = b64(fig)

    B2 = B.sort_values("gain_tf")
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.barh(B2.index, B2.gain_tf * 100,
            color=[GREEN if v > 0 else RED for v in B2.gain_tf])
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("TimesFM 相对照抄的 MAE 改善 %")
    ax.set_title("图 2  60 分钟：TimesFM 分品种增益", fontsize=10.5, loc="left")
    fig2 = b64(fig)

    curves = {
        "TimesFM ±": (R.rv_hat > R.rv_now).astype(int) - (R.rv_hat < R.rv_now).astype(int),
        "EWMA ±": (R.ewma > R.rv_now).astype(int) - (R.ewma < R.rv_now).astype(int),
        "TimesFM long-only": (R.rv_hat > R.rv_now).astype(int),
        "TimesFM short-only": -(R.rv_hat < R.rv_now).astype(int),
    }
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    for (name, sig), c in zip(curves.items(), [NAVY, AMBER, GREEN, BLUE]):
        pnl = sig * (R.fwd - R.rv_now)
        ax.plot(R.datetime, pnl.cumsum(), color=c, lw=1.4, label=name)
    ax.set_ylabel("累计盈亏（波动率点）")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("图 3  ag 15 分钟：Gamma 开关累计盈亏（未扣期权成本）", fontsize=10.5, loc="left")
    fig3 = b64(fig)

    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    x = np.arange(len(A))
    ax.bar(x, A["mean"], color=[GREY, RED, NAVY, AMBER, GREEN, BLUE])
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x, A["name"], rotation=15, fontsize=7)
    ax.set_ylabel("每次信号平均（波动率点）")
    ax.set_title("图 4  ag：每次信号的平均边际", fontsize=10.5, loc="left")
    for i, v in enumerate(A["mean"]):
        ax.text(i, v + (.1 if v >= 0 else -.3), f"{v:.2f}", ha="center", fontsize=7)
    fig4 = b64(fig)

    t60 = T.copy()
    t60.columns = ["未来根数", "方法", "样本", "MAE", "RMSE", "相关", "方向命中"]
    t60 = tbl(t60, pct=("方向命中",))
    ag = A.copy()
    ag.columns = ["策略", "信号数", "累计(点)", "每次(点)", "命中", "夏普", "最大回撤"]
    ag = tbl(ag, pct=("命中",))

    h8 = T[T.h == 8].set_index("method")
    gain_har = 1 - h8.loc["HAR", "mae"] / h8.loc["persistence", "mae"]
    gain_tf = 1 - h8.loc["TimesFM", "mae"] / h8.loc["persistence", "mae"]
    tf = A[A.name == "TimesFM ±"].iloc[0]
    ew = A[A.name == "EWMA ±"].iloc[0]
    al = A[A.name == "always long gamma"].iloc[0]

    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>分钟级试点</title><style>{CSS}</style></head><body>
<h1>分钟级试点：60 分钟多品种 + ag 15 分钟 Gamma 开关</h1>
<blockquote><span class="tag">试点</span> 60 分钟：82 品种 · 7,793 个信号 · 约 4~6 个月｜ag 15 分钟：1 年 · 547 个信号</blockquote>

<h2>0. 一句话结论</h2>
<p><b>60 分钟：不用 TimesFM，HAR（异质自回归）就够了。</b>未来 8 根（约 1 天）HAR 的 MAE 比“照抄当前”好
<b>{gain_har*100:.1f}%</b>，TimesFM 只好了 {gain_tf*100:.1f}%，还输给 HAR；分品种看，除国债 TS（波动率接近 0）外全部为正（{int((B.gain_tf>0).sum())}/{len(B)}）。<br>
<b>15 分钟 ag：信号是真的强，但还没扣成本。</b>TimesFM 的“变吵/变安静”判断，每次信号平均
<b>+{tf['mean']:.2f} 个波动率点</b>、命中 {tf['hit']*100:.0f}%，但这是“波动率点口径”，
要扣 1~2 个点的期权价差才知道能不能做。</p>

<h2>1. 试点一：60 分钟多品种波动预测</h2>
{t60}
<img src="{fig1}"><div class="cap">图 1：两个周期上 HAR 都最好；TimesFM 略好于照抄，但不如 HAR</div>
<img src="{fig2}"><div class="cap">图 2：TimesFM 分品种增益（多数为正，少数为负）</div>
<p><b>怎么读</b>：HAR 用“上一根 / 最近 6 根 / 最近 24 根”三个周期的 RV 做回归，简单、稳、可解释；
TimesFM 的增益主要来自“平滑”，没有额外信息。方向命中率 0.67~0.73，主要来自波动率的均值回复，
不代表能赚钱。</p>

<h2>2. 试点二：ag 15 分钟 Gamma 开关（1 年）</h2>
{ag}
<img src="{fig3}"><div class="cap">图 3：TimesFM ± 与 long-only 的累计盈亏（波动率点）</div>
<img src="{fig4}"><div class="cap">图 4：每次信号平均边际；always long/short 接近 0</div>
<p><b>怎么读</b>：一直做多 gamma 一年只赚 {al['total']:.1f} 个点（几乎为零），一直做空亏同样多；
按 TimesFM 的“变吵/变安静”切换，累计 +{tf['total']:.0f} 点，每次 +{tf['mean']:.2f} 点、命中 {tf['hit']*100:.0f}%。
EWMA 也能做到 +{ew['total']:.0f} 点，说明“信号”大部分是波动率均值回复，不是 TimesFM 独家。</p>
<p class="note"><b>关键提醒</b>：这是“波动率点”的盈亏，不是期权账户盈亏；没扣期权买卖价差、delta 对冲滑点、IV 变动。
真实做的时候，每开平一次至少要扣 <b>1~2 个波动率点</b>。按均值 +{tf['mean']:.2f} 点算，扣 1~2 点后还剩
2.6~3.6 点，理论上有空间；但单品种、1 年样本，且没算 IV，不能直接下结论。</p>

<h2>3. 试点三：要不要买分钟级期权数据？</h2>
<p><b>结论：分两种情况。</b></p>
<ol>
<li><b>如果目标只是“60 分钟波动预测”</b>：<b>不用买</b>。HAR 已经比 TimesFM 好，数据用现在的 60 分钟就够。</li>
<li><b>如果目标是“15 分钟 Gamma 开关/短线期权”</b>：<b>值得做一次小规模付费验证</b>，但要满足三个条件：
① 用 ETF/股指期权（价差 0.3~1 点），不要用商品期权（1~3 点）；
② 先买 3~5 个品种、1 年的 15 分钟期权报价；
③ 用真实 bid/ask + delta 对冲成本回测，扣完成本后每次仍 >1 点，才继续。</li>
</ol>
<p>按目前证据，<b>“买分钟数据 + TimesFM 做商品期权高频套利”不推荐</b>；
“买分钟数据 + HAR/集成做 ETF/股指期权的中短周期”才有性价比。</p>

<h2>4. 下一步（如果继续）</h2>
<ol>
<li>把 ag 15 分钟的信号叠加 <b>IV（隐含波动率）</b>：不是“预测 RV vs 当前 RV”，而是“预测 RV vs IV”，
才是真正可交易的 VRP（波动率风险溢价）。</li>
<li>把 60 分钟试点扩到 <b>ETF/股指期权标的</b>（510050/510300/IO/HO/MO），价差小，成本可控。</li>
<li>先做 <b>1 个月模拟盘</b>（用真实盘口快照），再决定是否买 1 年数据。</li>
</ol>

<h2>5. 数据与局限</h2>
<ul>
<li>60 分钟：82 品种、约 4~6 个月（部分 1 年），来自新浪；样本短，结论是“试点级”。</li>
<li>ag 15 分钟：1 年（2024-04~2025-04），只有收盘价（本地 1 分钟聚合）。</li>
<li>期权分钟数据没有：免费源只有 SSE 当天 241 根；商品期权拿不到。</li>
<li>“波动率点”盈亏未扣期权成本；IV 未参与信号。</li>
</ul>
<blockquote>免责：以上为策略研究记录，不构成投资建议。</blockquote>
</body></html>"""

    p = OUT / "intraday_report.html"
    p.write_text(html, encoding="utf-8")
    print("HTML", p)
    pdf = OUT / "TimesFM3.0_分钟级试点报告.pdf"
    subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                    "--no-pdf-header-footer", p.as_uri()], check=False, timeout=180)
    print("PDF", pdf, pdf.stat().st_size / 1e6 if pdf.exists() else "FAIL")


if __name__ == "__main__":
    main()
