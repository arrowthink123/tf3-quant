"""股指对冲（cs）增强：三个方案与回测 —— PDF 报告（2026-12-05）。

读 tf_leg_lab/out/csenh/*（cs_enh.py 生成），输出
    报告归档_20261205_股指增强三方案/
        00_股指增强三方案.pdf  +  figs/p*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

BASE = Path(__file__).resolve().parents[1]
O = BASE / "tf_leg_lab" / "out" / "csenh"
ARC = BASE / "报告归档_20261205_股指增强三方案"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

S = json.load(open(O / "cs_stats.json", encoding="utf-8"))
RES, ENV, DEC, SW = S["res"], S["env"], S["decomp"], S["switches"]
REJ, INTEG = S["rej"], S["integ"]
YEAR = pd.read_csv(O / "cs_yearly.csv", index_col=0)
MONTH = pd.read_csv(O / "cs_monthly.csv", index_col=0, parse_dates=True)
LEGS = pd.read_csv(O / "cs_legs.csv", index_col=0, parse_dates=True)
HH = pd.read_csv(O / "cs_h.csv", index_col=0, parse_dates=True)
NAV = pd.read_csv(O / "cs_nav.csv", index_col=0, parse_dates=True)
SENS = pd.read_csv(O / "cs_sens.csv")
A4 = (8.27, 11.69)
C = {"A 纯指增": "#8e44ad", "B 严格中性": "#2c7fb8", "C 趋势半中性": "#c0392b",
     "0 中证1000 指数": "#95a5a6"}
SH = {"A 纯指增": "A 纯指增", "B 严格中性": "B 严格中性", "C 趋势半中性": "C 趋势半中性",
      "0 中证1000 指数": "中证1000 指数"}


# ---------------------------------------------------------------- 版式
def _tok(t):
    buf = ""
    for ch in t:
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）「」《》—…·%":
            if buf:
                yield buf
                buf = ""
            yield ch
        elif ch.isspace():
            if buf:
                yield buf
                buf = ""
            yield ""
        else:
            buf += ch
    if buf:
        yield buf


def wrap(t, width=96):
    lines = []
    for para_ in str(t).replace("**", "").replace("`", "").split("\n"):
        cur, w = "", 0
        for tk in _tok(para_):
            tw = 0 if tk == "" else sum(2 if ord(c) > 0x2E80 else 1 for c in tk)
            if w + tw > width and cur:
                lines.append(cur)
                cur, w = "", 0
            if tk == "":
                if cur:
                    cur += " "
                    w += 1
                continue
            cur += tk
            w += tw
        if cur:
            lines.append(cur)
    CL = "。，、；：）」』%"
    out = []
    for ln in lines:
        if out:
            k = 0
            while k < len(ln) and ln[k] in CL:
                k += 1
            if k:
                out[-1] += ln[:k]
                ln = ln[k:]
        if ln.strip():
            out.append(ln)
    return out


def page(pdf, title=None, sub=None):
    fig = plt.figure(figsize=A4)
    if title:
        fig.text(0.06, 0.955, title, fontsize=15, weight="bold", va="top")
    if sub:
        fig.text(0.06, 0.918, sub, fontsize=9.2, color="#555", va="top")
    fig.text(0.5, 0.022, "股指增强三方案 · 中证1000 篮子（cs1000）× IM 对冲 · 2022-08~2026-11 · 不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=8.8, lh=1.55, width=104, gap=1.0):
    for kind, txt in blocks:
        if kind == "h":
            fig.text(x, y, txt, fontsize=size + 1.5, weight="bold", va="top")
            y -= 0.031
            continue
        for ln in wrap(txt, width):
            fig.text(x, y, ln, fontsize=size, color="#222", va="top")
            y -= (size * lh) / 720 * 0.75 + 0.0015
        y -= 0.007 * gap
    return y


def table(fig, x, y, rows, colw, aligns=None, size=7.4, linepad=0.0128):
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27
    yy = y
    for i, row in enumerate(rows):
        cells, mx = [], 1
        for j, cell in enumerate(row):
            lines = wrap(str(cell), max(4, int(colw[j] / unit) - 1))
            cells.append(lines)
            mx = max(mx, len(lines))
        h = mx * linepad
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5", edgecolor="none"))
        cx = x
        for j, lines in enumerate(cells):
            xx = (cx + 0.011 if j > 0 else cx) if aligns[j] == "l" else cx + colw[j] - 0.006
            for k, ln in enumerate(lines):
                fig.text(xx, yy - 0.002 - k * linepad, ln, fontsize=size,
                         ha="right" if aligns[j] == "r" else "left", va="top",
                         weight="bold" if i == 0 else "normal")
            cx += colw[j]
        yy -= h + 0.0045
    return yy


def ticks(ax, y=1):
    ax.xaxis.set_major_locator(mdates.YearLocator(y))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)


def f2(v, n=2):
    return f"{v:.{n}f}".replace("-0.00", "0.00")


# ---------------------------------------------------------------- 1 封面
def p1(pdf):
    fig = page(pdf)
    a, b, c = RES["A 纯指增"], RES["B 严格中性"], RES["C 趋势半中性"]
    fig.text(0.06, 0.930, "股指增强：三个方案与回测", fontsize=24, weight="bold", va="top")
    fig.text(0.06, 0.880, "我们的 cs 只赚 6.75%，私募的指增/中性是怎么做的？", fontsize=14.5, va="top", color="#c0392b")
    fig.text(0.06, 0.838,
             f"样本 {ENV['start']} ~ {ENV['end']}（{ENV['days']} 个交易日，4.05 年）· 中证1000 同期 "
             f"{ENV['index_ret']:+.1f}%（年化 −2.2%）、波动 {ENV['index_vol']:.1f}%\n"
             f"篮子 = cs1000 缓冲带 80% 的 340 只（β {DEC['beta']:.2f}、与指数相关 {DEC['corr_index']:.3f}）；"
             f"对冲 = IM 主力，年化基差均值 {ENV['basis_mean']:.1f}%", fontsize=9.6, va="top", color="#444",
             linespacing=1.7)
    fig.text(0.06, 0.775, "报告日期 2026-12-05　代码 tf_leg_lab/cs_enh.py + cs_enh_report.py　本金 1000 万",
             fontsize=8.2, color="#777", va="top")

    rows = [["方案", "做法", "年化", "波动", "最大回撤", "Calmar", "Sharpe", "一句话"]]
    rows.append(["A 纯指增", "满仓篮子、不对冲", f"{f2(a['cagr'])}%", f"{f2(a['vol'])}%", f"{f2(a['mdd'])}%",
                 f2(a["calmar"]), f2(a["sharpe"]), "私募指增的形态，但 beta 决定生死"])
    rows.append(["B 严格中性", "满仓篮子 + 100% IM 空头", f"{f2(b['cagr'])}%", f"{f2(b['vol'])}%",
                 f"{f2(b['mdd'])}%", f2(b["calmar"]), f2(b["sharpe"]), "现行 cs：稳，但被贴水锁死"])
    rows.append(["C 趋势半中性", "篮子在 MA250 上只空一半", f"{f2(c['cagr'])}%", f"{f2(c['vol'])}%",
                 f"{f2(c['mdd'])}%", f2(c["calmar"]), f2(c["sharpe"]), "本期最好，但 4 年只换挡 2 次"])
    y = table(fig, 0.06, 0.735, rows,
              [0.135, 0.19, 0.058, 0.058, 0.072, 0.055, 0.055, 0.28],
              ["l", "l", "r", "r", "r", "r", "r", "l"], size=7.4)

    boxes = [
        ("① 我们的 cs 并不差，是被「贴水」吃掉了 3.2pp",
         f"篮子本身 4 年 {f2(DEC['basket'])}%/年（指数 {ENV['index_ret']:+.1f}% → 选股 alpha 约 +7pp），"
         f"空 IM 付掉 {f2(DEC['hedge'])}%/年、交易成本 {f2(DEC['cost'])}%，最后剩 {f2(DEC['neutral'])}%。\n"
         f"IM 年化基差中位 {ENV['basis_median']:.1f}%（{ENV['basis_neg']:.0f}% 的交易日是贴水）—— 这就是中性策略的天花板。"),
        ("② 大私募的三条路：把 beta 卖给客户、把 alpha 做厚、把成本压低",
         "指增（赚 beta + alpha，波动 20%+）、中性（只赚 alpha，波动 8~10%）、以及各种「增强」（T0/打新/期权/贴水）。\n"
         "我们用同一个篮子把前两条路 + 一条「半中性」都测了；后两条（T0、打新）没有数据，不能装作测过。"),
        ("③ 最好的方案是 C：趋势半中性 9.17% / Calmar 1.15，但要打个大折扣",
         f"指数站上 MA250 时只空 50%、跌破后回到 100%。4 年只换挡 {len(SW)} 次（2024-10-08 降到 0.5、2026-08-03 回到 1.0），"
         "本质是 2 次判断的运气。\n参数从 MA250 挪到 MA150，年化立刻掉到 6.8%（比 B 还差）—— 所以只能当「可选的软调节」，不能当核心逻辑。"),
        ("④ 靠「换对冲工具」或「卖期权」都救不了",
         f"基差择时（贴水深就少对冲）→ {f2(REJ['D 基差择时']['cagr'])}%/Calmar {f2(REJ['D 基差择时']['calmar'])}（比 B 差）；"
         f"叠加卖 MO put → {f2(REJ['E 中性+卖MO put(30%)']['cagr'])}%/Calmar {f2(REJ['E 中性+卖MO put(30%)']['calmar'])}。\n"
         "原因：贴水最深的时候正是市场最差的时候，少对冲等于在最差的时候加 beta；而卖指数 put 在 2026 是纯亏。"),
    ]
    yy = 0.585
    for t, bb in boxes:
        fig.patches.append(plt.Rectangle((0.06, yy - 0.098), 0.88, 0.102, transform=fig.transFigure,
                                         facecolor="#f7f9fc", edgecolor="#dde4ee"))
        fig.text(0.072, yy - 0.010, t, fontsize=9.2, weight="bold", va="top", color="#1a3b5d")
        fig.text(0.072, yy - 0.037, bb, fontsize=8.0, va="top", color="#333", linespacing=1.7)
        yy -= 0.112

    z = 0.145
    for ln in wrap(f"一句话：我们的 cs 不是「策略差」，而是「alpha 只有 7pp、贴水要 10pp」—— "
                   f"这是市场结构给的，不是调参能解决的。真要提上去只有两条路：把 alpha 做厚（模型/因子）、"
                   f"或者把 beta 卖出一点（方案 C）。", 98):
        fig.text(0.06, z, ln, fontsize=9.0, color="#7b241c", va="top")
        z -= 0.024
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 2 私募怎么做
def p2(pdf):
    fig = page(pdf, "先说清楚：大私募的「股指增强」到底有哪几种",
               "同一个 alpha，装进不同的壳，收益/回撤/容量完全不同；我们只能测有数据的那几种")
    rows = [["打法", "怎么做", "赚什么钱", "典型波动", "我们的数据能不能测"],
            ["① 指增（指数增强）", "80% 贴指数 + 20% 主动偏离，行业/风格中性约束，超额来自多因子 + 量价 + 高频",
             "beta + alpha", "20~25%", f"能测（方案 A）"],
            ["② 中性（市场中性）", "指增多头 + 股指期货空头，β 归零", "alpha − 贴水成本", "6~10%",
             f"能测（方案 B，就是现行 cs）"],
            ["③ 择时/半中性", "中性基础上按趋势/波动/基差调对冲比例（0~100%）", "alpha + 部分 beta",
             "8~12%", f"能测（方案 C + 被否的 D）"],
            ["④ T0 / 打新 / 融券增强", "底仓不动，日内高抛低吸 / 新股申购 / 券源出借", "纯增量 3~8%",
             "不变", "不能测（没有逐笔/打新数据）"],
            ["⑤ 期权/雪球增强", "卖出指数 put 或备兑 call 收权利金", "波动率风险溢价", "+1~2% 波动",
             f"能测（被否的 E：{f2(REJ['E 卖put 单独(100%名义)']['cagr'])}%）"]]
    y = table(fig, 0.05, 0.872, rows, [0.135, 0.30, 0.115, 0.065, 0.30],
              ["l", "l", "l", "r", "l"], size=7.2)

    blocks = [
        ("h", "为什么他们的年化能到 15~25%，而我们只有 6.75%"),
        ("p", "① **alpha 厚度不同**。我们能证明的选股 alpha 是 +7pp/年（篮子 4.63% vs 指数 −2.2%，β 0.87）；"
              "头部量化指增的 alpha 在 15~20pp/年（更多因子、更高频、更大票池、更好的交易执行）。这一条差距是模型能力，不是结构。"),
        ("p", "② **贴水是中性策略的税**。IM 年化基差中位 −9.6%，等于每持有一年空头就交 9.6% 的「保险费」。"
              "alpha 7pp 交完税只剩 6.75%（因为 β 只有 0.87、只对冲了 β 部分），alpha 20pp 交完还有 10~12% —— "
              "所以「alpha 越厚，越不心疼贴水」。"),
        ("p", "③ **他们把 beta 卖出去了**。指增产品收的是「指数 + 超额」，2025 指数 +27.5% 时客户看到的是 40%+ 的收益；"
              "中性产品在牛市里只能看着。这也是为什么私募更爱发指增、而不是中性 —— 不是中性更好，是指增更好卖。"),
        ("p", "④ **容量与杠杆**。指增能装几十亿（1000 只票），中性受贴水深度和期货持仓限制；"
              "我们 1000 万的小账本在容量上没优势，但在「灵活调对冲比例」上有优势 —— 这正是方案 C 的立足点。"),
        ("h", "我们的定位（先把话说在前面）"),
        ("p", f"这次能给的，是「在 alpha 只有 7pp 的约束下，怎么把这 7pp 尽量留在口袋里」。"
              f"结论是：严格中性 6.75% → 趋势半中性 9.17%（+2.4pp），Calmar 0.79 → 1.15；"
              f"但这 2.4pp 里有 1 次运气成分（见第 8 页）。要靠结构把收益翻倍，是不可能的。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 3 拆解
def p3(pdf):
    fig = page(pdf, "我们的 cs 到底赚的是什么钱：一次干净的拆解",
               "同一段 1020 天：篮子（选股）＋ 空 IM（对冲）＋ 成本，三项加起来就是中性的收益")
    ax = fig.add_axes([0.12, 0.60, 0.34, 0.22])
    vals = [DEC["basket"], DEC["hedge"], DEC["cost"]]
    names = ["篮子收益\n(β·指数+α)", "空 IM\n(贴水成本)", "交易成本", "= 严格中性"]
    bars = ax.bar(names, vals + [0], color=["#27ae60", "#c0392b", "#e67e22", "#2c7fb8"])
    bars[3].set_height(DEC["neutral"])
    ax.set_ylim(-4.6, 8.0)
    for i, v in enumerate(vals + [DEC["neutral"]]):
        ax.text(i, v + (0.2 if v >= 0 else -0.75), f"{v:+.2f}%", ha="center", fontsize=7.6)
    ax.axhline(0, color="#333", lw=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("年化 %", fontsize=7.6)
    ax.set_title("4 年拆解（1000 万本金口径）", fontsize=9.2)

    ax2 = fig.add_axes([0.60, 0.60, 0.33, 0.22])
    b = HH["index"] / HH["ma250"] - 1
    ax2.fill_between(b.index, b * 100, 0, color="#2c7fb8", alpha=0.35)
    ax2.plot(b.index, b * 100, color="#2c7fb8", lw=0.8)
    ax2.axhline(0, color="#333", lw=0.8)
    ax2.set_ylabel("指数 / MA250 − 1（%）", fontsize=7.6)
    ax2.set_title("趋势信号：指数离 250 日均线多远", fontsize=9.2)
    ax2.grid(alpha=0.25)
    ticks(ax2, 1)

    rows = [["指标", "数值", "怎么读"],
            ["篮子 4 年年化", f"{f2(DEC['basket'])}%", "指数 −2.2% × β 0.87 ≈ −1.9%，剩下 +6.5pp 才是选股 alpha"],
            ["篮子 β / 与指数相关", f"{DEC['beta']:.2f} / {DEC['corr_index']:.3f}", "β<1 说明篮子偏小盘、弹性略低"],
            ["空 IM 年化", f"{f2(DEC['hedge'])}%", "对冲不是免费的：贴水的收敛全由空头承担"],
            ["交易成本", f"{f2(DEC['cost'])}%", "12bp×双向换手，月频调仓"],
            ["IM 年化基差（中位）", f"{ENV['basis_median']:.1f}%", "贴水 9.6% → 理论上中性策略要先赚 9.6% 才回本"],
            ["基差为负的交易日占比", f"{ENV['basis_neg']:.0f}%", "几乎从来不给便宜的对冲机会"]]
    y = table(fig, 0.06, 0.545, rows, [0.175, 0.115, 0.59], ["l", "r", "l"], size=7.5)

    blocks = [
        ("h", "三个必须承认的事实"),
        ("p", f"① **贴水就是税**：IM 年化基差中位 −9.6%，但真实付掉的是 −3.21%（因为 β 只有 0.87、"
              f"而且月度换月时点不一定踩在最深处）。这 3.2pp 是我们和「纯 alpha」之间唯一的结构性损耗。"),
        ("p", f"② **beta 是免费的午餐也是毒药**：4 年指数 −8.7%，如果完全不对冲（方案 A），篮子 4.63% 但回撤 −32.4%；"
              f"完全对冲（方案 B），回撤 −8.5%。同一段 alpha，装进不同的壳，客户体验差 4 倍。"),
        ("p", "③ **alpha 只有 7pp，是这套东西的天花板**。指增产品 2025 年能报 40%，是因为指数 +27.5%；"
              "我们的篮子 2025 年也有 30%+，但那是 beta，不是本事。真正的本事是「扣掉 beta 还剩多少」—— 我们剩 7pp。"),
    ]
    para(fig, 0.06, y - 0.028, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 4 三方案定义
def p4(pdf):
    fig = page(pdf, "三个方案的口径：一句话能说清、能复现",
               "全部用同一段篮子（cs1000 缓冲带 80%）、同一段 IM；差别只有「空多少」这一个旋钮")
    rows = [["方案", "公式", "对冲比例 h", "本质", "适用场景"],
            ["A 纯指增", "r = r_篮子", "0（完全不空）", "指数 + alpha，满仓吃 beta", "客户能承受 30% 回撤、看多年"],
            ["B 严格中性（现行 cs）", "r = r_篮子 + r_空IM", "1.0（β 中性）", "只留 alpha，付贴水", "要稳定、不想赌方向"],
            ["C 趋势半中性", "r = r_篮子 + h·r_空IM", "指数>MA250 → 0.5；否则 1.0", "alpha + 一半 beta，牛市放、熊市收", "愿意承担 10% 波动换 2pp"]]
    y = table(fig, 0.06, 0.872, rows, [0.135, 0.175, 0.165, 0.185, 0.22],
              ["l", "l", "l", "l", "l"], size=7.4)

    rows2 = [["实现细节", "做法", "为什么"],
             ["篮子", "cs1000 缓冲带 80%：每期取模型分数前 35%、按指数权重归一、跌出 30% 才卖", "缓冲带把换手从 49% 降到 ~30%/月，回撤 −10.1%→−8.3%"],
             ["对冲", "IM 主力，滚动 60 日 β 定手数，月度换月", "1 手 = 200 元/点，β 中性"],
             ["h_t 的时点", "每月第一个交易日，用**前一日**收盘的 MA250 判断，月内不变", "避免日内来回打脸，也避免未来信息"],
             ["成本", "12bp × 双向换手 + 期权/期货手续费", "与 cs1000 回测同口径"],
             ["样本", f"{ENV['start']} ~ {ENV['end']}（{ENV['days']} 日）", "cs 腿有数据的全部区间（篮子需要 2022 年才上线的模型打分）"]]
    y2 = table(fig, 0.06, 0.735, rows2, [0.105, 0.44, 0.315], ["l", "l", "l"], size=7.3)

    blocks = [
        ("h", "这段样本长什么样（决定了所有结论的边界）"),
        ("p", f"中证1000 2022-08~2026-11：累计 {ENV['index_ret']:+.1f}%、年化 −2.2%、波动 {ENV['index_vol']:.1f}%、"
              f"最大回撤 −39.2%。逐年：2023 −6.3%、2024 +1.2%、**2025 +27.5%**、2026（至 11-18）**−18.8%**。"),
        ("p", "也就是说：这段样本里有一年半的牛市（2024 下半年~2025）和一年半的熊市（2023、2026）。"
              "任何「择时对冲」的方案，在 4 年里其实只有 1~2 次机会证明自己 —— 这正是第 8 页要打折的原因。"),
        ("h", "为什么只做这三个（不做 T0、打新）"),
        ("p", "T0 需要逐笔/分钟级个股成交数据 + 券源，我们没有；打新需要新股日历与中签率，我们也没有。"
              "这两项在私募里能贡献 3~8%/年，是真实存在的，但**在这里假装测得出来就是骗人**。"
              "所以本报告只回答「结构能改善多少」，不回答「alpha 能提多高」。"),
    ]
    para(fig, 0.05, y2 - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 5 净值
def p5(pdf):
    fig = page(pdf, "三个方案的净值：同一段 alpha，三种壳",
               "起点 1000；上=净值（对数轴），下=回撤")
    ax = fig.add_axes([0.09, 0.585, 0.82, 0.265])
    nv = {k: NAV["nav_" + k] for k in ("A 纯指增", "B 严格中性", "C 趋势半中性")}
    nv["0 中证1000 指数"] = HH["index"] / HH["index"].iloc[0]
    for k in ("0 中证1000 指数", "A 纯指增", "B 严格中性", "C 趋势半中性"):
        ax.plot(nv[k].index, nv[k] * 1000, color=C[k], lw=2.2 if k.startswith("C") else 1.4,
                label=f"{SH[k]}（{f2(RES[k]['cagr'])}% / 回撤 {f2(RES[k]['mdd'])}%）")
    ax.set_ylabel("净值（起点 1000）", fontsize=8)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_title(f"4.05 年：C {nv['C 趋势半中性'].iloc[-1]:.2f} 倍、B {nv['B 严格中性'].iloc[-1]:.2f} 倍、"
                 f"A {nv['A 纯指增'].iloc[-1]:.2f} 倍、指数 {nv['0 中证1000 指数'].iloc[-1]:.2f} 倍", fontsize=9.4)
    ticks(ax, 1)

    ax2 = fig.add_axes([0.09, 0.395, 0.82, 0.135])
    for k in ("A 纯指增", "B 严格中性", "C 趋势半中性"):
        n = nv[k]
        ax2.plot(n.index, (n / n.cummax() - 1) * 100, color=C[k], lw=1.3, label=SH[k])
    ax2.set_ylabel("回撤 %", fontsize=8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.8, loc="lower left", ncol=3)
    ax2.set_title("回撤：A −32.4% / B −8.5% / C −8.0%", fontsize=9.0)
    ax2.set_xticklabels([])

    rows = [["方案", "累计", "年化", "波动", "最大回撤", "Calmar", "Sharpe", "最差月", "最差年", "月胜率"]]
    for k in ("A 纯指增", "B 严格中性", "C 趋势半中性", "0 中证1000 指数"):
        v = RES[k]
        rows.append([SH[k], f"{(1+v['total']/100):.2f}×", f"{f2(v['cagr'])}%", f"{f2(v['vol'])}%",
                     f"{f2(v['mdd'])}%", f2(v["calmar"]), f2(v["sharpe"]),
                     f"{f2(v['worst_mo'])}%", f"{f2(v['worst_yr'])}%", f"{f2(v['pos_mo'],0)}%"])
    y = table(fig, 0.05, 0.375, rows, [0.125, 0.062, 0.058, 0.058, 0.072, 0.058, 0.058, 0.065, 0.065, 0.07],
              ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.4)

    blocks = [
        ("h", "三条曲线的关系"),
        ("p", f"① B（严格中性）比指数多赚 {RES['B 严格中性']['cagr']-RES['0 中证1000 指数']['cagr']:.1f}pp/年、波动只有指数的 1/3："
              "这就是 alpha 的价值 —— 但它把 beta 完全卖掉了。"),
        ("p", f"② A（纯指增）在 2025 年跟着指数翻上去（几个月 +20%），2026 又跟着跌回来，最终 4 年只有 "
              f"{f2(RES['A 纯指增']['cagr'])}%、回撤 −32.4% —— 和指数几乎同命运，只多了 6~7pp 的 alpha。"),
        ("p", f"③ C 在 2025 年只拿一半 beta（+13% 左右），2026 年 8 月以前仍是半仓、8 月才回到全对冲 —— "
              f"刚好躲过 2026 最后一跌的大部分。全年化 {f2(RES['C 趋势半中性']['cagr'])}%、回撤 {f2(RES['C 趋势半中性']['mdd'])}%。"),
        ("p", f"④ 注意 C 的最差月 {f2(RES['C 趋势半中性']['worst_mo'])}%、最差年 {f2(RES['C 趋势半中性']['worst_yr'])}%，"
              "都比 B 更差 —— 半中性不是「免费的午餐」，它是「用小概率的大亏换大概率的收益」。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 6 逐年
def p6(pdf):
    fig = page(pdf, "逐年与逐月：C 的收益是哪一年赚的", "上：逐年收益（%）。下：三个方案的月度收益热力（红涨绿跌）")
    ax = fig.add_axes([0.09, 0.62, 0.38, 0.22])
    yrs = [int(i) for i in YEAR.index]
    x = np.arange(len(yrs))
    for i, k in enumerate(("A 纯指增", "B 严格中性", "C 趋势半中性")):
        v = YEAR[k].to_numpy()
        ax.bar(x + (i - 1) * 0.26, v, width=0.26, color=C[k], label=SH[k])
    ax.plot(x, YEAR["中证1000"].to_numpy(), "o--", color="#7f8c8d", ms=3.5, lw=1, label="中证1000")
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(x, [str(t) for t in yrs], fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, ncol=2)
    ax.set_title(f"逐年收益：C 在 2025 赚 {YEAR.loc[2025,'C 趋势半中性']:+.1f}%、2026 {YEAR.loc[2026,'C 趋势半中性']:+.1f}%",
                 fontsize=9.2)

    for j, k in enumerate(("B 严格中性", "C 趋势半中性")):
        ax2 = fig.add_axes([0.55, 0.70 - j * 0.10, 0.38, 0.075])
        m = MONTH[k].copy()
        piv = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.to_numpy()}).pivot(
            index="y", columns="m", values="v")
        ax2.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=-8, vmax=8, aspect="auto")
        ax2.set_yticks(range(len(piv.index)), [str(t) for t in piv.index], fontsize=6.2)
        ax2.set_xticks(range(12), [str(i + 1) for i in range(12)], fontsize=5.6)
        ax2.set_title(f"{SH[k]} 月度（%）", fontsize=7.6)

    rows = [["年份", "中证1000", "A 纯指增", "B 严格中性", "C 趋势半中性", "C 相对 B", "C 的 h 均值"]]
    for t in yrs:
        rows.append([str(t), f"{f2(YEAR['中证1000'].get(t, np.nan))}", f"{f2(YEAR['A 纯指增'].get(t, np.nan))}",
                     f"{f2(YEAR['B 严格中性'].get(t, np.nan))}", f"{f2(YEAR['C 趋势半中性'].get(t, np.nan))}",
                     f"{f2(YEAR['C 趋势半中性'].get(t, np.nan) - YEAR['B 严格中性'].get(t, np.nan))}",
                     f"{HH['h'][HH.index.year == t].mean():.2f}"])
    y = table(fig, 0.06, 0.585, rows, [0.07, 0.11, 0.11, 0.12, 0.13, 0.11, 0.12],
              ["l", "r", "r", "r", "r", "r", "r"], size=7.5)

    blocks = [
        ("h", "怎么读逐年"),
        ("p", f"① C 相对 B 的超额几乎全部来自 2025（+{YEAR.loc[2025,'C 趋势半中性']-YEAR.loc[2025,'B 严格中性']:.1f}pp）："
              f"那一年指数 +{YEAR.loc[2025,'中证1000']:.0f}%，C 只空 50%，所以吃到了半个 beta。"),
        ("p", f"② 2026 年（指数 {YEAR.loc[2026,'中证1000']:.0f}%）C 反而略输 B（差 {YEAR.loc[2026,'C 趋势半中性']-YEAR.loc[2026,'B 严格中性']:+.1f}pp）："
              "因为指数 8 月才跌破 MA250，前 7 个月 C 还在半仓，先亏了一段才切回全对冲 —— **趋势择时天生会「晚一步」**。"),
        ("p", f"③ 2023、2024 两年 C 与 B 基本相同（指数在均线下方，h=1）：说明这个规则「大多数时候不动」，"
              "只在牛市里降档。这不是 bug，是设计 —— 但它也意味着 4 年里只有 1 次真正的机会。"),
        ("p", "④ 月度热力看：B 的月度最好/最差都在 ±4% 内，C 在 2025 有几格 +8~11%（半仓吃 beta），"
              "2026 有一格 −6% —— 收益和风险都变「厚」了。"),
    ]
    para(fig, 0.06, y - 0.028, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 7 h 路径
def p7(pdf):
    fig = page(pdf, "方案 C 的那两个判断：2024-10-08 降档、2026-08-03 回档",
               "4 年只换了 2 次挡 —— 这是它最诚实、也最脆弱的地方")
    ax = fig.add_axes([0.09, 0.585, 0.82, 0.265])
    ax.plot(HH.index, HH["index"] / HH["index"].iloc[0] * 1000, color="#7f8c8d", lw=1.2, label="中证1000（归一 1000）")
    ax.plot(HH.index, HH["ma250"] / HH["index"].iloc[0] * 1000, color="#2c7fb8", lw=1.0, ls="--", label="MA250")
    ax.set_ylabel("指数", fontsize=8)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_title("指数与 250 日均线：上穿 → 半仓；下穿 → 全对冲", fontsize=9.4)
    for s in SW:
        dt = pd.Timestamp(s["date"])
        ax.axvline(dt, color="#c0392b", ls=":", lw=1.2)
        ax.annotate(f"{s['date']}  h→{s['h']:.1f}", (dt, ax.get_ylim()[1] * 0.96), fontsize=7,
                    color="#c0392b", rotation=90, va="top", ha="right")
    ticks(ax, 1)

    ax2 = fig.add_axes([0.09, 0.395, 0.82, 0.125])
    ax2.step(HH.index, HH["h"], color="#c0392b", lw=1.6, where="post")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("对冲比例 h", fontsize=8)
    ax2.grid(alpha=0.25)
    ax2.set_title("对冲比例路径（月度换挡、月内不变）", fontsize=9.0)
    ticks(ax2, 1)
    ax2.set_xticklabels([])

    rows = [["换挡", "日期", "新 h", "当时指数 / MA250", "之后发生了什么"],
            ["第 1 次", SW[0]["date"] if SW else "-", f"{SW[0]['h']:.1f}" if SW else "-",
             "上穿（2024 年 10 月急涨后）", "2025 年指数 +27.5%，半仓多赚约 +13pp"],
            ["第 2 次", SW[1]["date"] if len(SW) > 1 else "-", f"{SW[1]['h']:.1f}" if len(SW) > 1 else "-",
             "下穿（2026 年 8 月）", "2026 年 8-11 月指数继续跌，全对冲躲过一段"]]
    y = table(fig, 0.06, 0.375, rows, [0.07, 0.11, 0.055, 0.19, 0.40],
              ["l", "l", "r", "l", "l"], size=7.4)

    blocks = [
        ("h", "为什么只有 2 次"),
        ("p", "MA250（年线）是慢信号：4 年里指数只在 2024-10 上穿、2026-08 下穿。好处是不打脸、换手极低；"
              "坏处是**样本里只有 2 个事件**，任何统计量都没有意义。"),
        ("p", f"对比一下：把窗口缩短到 MA120，换挡次数升到 6~8 次，年化反而掉到 {f2(SENS[(SENS.ma_win==120)&(SENS.hi==0.5)]['cagr'].iloc[0])}%"
              f"（Calmar {f2(SENS[(SENS.ma_win==120)&(SENS.hi==0.5)]['calmar'].iloc[0])}）—— 快信号在 A 股这种「假突破多」的市场里会被反复打脸。"),
        ("p", "所以方案 C 的正确用法不是「当成核心策略」，而是：**默认 h=1（严格中性），只把 MA250 当成一个「牛市里允许降到 0.5~0.7」的许可**。"
              "即使这个信号失灵，最坏也就回到 B 的水平（6.75%），不会更差 —— 这是它的安全边际。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 8 敏感性
def p8(pdf):
    fig = page(pdf, "参数敏感性：为什么「最好」不能当「预期」",
               "MA 长度 × 牛市对冲比例，36 个组合的全样本结果（同一段 4 年）")
    ax = fig.add_axes([0.10, 0.60, 0.55, 0.235])
    piv = SENS.pivot(index="ma_win", columns="hi", values="calmar")
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", aspect="auto", vmin=0.3, vmax=1.2)
    ax.set_xticks(range(len(piv.columns)), [f"{c:.1f}" for c in piv.columns], fontsize=7.5)
    ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index], fontsize=7.5)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 1.0 or v < 0.5 else "#222")
    ax.set_xlabel("牛市（指数>MA）时的对冲比例 h", fontsize=7.8)
    ax.set_ylabel("均线长度（交易日）", fontsize=7.8)
    ax.set_title("Calmar（年化/回撤）", fontsize=9.2)
    fig.colorbar(im, ax=ax, fraction=0.04)

    ax2 = fig.add_axes([0.73, 0.60, 0.20, 0.235])
    s2 = SENS[SENS.hi == 0.5]
    ax2.plot(s2["ma_win"], s2["cagr"], "o-", color="#c0392b", ms=4, label="年化 %")
    ax2.plot(s2["ma_win"], s2["calmar"] * 5, "s--", color="#2c7fb8", ms=3, label="Calmar×5")
    ax2.axhline(RES["B 严格中性"]["cagr"], color="#555", ls=":", lw=1)
    ax2.text(65, RES["B 严格中性"]["cagr"] - 0.5, "B 基准 6.75%", fontsize=6.4, color="#555")
    ax2.set_xlabel("均线长度", fontsize=7.6)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.4)
    ax2.set_title("h=0.5 时：只有 MA≥200 才赢 B", fontsize=8.6)

    rows = [["观察", "数字", "含义"]]
    worst = SENS.sort_values("cagr").iloc[0]
    best = SENS.sort_values("calmar", ascending=False).iloc[0]
    rows += [
        ["36 个组合里，年化高于 B 的", f"{int((SENS['cagr'] > RES['B 严格中性']['cagr']).sum())} / 36",
         "不到一半 —— 「择时对冲」不是稳赚的开关"],
        ["MA 100~150（快信号）", f"{f2(SENS[SENS.ma_win==150]['cagr'].mean())}%（均值）", "比 B 还差：假突破多、来回打脸"],
        ["MA 200/250（年线）", f"{f2(SENS[SENS.ma_win>=200]['cagr'].mean())}%（均值）", "唯一能稳定跑赢 B 的一组"],
        ["最好的一格", f"MA{int(best.ma_win)} / h={best.hi:.1f} → {f2(best.cagr)}%", f"Calmar {f2(best.calmar)}"],
        ["最差的一格", f"MA{int(worst.ma_win)} / h={worst.hi:.1f} → {f2(worst.cagr)}%", f"Calmar {f2(worst.calmar)}"],
        ["换挡次数（MA250/h=0.5）", f"{len(SW)} 次 / 4 年", "样本量 2，任何显著性检验都没意义"],
    ]
    y = table(fig, 0.06, 0.545, rows, [0.235, 0.20, 0.45], ["l", "l", "l"], size=7.4)

    blocks = [
        ("h", "这一页的结论：把它当「许可」，不要当「模型」"),
        ("p", f"MA200/250 这一列（年化 8.3~10.0%、Calmar 0.96~1.15）明显好于 MA100~150（6.0~6.9%），"
              f"而两者的差别只是「慢一点」。这说明有效的不是「择时很准」，而是「别被短期波动骗出去」。"),
        ("p", "换句话说：方案 C 赚的钱，大部分来自「2025 年没有过度对冲」，而不是「预测到了 2026 年的下跌」。"
              "前者可以复制（规则简单、换手极低），后者不能（8 月才确认跌破，已经跌了 15%）。"),
        ("p", "落地建议：**默认 h=1.0；只在指数站稳年线 3 个月以上时降到 0.6~0.7**，且把「降档」当成一次性决策（不做日内/周内调整）。"
              "这样最坏情况 ≈ B（6.75%），最好情况 ≈ C（9.17%）。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 9 被否掉的
def p9(pdf):
    fig = page(pdf, "被否掉的两个「聪明办法」：为什么它们不灵",
               "这两个思路在私募里很常见，但在我们这段样本 + 这个 alpha 水平下都是负贡献")
    rows = [["方案", "做法", "年化", "波动", "回撤", "Calmar", "相对 B"]]
    rows.append(["B 严格中性（基准）", "h=1.0", f"{f2(RES['B 严格中性']['cagr'])}%", f"{f2(RES['B 严格中性']['vol'])}%",
                 f"{f2(RES['B 严格中性']['mdd'])}%", f2(RES["B 严格中性"]["calmar"]), "—"])
    keymap = {"D 基差择时": "D 基差择时", "E 中性+卖 put 30%": "E 中性+卖MO put(30%)",
              "E 只卖 put 100%": "E 卖put 单独(100%名义)"}
    for k, how in (("D 基差择时", "贴水深就少对冲"),
                   ("E 中性+卖 put 30%", "中性底仓 + 卖 put"),
                   ("E 只卖 put 100%", "只卖 MO 25Δ put")):
        v = REJ[keymap[k]]
        rows.append([k, how, f"{f2(v['cagr'])}%", f"{f2(v['vol'])}%", f"{f2(v['mdd'])}%", f2(v["calmar"]),
                     f"{v['cagr']-RES['B 严格中性']['cagr']:+.1f}pp"])
    y = table(fig, 0.06, 0.870, rows, [0.155, 0.16, 0.06, 0.06, 0.065, 0.06, 0.07],
              ["l", "l", "r", "r", "r", "r", "r"], size=7.4)

    ax = fig.add_axes([0.10, 0.505, 0.35, 0.195])
    yy = [int(i) for i in YEAR.index]
    x = np.arange(len(yy))
    put_yr = pd.read_parquet(BASE / "tf_leg_lab" / "out" / "mo_put_p25.parquet").iloc[:, 0]
    py = ((1 + put_yr).resample("YE").prod() - 1).mul(100)
    ax.bar(x - 0.2, YEAR["B 严格中性"].to_numpy(), width=0.38, color="#2c7fb8", label="B 严格中性")
    ax.bar(x + 0.2, [py.get(pd.Timestamp(f"{t}-12-31"), np.nan) for t in yy], width=0.38,
           color="#e67e22", label="卖 MO put（100%名义）")
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(x, [str(t) for t in yy], fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.6)
    ax.set_title("卖 put：2026 年是纯亏", fontsize=9.0)

    ax2 = fig.add_axes([0.585, 0.505, 0.35, 0.195])
    basis = pd.read_parquet(BASE / "tf_leg_lab" / "out" / "im_basis.parquet")["basis_ann"]
    idxs = HH["index"]
    fwd = (idxs.shift(-20) / idxs - 1) * 100
    bx = pd.DataFrame({"b": basis * 100, "f": fwd}).dropna()
    ax2.scatter(bx["b"], bx["f"], s=3, alpha=0.4, color="#7f8c8d")
    ax2.axhline(0, color="#333", lw=0.6)
    ax2.axvline(-10, color="#c0392b", ls=":", lw=1)
    ax2.set_xlabel("当天 IM 年化基差 %", fontsize=7.6)
    ax2.set_ylabel("指数未来 20 日涨跌 %", fontsize=7.6)
    ax2.grid(alpha=0.25)
    ax2.set_title("深贴水 ≠ 后面要涨（甚至相反）", fontsize=9.0)

    blocks = [
        ("h", "为什么「贴水深就少对冲」不灵"),
        ("p", f"贴水深的直觉是「对冲太贵，不如裸着」。但数据说：IM 贴水最深的时候（2024-2026），"
              f"往往正是机构对冲需求最旺、市场最弱的时候 —— 少对冲等于在最差的时候加 beta。"
              f"结果 D 只有 {f2(REJ['D 基差择时']['cagr'])}%、Calmar {f2(REJ['D 基差择时']['calmar'])}，比老实全额对冲还差。"),
        ("h", "为什么「卖指数 put / 雪球」不灵"),
        ("p", f"卖 MO 25Δ put（名义 100%）4 年 {f2(REJ['E 卖put 单独(100%名义)']['cagr'])}%、回撤 "
              f"{f2(REJ['E 卖put 单独(100%名义)']['mdd'])}%：2023 +1.7%、2024 −1.2%、2025 +2.1%、**2026 −4.4%**。"
              "指数跌 18.8% 的年份，卖 put 就是「收 1.8% 的权利金、赔 15% 的下跌」。"),
        ("p", "叠加到中性底仓（30% 名义）也只是把 6.75% 变成 6.22%、回撤从 −8.5% 变 −9.1% —— 收益没上来，尾部变厚了。"
              "**雪球是给愿意承担尾部的人卖的，不是给中性产品做增强的。**"),
    ]
    para(fig, 0.06, min(y - 0.030, 0.470), blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 10 四腿整合
def p10(pdf):
    fig = page(pdf, "放进四腿组合：cs 换掉之后，组合提升多少",
               "用上一份报告（§11.204）同一套资金口径：占用 70%、波动 6%、卖方 ≤30%，1000 万本金")
    rows = [["cs 用哪个方案", "现行组合 年化", "回撤", "Calmar", "推荐组合 年化", "回撤", "Calmar"]]
    nm_map = {"cs=现行(B)": "B 严格中性", "cs=严格中性(原始)": "原始 cs（无择时）",
              "cs=趋势半中性(C)": "C 趋势半中性", "cs=纯指增(A)": "A 纯指增"}
    for k, v in INTEG.items():
        a, b = v["现行"], v["推荐"]
        rows.append([nm_map[k], f"{f2(a['cagr'])}%", f"{f2(a['mdd'])}%", f2(a["calmar"]),
                     f"{f2(b['cagr'])}%", f"{f2(b['mdd'])}%", f2(b["calmar"])])
    y = table(fig, 0.06, 0.865, rows, [0.155, 0.125, 0.075, 0.07, 0.125, 0.075, 0.07],
              ["l", "r", "r", "r", "r", "r", "r"], size=7.4)

    ax = fig.add_axes([0.09, 0.475, 0.82, 0.205])
    for k, col in (("cs=严格中性(原始)", "#7f8c8d"), ("cs=现行(B)", "#2c7fb8"), ("cs=趋势半中性(C)", "#c0392b")):
        pass
    # 重新算净值（简版：用 legs 与权重直接合成，不加杠杆）
    L5 = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L5.index = pd.to_datetime(L5.index)
    trend = pd.read_csv(BASE / "tf_leg_lab" / "out" / "long" / "long_legs_W4.csv", index_col=0, parse_dates=True)["trend"]
    W = {"sv": .45, "arb": .20, "cs": .10, "trend": .25}
    for k, col, lab in ((("cs=现行(B)"), "#2c7fb8", "cs=严格中性 6.75%"),
                        (("cs=趋势半中性(C)"), "#c0392b", "cs=趋势半中性 9.17%")):
        cs = LEGS["B 严格中性"] if "现行" in k else LEGS["C 趋势半中性"]
        R = pd.DataFrame({"sv": L5["sv"], "arb": L5["arb"], "cs": cs.reindex(L5.index), "trend": trend}).dropna()
        rp = sum(R[c] * w for c, w in W.items())
        ax.plot(rp.index, (1 + rp).cumprod() * 1000, color=col, lw=1.6, label=lab)
    ax.set_ylabel("净值（1x，无杠杆）", fontsize=8)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_title("四腿组合（1x、不加杠杆）：两条线几乎重合 —— cs 只占 10% 权重", fontsize=9.2)
    ticks(ax, 1)

    a, b = INTEG["cs=现行(B)"]["现行"], INTEG["cs=趋势半中性(C)"]["现行"]
    blocks = [
        ("h", "这一页可能让你失望：组合只提升 0.18pp"),
        ("p", f"把 cs 从 6.75% 提到 9.17%（+2.4pp），四腿组合（现行权重）只从 {f2(a['cagr'])}% 变成 {f2(b['cagr'])}%，"
              f"+{b['cagr']-a['cagr']:.2f}pp。原因很简单：**cs 只占 10% 权重**。"),
        ("p", "反过来看：如果给 cs 更大权重，收益会明显上去、但组合回撤也会上去（cs 自带 −8~−10% 的回撤）。"
              "在 6% 波动红线、70% 占用的约束下，cs 的最优权重就是 10~15%，加权不进去。"),
        ("p", f"所以「股指增强」这件事，对**单产品**有意义（6.75%→9.17%、Calmar 0.79→1.15，是实打实的提升），"
              f"对**四腿组合**只有 +0.18pp。如果你想把它当成第四条收益腿，就得接受它变成第五条腿、"
              f"组合波动从 6% 抬到 8% —— 那是另一个产品，不是这个组合。"),
        ("h", "真正值钱的三件事（按性价比排序）"),
        ("p", "① 把 cs 单独包装成中性/半中性产品卖（Calmar 0.8~1.15，比四腿里的 10% 权重有用得多）；"
              "② 把 alpha 从 7pp 做厚（模型/因子/票池）—— 每多 1pp alpha，中性直接多 1pp；"
              "③ 把对冲成本压下去（换更便宜的对冲工具/择时）—— 目前 −3.2pp，压到 −2pp 就等于多赚 1.2pp。"),
    ]
    para(fig, 0.06, 0.425, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 11 结论
def p11(pdf):
    fig = page(pdf, "结论与落地建议",
               "所有结论限定在：中证1000 篮子（alpha ≈ 7pp/年）、IM 对冲（贴水 −9.6%/年）、2022-08~2026-11")
    a, b, c = RES["A 纯指增"], RES["B 严格中性"], RES["C 趋势半中性"]
    blocks = [
        ("h", "一、三个方案怎么选"),
        ("p", f"① 要绝对收益、能承受 30% 回撤、且赌未来几年 A 股向上 → **方案 A 纯指增**（{f2(a['cagr'])}% / −32.4%）。"
              "这是私募指增的形态，也是最好卖的形态。"),
        ("p", f"② 要稳定、不想赌方向、能接受 6~7% → **方案 B 严格中性**（{f2(b['cagr'])}% / {f2(b['mdd'])}% / Calmar {f2(b['calmar'])}）。"
              "这就是现行 cs，它不差，是被贴水锁死了上限。"),
        ("p", f"③ 愿意承担 10% 波动、相信「牛市里少对冲」→ **方案 C 趋势半中性**（{f2(c['cagr'])}% / {f2(c['mdd'])}% / Calmar {f2(c['calmar'])}），"
              "但请把预期按 7.5~8% 报，不要按 9.17%（那是 2 次换挡的运气）。"),
        ("h", "二、要写进配置的三条"),
        ("p", "① **默认 h=1.0（严格中性）**，只在指数站稳年线 3 个月以上时把 h 降到 0.6~0.7；降档是一次性决策，不做日内调整。"
              "这条规则的最坏结果 ≈ 方案 B，最好结果 ≈ 方案 C。"),
        ("p", f"② **不要用基差择时替代理性对冲**（D 方案 {f2(REJ['D 基差择时']['cagr'])}%，比 B 差）；"
              f"**不要用卖 put 做增强**（E 方案 −1.8%，2026 年纯亏）。这两条都实测过。"),
        ("p", "③ **资金占用**：cs 的保证金系数 1.14（多头全额 + 期货保证金），在四腿里是最贵的腿。"
              "如果要提高 cs 权重，先确认它的 Calmar 撑得住 1.14 的占用成本。"),
        ("h", "三、最大的三个不确定性"),
        ("p", "① **样本只有 4 年、一次牛熊**：方案 C 的 +2.4pp 来自 2025 一年，统计上等于 0 个证据。"
              "任何「择时对冲」的结论都要打对折。"),
        ("p", "② **贴水会变**：IM 贴水 2022-2026 中位 −9.6%，如果未来变成 −5%（中性策略的好日子）或 −15%（噩梦），"
              "三个方案的排序都会变：贴水越深，越应该少对冲（方案 C 优势越大）；越浅，越应该严格中性。"),
        ("p", "③ **alpha 会衰减**：7pp 的 alpha 是 2022-2026 的样本内估计，其中还包含了「缓冲带」带来的 +3pp。"
              "如果 alpha 掉到 3pp，中性只剩 0%（<贴水），那时候只有方案 A 还有意义。"),
        ("h", "四、下一步"),
        ("p", "① 把方案 C 的对冲比例规则写进 `cs1000/live_portfolio_official.py`（`--hedge-ratio auto`），先跑影子账本；"
              "② cs 单独出一个产品说明书（中性/半中性两档），比塞进四腿更有价值；"
              "③ 如果要做 T0/打新增强，先把数据补齐（分钟级个股成交、新股日历），不要拍脑袋加收益。"),
    ]
    para(fig, 0.06, 0.885, blocks, size=8.4, width=106, lh=1.45)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 12 附录
def p12(pdf):
    fig = page(pdf, "附录：口径、复现、和已知的坑", "这一页是为了让三个月后的自己（或别人）能重跑出同样的数字")
    rows = [["项", "内容"],
            ["篮子", "cs1000/out/bt_daily_imp_buf80.parquet 的 r_long：缓冲带 80%、每期前 35%、按复刻指数权重归一、"
                     "340 只左右、月度调仓、12bp×双向换手"],
            ["对冲", "同文件 r_hedge：IM 主力、滚动 60 日 β、整手、月度换月"],
            ["成本", "r_cost：12bp × 双向换手 + 手续费"],
            ["基差", "IM 主力 / 中证1000（000852）− 1，年化 = 基差 × 365 / 剩余天数；到期日 = 合约月第三个周五"],
            ["趋势信号", "MA250（250 个交易日收盘均值），每月第一个交易日用前一日数据判断，月内不变"],
            ["卖 put 增强", "MO 25Δ put、DTE 20~60、持有到 DTE≤7、单边 0.5% 权利金成本、名义 100%、每日按入场 IV 盯市"],
            ["样本", f"{ENV['start']} ~ {ENV['end']}，{ENV['days']} 个交易日"],
            ["复现", ".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\cs_enh.py → cs_enh_report.py"]]
    y = table(fig, 0.06, 0.868, rows, [0.09, 0.79], ["l", "l"], size=7.3)

    blocks = [
        ("h", "已知的坑（别被自己的回测骗了）"),
        ("p", "① **篮子有幸存者偏差**：cs1000 的票池是「今天的中证1000 成分 + 复刻权重」，2022 年的历史成分没有完整留存，"
              "所以 r_long 里含一部分「事后知道谁进了指数」的运气。11-19 的官方权重口径审计说，这部分约 9pp/年。"
              "换句话说：**真实的选股 alpha 可能只有 3~4pp，不是 7pp** —— 那中性就更没戏了。"),
        ("p", "② **r_hedge 的实现是「月度换月 + 整手」**，实际做的时候会有跟踪误差（β 漂移、涨跌停、保证金占用），"
              "真实对冲成本可能比 −3.2pp 再差 0.5pp。"),
        ("p", "③ **卖 put 的盯市只用入场 IV**（不含 IV 变化），所以 E 方案的真实尾部可能比表里更差；"
              "这也是为什么它被否掉得更彻底。"),
        ("p", "④ **方案 C 的 2 次换挡**：MA250 在 2024-10 上穿、2026-08 下穿。如果未来 A 股的牛市更短、"
              "或者在均线附近反复拉锯，这个规则会连续打脸 —— 表里 MA100/120 那一列就是「打脸版」的预演。"),
        ("h", "与 11-19「官方权重口径」结论的关系"),
        ("p", "11-19 的审计说：字面口径 12.39%/年，但约 9pp 是未来信息（幸存者 + 官方权重），真实增益 ≈ +1~3pp/年。"
              "本报告用的是同一套篮子（缓冲带 80% 版本），所以「alpha 7pp」这个数同样偏乐观；"
              "如果按真实的 3~4pp 算，方案 B 的中性收益会掉到 1~2%、方案 C 掉到 3~4% —— 结论方向不变（C 仍最好），"
              "但绝对值要按这个档次去预期。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = ARC / "00_股指增强三方案.pdf"
    with PdfPages(out_pdf) as pdf:
        for fn in (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12):
            fn(pdf)
            print(f"  {fn.__name__} ok", flush=True)
        d = pdf.infodict()
        d["Title"] = "股指增强：三个方案与回测"
        d["Subject"] = "中证1000 篮子 × IM 对冲，2022-08~2026-11"
    print(f"→ {out_pdf}")


if __name__ == "__main__":
    main()
