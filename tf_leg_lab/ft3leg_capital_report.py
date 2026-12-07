"""三腿/四腿 × 微调模型 × 合理资金使用率：PDF 报告（2026-12-04）。

读 out/ft3/cap_*.{json,csv}（由 ft3leg_capital.py 生成），输出
    报告归档_20261204_资金使用率版_三腿四腿/
        00_三腿四腿×微调模型_资金使用率版.md
        00_三腿四腿×微调模型_资金使用率版.pdf
        figs/p*.png
"""
from __future__ import annotations

import json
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
plt.rcParams["figure.dpi"] = 110

BASE = Path(__file__).resolve().parents[1]
F3 = BASE / "tf_leg_lab" / "out" / "ft3"
ARC = BASE / "报告归档_20261204_资金使用率版_三腿四腿"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

D = json.load(open(F3 / "cap_stats.json", encoding="utf-8"))
NAV = pd.read_csv(F3 / "cap_nav.csv", index_col=0, parse_dates=True)
OCC = pd.read_csv(F3 / "cap_occ.csv", index_col=0, parse_dates=True)
TRIM = pd.read_csv(F3 / "cap_trim_nav.csv", index_col=0, parse_dates=True)
RELEV = pd.read_csv(F3 / "cap_relever_nav.csv", index_col=0, parse_dates=True)
R = D["res"]
CONS = D["cons"]
LO = D["leg_occ"]
STRESS = D["stress"]
LADDER = D["ladder"]
DYN = D["dyn"]
C0 = D["C0"]

A4 = (8.27, 11.69)
CC = {"sv": "#c0392b", "arb": "#2c7fb8", "cs": "#e67e22", "cta": "#27ae60"}
LEGCN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "cta": "商品海龟CTA"}
TAGCN = {"3leg": "三腿", "4leg": "四腿（+股指对冲）", "best": "每条腿最优用法"}
UC = {0.50: "#95a5a6", 0.85: "#e67e22"}


def _tokens(t: str):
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


def wrap(t: str, width: int = 96):
    lines = []
    for para_ in str(t).split("\n"):
        cur, w = "", 0
        for tok in _tokens(para_):
            tw = 0 if tok == "" else sum(2 if ord(c) > 0x2E80 else 1 for c in tok)
            if w + tw > width and cur:
                lines.append(cur)
                cur, w = "", 0
            if tok == "":
                if cur:
                    cur += " "
                    w += 1
                continue
            cur += tok
            w += tw
        if cur:
            lines.append(cur)
    CLOSERS = "。，、；：）」』%"
    out = []
    for ln in lines:
        if out:
            k = 0
            while k < len(ln) and ln[k] in CLOSERS:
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
    fig.text(0.5, 0.022, "三腿/四腿 × 微调模型 × 资金使用率 · 2026 样本外 · 不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=9.0, lh=1.62, gap=0.9, width=100):
    for txt, kind in blocks:
        if kind == "h":
            fig.text(x, y, txt, fontsize=size + 1.6, weight="bold", va="top")
            y -= 0.030
            continue
        if kind == "q":
            for ln in wrap(txt, 98):
                fig.text(x + 0.01, y, ln, fontsize=size, color="#7a5c00", va="top", style="italic")
                y -= (size * lh) / 720 * 0.75 + 0.002
            y -= 0.006
            continue
        for ln in wrap(txt, width):
            fig.text(x, y, ln, fontsize=size, color="#222", va="top")
            y -= (size * lh) / 720 * 0.75 + 0.002
        y -= 0.008 * gap
    return y


def table(fig, x, y, rows, colw, size=8.2, rowh=0.0225, hdr_bg="#eef1f5"):
    for i, row in enumerate(rows):
        yy = y - i * rowh
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - rowh * 0.82), sum(colw), rowh * 0.86,
                                             transform=fig.transFigure, facecolor=hdr_bg, edgecolor="none"))
        cx = x
        for j, cell in enumerate(row):
            ha = "left" if j == 0 else "right"
            xx = cx if j == 0 else cx + colw[j]
            fig.text(xx, yy - rowh * 0.18, str(cell), fontsize=size, ha=ha, va="top",
                     weight="bold" if i == 0 else "normal")
            cx += colw[j]
    return y - len(rows) * rowh


def table_wrap(fig, x, y, rows, colw, aligns=None, size=7.4, linepad=0.0132):
    """单元格自动换行、自动行高的表格。"""
    aligns = aligns or ["l"] * len(colw)
    unit = size / 72 / 8.27
    yy = y
    for i, row in enumerate(rows):
        cells, maxl = [], 1
        for j, cell in enumerate(row):
            wmax = max(6, int(colw[j] / unit) - 1)
            lines = wrap(str(cell), wmax)
            cells.append(lines)
            maxl = max(maxl, len(lines))
        h = maxl * linepad
        if i == 0:
            fig.patches.append(plt.Rectangle((x, yy - h + 0.004), sum(colw), h + 0.002,
                                             transform=fig.transFigure, facecolor="#eef1f5", edgecolor="none"))
        cx = x
        for j, lines in enumerate(cells):
            xx = cx if aligns[j] == "l" else cx + colw[j]
            for k, ln in enumerate(lines):
                fig.text(xx, yy - 0.002 - k * linepad, ln, fontsize=size,
                         ha="right" if aligns[j] == "r" else "left", va="top",
                         weight="bold" if i == 0 else "normal")
            cx += colw[j]
        yy -= h + 0.005
    return yy


def _ticks(ax, months=2):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m"))
    ax.grid(alpha=0.25)


def f2(v):
    return f"{v:.2f}".replace("-0.00", "0.00")


def uses(tag):
    """该组合下要展示的使用率档位（去重、升序；保留未取整值以便显示 53.8%）。"""
    out = []
    for v in (0.50, CONS[tag]["use"], 0.70, 0.85):
        if not any(abs(v - x) < 0.005 for x in out):
            out.append(v)
    return sorted(out)


def lab(tag, use):
    if abs(use - CONS[tag]["use"]) < 1e-6:
        return f"★合理 {use*100:.1f}%"
    return f"{use*100:.0f}%"


# ============================================================ pages
def p1(pdf):
    fig = page(pdf)
    fig.text(0.06, 0.93, "三腿 / 四腿 × TimesFM3 微调模型", fontsize=24, weight="bold", va="top")
    fig.text(0.06, 0.878, "加上合理资金使用率之后的收益曲线", fontsize=22, weight="bold", va="top", color="#c0392b")
    fig.text(0.06, 0.828,
             "本金 1000 万 · 2026-01-05 ~ 2026-11-18（211 个交易日，全程样本外）\n"
             "保证金系数、闲置现金收益、追保线与「卖方 30% 资金上限」全部沿用 portfolio/config.yaml 的既有口径",
             fontsize=10.2, va="top", color="#444", linespacing=1.7)
    fig.text(0.06, 0.783, "报告日期 2026-12-04　代码 tf_leg_lab/ft3leg_capital.py + ft3leg_capital_report.py",
             fontsize=8.4, color="#777", va="top")

    boxes = [
        ("① 三腿（卖方+套利+CTA）· 合理使用率 53.8%、杠杆 2.16×",
         f"年化 {R['3leg|0.54']['cagr']:.2f}%　波动 {R['3leg|0.54']['vol']:.2f}%　最大回撤 {R['3leg|0.54']['mdd']:.2f}%　"
         f"Calmar {R['3leg|0.54']['calmar']:.2f}　Sharpe {R['3leg|0.54']['sharpe']:.2f}\n"
         "使用率上限不是 85% 而是 53.8%：再高就会突破「期权卖方 ≤30% 资金」这条硬约束"),
        ("② 四腿（+股指对冲）· 合理使用率 70%、杠杆 2.07×",
         f"年化 {R['4leg|0.70']['cagr']:.2f}%　波动 {R['4leg|0.70']['vol']:.2f}%　最大回撤 {R['4leg|0.70']['mdd']:.2f}%　"
         f"Calmar {R['4leg|0.70']['calmar']:.2f}　Sharpe {R['4leg|0.70']['sharpe']:.2f}\n"
         "同样的 70% 使用率，四腿比三腿少赚 2.0pp —— 因为对冲腿吃掉 23.6% 的资金却只贡献 3.2% 的年化"),
        ("③ 每条腿用它自己最合适的微调用法 · 使用率 70%、杠杆 2.00×",
         f"年化 {R['best|0.70']['cagr']:.2f}%　波动 {R['best|0.70']['vol']:.2f}%　最大回撤 {R['best|0.70']['mdd']:.2f}%　"
         f"Calmar {R['best|0.70']['calmar']:.2f}　Sharpe {R['best|0.70']['sharpe']:.2f}\n"
         "这是四条腿分工正确 + 资金效率正常的样子；乐观上界仍是 11 个月样本，不是收益承诺"),
        ("④ 压力测试结论：这个使用率下不会被动减仓",
         f"组合最差 5 日 × 杠杆后资金亏 −1.45%（三腿）/ −1.96%（四腿），占用仅升到 54.5% / 71.4%，离 75% 自查线还很远；\n"
         "但保证金上调 50% 时占用冲到 80.6% / 105.0%（四腿会追保）→ 必须预留「提保 30%」的缓冲"),
    ]
    y = 0.752
    for t, b in boxes:
        fig.patches.append(plt.Rectangle((0.06, y - 0.098), 0.88, 0.102, transform=fig.transFigure,
                                         facecolor="#f7f9fc", edgecolor="#dde4ee"))
        fig.text(0.072, y - 0.010, t, fontsize=9.8, weight="bold", va="top", color="#1a3b5d")
        fig.text(0.072, y - 0.038, b, fontsize=8.3, va="top", color="#333", linespacing=1.75)
        y -= 0.112

    yy = 0.316
    for ln in wrap("一句话：把资金用满不是关键，「用满还合规」才是。三腿的天花板是「卖方 ≤30% 资金」（→53.8% 使用率），"
                   "四腿的天花板是「总占用 ≤70%」；增量来自「每条腿用对它自己的微调用法」。", 96):
        fig.text(0.06, yy, ln, fontsize=9.2, color="#7b241c", va="top")
        yy -= 0.026

    fig.patches.append(plt.Rectangle((0.06, 0.088), 0.88, 0.140, transform=fig.transFigure,
                                     facecolor="#fff9e6", edgecolor="#e8d9a8"))
    fig.text(0.072, 0.213, "这份报告与上一版的分工", fontsize=9.6, weight="bold", va="top", color="#7a5c00")
    fig.text(0.072, 0.185,
             "上一版（00_三腿四腿×微调模型_收益曲线.pdf，12 页）回答「模型的预测能力值多少钱」——口径是每腿名义 1 单位、"
             "平均仓位归一化 1，\n只比时机不比杠杆；\n"
             "这一版（11 页）回答「这些能力装进 1000 万本金、按真实保证金约束能跑成什么样」——所有的差别只有两步："
             "乘资金杠杆 k、加闲置现金收益。\n"
             "两版的收益来源、样本、模型完全一致，所以数字可以对得上：名义年化 2.97% × 2.16× ≈ 6.4%，加上现金利息与每日复利差异 = 7.22%。",
             fontsize=8.2, va="top", color="#5a4600", linespacing=1.8)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page(pdf, "一、从「名义收益」到「资金收益」的换算链条",
               "这一页是一条算式，后面所有资金曲线都由它决定；参数全部来自项目既有文件，不是新设假设")
    rows = [["腿", "资金占用系数 M", "含义", "1 手/1 组的最小单位", "来源"],
            ["期权卖方 sv", "0.25", "1 元名义仓位需 0.25 元保证金（商品期权卖方）", "1 组 ≈ 20 万保证金（80 万名义）",
             "config.yaml tail_risk + plan_min4"],
            ["期权套利 arb", "0.29", "1 元名义需 0.29 元（两条腿的组合保证金）", "1 包 ≈ 36 万保证金（124 万名义）",
             "config.yaml arb_margin_cap + plan_min4"],
            ["商品海龟CTA cta", "0.12", "1 元名义需 0.12 元（商品期货 12% 保证金）", "连续（27 品种，最小 1 手）",
             "stress_margin.py MARGIN"],
            ["股指对冲 cs", "1.14", "1 元名义需 1.14 元：买篮子全款现金 + 空 IM 保证金", "1 手 IM 对冲 = 120 万篮子名义",
             "plan_min4.py CS_UNIT"]]
    y = table_wrap(fig, 0.06, 0.885, rows, [0.135, 0.105, 0.265, 0.225, 0.170], size=7.3)

    y = para(fig, 0.06, y - 0.015, [
        ("换算公式（三行，全部可复算）", "h"),
        ("① 1 倍名义占用：occ_1 = Σ_L w_L × M_L　　（L∈{卖方,套利,CTA,对冲}；w 为腿权重）", "b"),
        ("② 资金杠杆：k = 目标使用率 U / occ_1　　→ 名义收益 r 变成资金收益 k×r", "b"),
        ("③ 闲置现金计息：资金收益 = k×r_p + (1−U) × 1.5%/252　　（1.5%/年 与项目 CASH_YIELD 一致）", "b"),
        ("示例（三腿，U=53.8%）：occ_1 = 0.556×0.25 + 0.333×0.29 + 0.111×0.12 = 24.9% → k = 53.8%/24.9% = 2.16× → "
         "名义年化 2.97% × 2.16 + 0.46% ≈ 7.2%。", "p"),
    ], size=8.6)

    y = para(fig, 0.06, y - 0.012, [
        ("三条硬约束决定「合理」在哪（不是想用满就能用满）", "h"),
        ("约束 A：期权卖方占用的资金 ≤ 30%（config: tail_risk.seller_capital_cap）—— 这是三腿真正的天花板："
         "0.556×k×0.25 ≤ 0.30 → k ≤ 2.16 → 使用率 ≤ 53.8%。", "p"),
        ("约束 B：总占用 ≤ 70%（config: margin_rule.target_usage），硬上限 75%（max_capital_usage）—— 这是四腿的天花板："
         "occ_1 = 33.8% → k ≤ 2.07 → 使用率 ≤ 70%。", "p"),
        ("约束 C：套利保证金 ≤ 65%（config: risk.arb_margin_cap）—— 本报告三条腿都远未触及（三腿 70% 使用率时 27.2%）。", "p"),
        ("不使用融资：所有情形占用都 ≤ 100%，没有利息成本。若要超过 100%（借钱做保证金），按 5~8%/年的资金成本，"
         "每 10% 的超额占用约吃掉 0.5~0.8pp 年化 —— 不划算，本报告不推荐。", "q"),
    ], size=8.6)

    para(fig, 0.06, y - 0.010, [
        ("为什么四腿的「1 倍占用」比三腿高一截", "h"),
        ("股指对冲腿的资金占用系数是 1.14 —— 买 1000 万中证1000 篮子付全额现金，再空 1 手 IM 付保证金，"
         "所以它对资金的消耗超过自身名义。这条腿在 2026 年只赚 3.24%（毛 α 被贴水吃掉），却占 23.6% 的资金。"
         "这就是「四腿在同样 70% 使用率下比三腿少赚 2pp」的全部原因。", "p"),
    ], size=8.6)

    rows2 = [["三腿 · 使用率", "杠杆 k", "名义年化%", "闲置现金利息%", "资金年化% = k×名义 + 利息", "波动%", "回撤%"]]
    for use in uses("3leg"):
        key = f"3leg|{use:.2f}"
        p_ = R[key]
        cash = (1 - use) * D["cash_yield"] * 100
        nom = (p_["cagr"] - cash) / p_["lev"]
        rows2.append([f"{use*100:.1f}%", f"{p_['lev']:.2f}×", f"{nom:.2f}", f"{cash:.2f}",
                      f"{p_['cagr']:.2f}", f"{p_['vol']:.2f}", f"{p_['mdd']:.2f}"])
    table(fig, 0.06, 0.212, rows2, [0.105, 0.070, 0.095, 0.115, 0.200, 0.070, 0.070],
          size=7.6, rowh=0.0225)
    fig.text(0.06, 0.095,
             "注：名义年化 2.97% 是「每腿名义 1 单位」的收益，不随使用率变化；使用率只改变杠杆 k 与闲置现金利息。",
             fontsize=7.4, color="#666", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page(pdf, "二、合理使用率的推导与分腿资金占用",
               "1x 占用 → 三条约束取最小 → 合理使用率；再拆开看每条腿各占多少资金")
    WSV = {"3leg": 0.5556, "4leg": 0.50, "best": 0.5376}
    rows = [["组合", "1x 占用", "卖方30%→k", "占用70%→k", "合理使用率", "杠杆", "卡在哪儿"]]
    for tag in ["3leg", "4leg", "best"]:
        c = CONS[tag]
        rows.append([TAGCN[tag], f"{c['occ1x']*100:.1f}%",
                     f"{0.30 / (WSV[tag] * 0.25):.2f}",
                     f"{D['target'] / c['occ1x']:.2f}",
                     f"{c['use']*100:.1f}%", f"{c['k']:.2f}×", c["bind"]])
    y = table(fig, 0.06, 0.885, rows, [0.165, 0.075, 0.095, 0.095, 0.105, 0.070, 0.135], size=7.4, rowh=0.0235)

    ax = fig.add_axes([0.085, 0.520, 0.86, 0.235])
    scen = [("3leg", 0.70, "三腿\nU=70%"), ("3leg", round(CONS["3leg"]["use"], 2), "三腿\nU=53.8%★"),
            ("4leg", 0.70, "四腿\nU=70%★"), ("best", 0.70, "最优\nU=70%★")]
    xs = np.arange(len(scen))
    bottom = np.zeros(len(scen))
    for leg in ["sv", "arb", "cs", "cta"]:
        vals = []
        for tag, use, _ in scen:
            key = f"{use:.2f}"
            if key not in LO[tag]:
                key = f"{use:.1f}" if f"{use:.1f}" in LO[tag] else sorted(LO[tag])[0]
            vals.append(LO[tag].get(key, {}).get(leg, 0.0))
        ax.bar(xs, vals, bottom=bottom, color=CC[leg], label=LEGCN[leg], width=0.55)
        bottom += np.array(vals)
    ax.axhline(30, color="#c0392b", ls="--", lw=1.2)
    ax.axhline(75, color="#7f8c8d", ls=":", lw=1.2)
    ax.set_xlim(-0.55, 4.45)
    ax.text(3.34, 30, "卖方 30% 上限", fontsize=6.8, color="#c0392b", va="center")
    ax.text(3.34, 75, "总占用 75% 上限", fontsize=6.8, color="#555", va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([s_[2] for s_ in scen], fontsize=7.8)
    ax.set_ylabel("占资金 %")
    ax.set_ylim(0, 88)
    ax.set_title("分腿资金占用：三腿 70% 时卖方占 39.1%（越红线），压到 53.8% 才落回 30%", fontsize=9.2)
    ax.legend(fontsize=7.4, ncol=4, loc="upper left")
    ax.grid(alpha=0.2, axis="y")

    para(fig, 0.06, 0.470, [
        ("读法（这页是全报告的核心）", "h"),
        (f"三腿：1x 只占 24.9% 资金，看着很省；但卖方腿占 30% 上限后，名义杠杆只能到 2.16×，"
         f"对应使用率 53.8%。想冲到 70% 就是 2.81×，卖方保证金会占 39.1% —— 直接违反 config 里写死的 30% 上限。", "p"),
        (f"四腿：加了 cs 之后 1x 占用升到 33.8%，杠杆只能到 2.07×（70%）。此时卖方 25.9%、套利 18.0%、"
         f"对冲 23.6%、CTA 2.5%，四条都在限额内 —— 合规，但资金效率被对冲腿吃掉一大块。", "p"),
        (f"最优用法：1x 占用 35.0%（因为 ERC 把 cs 权重给到 10.7%），70% 时杠杆 2.00×，卖方 26.9% 仍合规。", "p"),
        ("结论：所谓「合理资金使用率」= min(卖方 30% 约束, 总占用 70% 约束)。三腿是 53.8%，四腿是 70%。"
         "把三腿硬拉到 70% 不是更激进，是违规。", "q"),
    ], size=8.5)

    def lo(tag, use):
        key = f"{use:.2f}"
        if key not in LO[tag]:
            best_key = min(LO[tag], key=lambda k2: abs(float(k2) - use))
            key = best_key
        return LO[tag][key]

    rows2 = [["场景", "杠杆", "卖方占用%", "套利占用%", "对冲占用%", "CTA 占用%", "合计占用%", "卖方是否越线"]]
    for tag, use, nm in [("3leg", 0.70, "三腿 U=70%"), ("3leg", round(CONS["3leg"]["use"], 2), "三腿 U=53.8%★"),
                         ("4leg", 0.70, "四腿 U=70%★"), ("best", 0.70, "最优 U=70%★")]:
        d = lo(tag, use)
        k = use / CONS[tag]["occ1x"]
        tot = sum(d.values())
        rows2.append([nm, f"{k:.2f}×", f"{d.get('sv', 0):.1f}", f"{d.get('arb', 0):.1f}",
                      f"{d.get('cs', 0):.1f}", f"{d.get('cta', 0):.1f}", f"{tot:.1f}",
                      "越线！" if d.get("sv", 0) > 30.5 else "合规"])
    table(fig, 0.06, 0.225, rows2, [0.155, 0.062, 0.095, 0.095, 0.095, 0.088, 0.095, 0.095], size=7.4, rowh=0.0245)
    pdf.savefig(fig)
    plt.close(fig)


def _curve_page(pdf, tag, title, sub):
    fig = page(pdf, title, sub)
    ax = fig.add_axes([0.085, 0.585, 0.86, 0.29])
    cols = plt.cm.viridis(np.linspace(0.15, 0.85, len(uses(tag))))
    for col, use in zip(cols, uses(tag)):
        key = f"{tag}|{use:.2f}"
        if key not in NAV:
            continue
        s = NAV[key]
        star = abs(use - CONS[tag]["use"]) < 1e-6
        ax.plot(s.index, (s / C0).to_numpy(), lw=2.4 if star else 1.4, color=col,
                label=f"{lab(tag, use)}（k={R[key]['lev']:.2f}×）　年化 {R[key]['cagr']:.2f}%")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_ylabel("净值（本金 1000 万 → 1.0）")
    ax.set_title(f"资金曲线：{TAGCN[tag]}（不同资金使用率）", fontsize=10)
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)
    _ticks(ax)

    ax2 = fig.add_axes([0.085, 0.435, 0.86, 0.115])
    for col, use in zip(cols, uses(tag)):
        key = f"{tag}|{use:.2f}"
        if key in OCC:
            ax2.plot(OCC.index, OCC[key].to_numpy(), lw=1.4 if abs(use - CONS[tag]["use"]) > 1e-6 else 2.2, color=col)
    ax2.axhline(75, color="#c0392b", ls="--", lw=1.0)
    ax2.text(OCC.index[-1], 70.5, "自查线 75%", fontsize=6.6, color="#c0392b", ha="right")
    ax2.set_ylabel("占用 %")
    ax2.set_ylim(0, max(92, float(np.nanmax(OCC[[f"{tag}|{u:.2f}" for u in uses(tag) if f"{tag}|{u:.2f}" in OCC]].to_numpy())) + 6))
    ax2.set_title("保证金占用路径（固定名义、不主动调仓）", fontsize=8.6)
    ax2.grid(alpha=0.22)
    _ticks(ax2, 3)

    rows = [["资金使用率", "杠杆", "年化%", "波动%", "最大回撤%", "Calmar", "Sharpe", "累计%", "最差单日%", "占用峰值%"]]
    for use in uses(tag):
        key = f"{tag}|{use:.2f}"
        if key not in R:
            continue
        p = R[key]
        rows.append([f"{'★' if abs(use - CONS[tag]['use']) < 1e-6 else ''}{use*100:.1f}%", f"{p['lev']:.2f}×",
                     f"{p['cagr']:.2f}", f"{p['vol']:.2f}", f"{p['mdd']:.2f}", f"{p['calmar']:.2f}",
                     f"{p['sharpe']:.2f}", f"{p['total']:.2f}", f"{p['worst1']:.2f}",
                     f"{float(OCC[key].max()):.1f}" if key in OCC else "—"])
    y = table(fig, 0.06, 0.395, rows, [0.118, 0.075, 0.072, 0.072, 0.088, 0.068, 0.068, 0.072, 0.078, 0.088],
              size=7.6, rowh=0.0235)
    return fig, y


def p4(pdf):
    fig, y = _curve_page(pdf, "3leg", "三、三腿（卖方 + 套利 + CTA）的资金曲线",
                         "本金 1000 万；★ 是「用满还合规」的合理档（53.8%），70%/85% 只作对照（会破卖方 30% 上限）")
    para(fig, 0.06, y - 0.02, [
        ("三腿的资金效率其实很高", "h"),
        (f"1x 名义只占 24.9% 资金，所以 53.8% 的使用率就拿到了 2.16× 杠杆：年化 {R['3leg|0.54']['cagr']:.2f}%、"
         f"波动 {R['3leg|0.54']['vol']:.2f}%、最大回撤 {R['3leg|0.54']['mdd']:.2f}%，Calmar {R['3leg|0.54']['calmar']:.2f}；"
         f"1000 万本金 10.5 个月赚 {R['3leg|0.54']['total']:.1f}%（约 {1000*R['3leg|0.54']['total']/100:.0f} 万）。", "p"),
        (f"加杠杆的边际效果很清楚：50%→53.8%→70%→85%，年化 {R['3leg|0.50']['cagr']:.2f}% → {R['3leg|0.54']['cagr']:.2f}% → "
         f"{R['3leg|0.70']['cagr']:.2f}% → {R['3leg|0.85']['cagr']:.2f}%，但 Calmar 是 "
         f"{R['3leg|0.50']['calmar']:.2f} → {R['3leg|0.54']['calmar']:.2f} → {R['3leg|0.70']['calmar']:.2f} → "
         f"{R['3leg|0.85']['calmar']:.2f}（单调下降）。也就是说：每加 10% 使用率，多赚约 1.3pp、多亏约 0.5pp。", "p"),
        ("占用路径（中间那条小图）：三腿最紧的时候也只到 53.7%，离 75% 自查线很远 —— 这是它最舒服的地方，"
         "回撤浅（−1.72%）、权益几乎不缩，占用不会被动升高。", "p"),
        ("但是：53.8% 已经有 2.16× 名义了。如果哪天卖方保证金整体上调 30%（2020 年 3 月、2022 年 3 月都发生过），"
         "占用直接到 69.9%；上调 50% 到 80.6%，就要减仓 7%。这是「合理」之外必须留的缓冲。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig, y = _curve_page(pdf, "4leg", "四、四腿（+ 股指对冲）的资金曲线",
                         "★ 是 70% 使用率（1x 已占 33.8%，加了 cs 之后资金效率下降，天花板只能到 70%）")
    p70 = R["4leg|0.70"]
    para(fig, 0.06, y - 0.02, [
        ("多一条对冲腿，资金效率掉一截", "h"),
        (f"同样 70% 使用率：三腿（若强行 70%）年化 {R['3leg|0.70']['cagr']:.2f}%，四腿只有 {p70['cagr']:.2f}% —— 差 "
         f"{R['3leg|0.70']['cagr'] - p70['cagr']:.2f}pp。原因不是模型，是 cs 腿的资金占用系数 1.14："
         f"它吃掉 23.6% 的资金，2026 年却只贡献 3.24% 的毛收益（还被贴水吃掉一部分）。", "p"),
        (f"四腿的波动 {p70['vol']:.2f}% vs 三腿 5.60%，回撤 {p70['mdd']:.2f}% vs −2.39% —— 分散是真的，"
         f"但它换来的不是「同等风险下更高收益」，而是「更低风险同时更低收益」。Calmar 1.95 vs 3.75，"
         f"风险调整后仍然是三腿赢。", "p"),
        ("一个实用结论：如果一定要持有对冲腿（为了 β 中性、为了客户观感、为了股灾保护），"
         "那就接受 Calmar 从 3.75 掉到 1.95；但要把它压到 5% 权重、并且改用 20 日持有期 + 固定手数对冲，"
         "否则 1.14 的资金占用系数会让你越拿越亏。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p6(pdf):
    fig = page(pdf, "五、每条腿用它自己最合适的微调用法 · 资金曲线",
               "卖方=减仓开关 / 套利=波动预算缩放 / CTA=斜率闸门+波动止损 / 股指=波动择时；ERC 配权，使用率 70%")
    ax = fig.add_axes([0.085, 0.605, 0.86, 0.275])
    s = NAV["best|0.70"]
    ax.plot(s.index, (s / C0).to_numpy(), color="#27ae60", lw=2.4,
            label=f"★ 最优用法 U=70%（k=2.00×）　年化 {R['best|0.70']['cagr']:.2f}%")
    ax.plot(s.index, (NAV["3leg|0.54"] / C0).to_numpy(), color="#8e44ad", lw=1.5, ls="--",
            label=f"对照：三腿统一框架 U=53.8%（k=2.16×）　年化 {R['3leg|0.54']['cagr']:.2f}%")
    ax.plot(s.index, (NAV["4leg|0.70"] / C0).to_numpy(), color="#e67e22", lw=1.5, ls="--",
            label=f"对照：四腿统一框架 U=70%（k=2.07×）　年化 {R['4leg|0.70']['cagr']:.2f}%")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_ylabel("净值（本金 1000 万）")
    ax.set_title("同样 1000 万本金、同样在合规区间内，三条资金曲线差多少", fontsize=10)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)
    _ticks(ax)

    rows = [["口径", "使用率", "杠杆", "年化%", "波动%", "回撤%", "Calmar", "Sharpe", "赚（万元）"]]
    for key, nm in [("best|0.70", "最优用法（微调）"), ("best|0.50", "最优用法 · 保守 50%"),
                    ("best|0.85", "最优用法 · 激进 85%"), ("3leg|0.54", "三腿统一框架 · 合理 53.8%"),
                    ("4leg|0.70", "四腿统一框架 · 70%")]:
        p = R[key]
        rows.append([nm, f"{p['use']:.1f}%", f"{p['lev']:.2f}×", f"{p['cagr']:.2f}", f"{p['vol']:.2f}",
                     f"{p['mdd']:.2f}", f"{p['calmar']:.2f}", f"{p['sharpe']:.2f}",
                     f"{1000 * p['total'] / 100:,.0f}"])
    y = table(fig, 0.06, 0.565, rows, [0.250, 0.080, 0.068, 0.075, 0.075, 0.072, 0.070, 0.070, 0.092],
              size=7.6, rowh=0.0235)

    para(fig, 0.06, y - 0.022, [
        ("这才是「用微调模型 + 合理资金使用率」该有的样子", "h"),
        (f"最优用法在 70% 使用率（2.00× 杠杆）下：年化 {R['best|0.70']['cagr']:.2f}%、波动 {R['best|0.70']['vol']:.2f}%、"
         f"最大回撤 {R['best|0.70']['mdd']:.2f}%、Calmar {R['best|0.70']['calmar']:.2f}、Sharpe {R['best|0.70']['sharpe']:.2f}；"
         f"1000 万本金 10.5 个月赚 {1000*R['best|0.70']['total']/100:,.0f} 万。", "p"),
        (f"对比三腿统一框架（53.8%）{R['3leg|0.54']['cagr']:.2f}%/Calmar {R['3leg|0.54']['calmar']:.2f}：多赚 "
         f"{R['best|0.70']['cagr'] - R['3leg|0.54']['cagr']:.2f}pp，回撤只多 {abs(R['best|0.70']['mdd']) - abs(R['3leg|0.54']['mdd']):.2f}pp。"
         "这个差距不是杠杆带来的（杠杆只有 2.00× vs 2.16×），全部来自「四条腿各用各的正确用法」。", "p"),
        (f"对照实盘影子（趋势加强版 45/20/10/25，2.03×，年化 11.49%、Calmar 2.88）：最优用法在同一杠杆下高 "
         f"{R['best|0.70']['cagr'] - 11.49:.1f}pp 年化、Calmar 高 {R['best|0.70']['calmar'] - 2.88:.2f}。"
         "但注意口径差异：影子是 2022-2026 四年样本（含趋势大年），本报告是 2026 单年（震荡市），不能直接比大小。", "p"),
        ("again：11 个月、Sharpe 2.73 —— 长期会衰减。这份报告的意义是「配置对了能到哪」，不是「明年能赚 14%」。", "q"),
    ], size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p7(pdf):
    fig = page(pdf, "六、同等使用率（70%）下的资金效率对比",
               "同样 1000 万、同样 70% 占用，钱花在哪条腿上决定了赚多少")
    ax = fig.add_axes([0.085, 0.675, 0.40, 0.19])
    names = ["3leg|0.70", "4leg|0.70", "best|0.70"]
    nms = ["三腿 70%\n(超卖方上限)", "四腿 70%", "最优用法 70%"]
    cagr = [R[k]["cagr"] for k in names]
    cols = ["#95a5a6", "#e67e22", "#27ae60"]
    ax.bar(range(3), cagr, color=cols, width=0.55)
    for i, v in enumerate(cagr):
        ax.text(i, v + 0.3, f"{v:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(nms, fontsize=7.6)
    ax.set_ylabel("年化 %")
    ax.set_title("① 同样 70% 资金使用率下的年化", fontsize=9.4)
    ax.grid(alpha=0.2, axis="y")

    ax2 = fig.add_axes([0.555, 0.675, 0.39, 0.19])
    eff = []
    for k in names:
        p = R[k]
        occ = float(OCC[k].mean()) if k in OCC else p["use"]
        eff.append(p["cagr"] / occ * 100)
    ax2.bar(range(3), eff, color=cols, width=0.55)
    for i, v in enumerate(eff):
        ax2.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=8)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(nms, fontsize=7.6)
    ax2.set_ylabel("每 100% 占用换来的年化 %")
    ax2.set_title("② 资金效率（年化 ÷ 平均占用）", fontsize=9.4)
    ax2.grid(alpha=0.2, axis="y")

    rows = [["组合（70% 使用率）", "杠杆", "年化%", "波动%", "回撤%", "Calmar", "平均占用%", "资金效率", "风险贡献 TOP"],
            ]
    for k, nm in zip(names, ["三腿", "四腿", "最优用法"]):
        p = R[k]
        occ = float(OCC[k].mean())
        eff_v = p["cagr"] / occ * 100
        rows.append([nm, f"{p['lev']:.2f}×", f"{p['cagr']:.2f}", f"{p['vol']:.2f}", f"{p['mdd']:.2f}",
                     f"{p['calmar']:.2f}", f"{occ:.1f}", f"{eff_v:.1f}",
                     "卖方(39%)" if k.startswith("3leg") else ("对冲(24%)" if k.startswith("4leg") else "卖方(27%)")])
    y = table(fig, 0.06, 0.635, rows, [0.175, 0.062, 0.072, 0.072, 0.070, 0.068, 0.092, 0.078, 0.115],
              size=7.6, rowh=0.0265)

    ax3 = fig.add_axes([0.085, 0.335, 0.86, 0.145])
    LN = {"sv": 5.87, "arb": 1.58, "cta": 51.61, "cs": 3.24}          # 最优用法各腿年化（2026 样本外）
    LU = {"sv": 1.795, "arb": 1.083, "cta": 14.34, "cs": 3.59}        # 统一框架各腿年化
    legs4 = ["sv", "arb", "cs", "cta"]
    W3n = {"sv": 0.5556, "arb": 0.3333, "cta": 0.1111}
    W4n = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
    WBn = {k: D["cons"]["best"]["occ1x"] * 0 + CONS["best"]["use"] / CONS["best"]["occ1x"] for k in ["x"]}
    k3 = 0.70 / CONS["3leg"]["occ1x"]
    k4 = 0.70 / CONS["4leg"]["occ1x"]
    kb = 0.70 / CONS["best"]["occ1x"]
    from importlib import util as _u
    bw_ = json.load(open(F3 / "ft3_stats.json", encoding="utf-8"))["best|ercw"]
    ser = {"三腿 70%": [W3n.get(L, 0) * k3 * LU[L] for L in legs4],
           "四腿 70%": [W4n.get(L, 0) * k4 * LU[L] for L in legs4],
           "最优用法 70%": [bw_.get(L, 0) * kb * LN[L] for L in legs4]}
    xs2 = np.arange(4)
    for i, (nm, vals) in enumerate(ser.items()):
        ax3.bar(xs2 + (i - 1) * 0.27, vals, width=0.25, label=nm,
                color=["#95a5a6", "#e67e22", "#27ae60"][i])
        for xx, vv in zip(xs2 + (i - 1) * 0.27, vals):
            if vv > 0.25:
                ax3.text(xx, vv + 0.1, f"{vv:.1f}", ha="center", fontsize=6.6)
    ax3.set_xticks(xs2)
    ax3.set_xticklabels([LEGCN[L] for L in legs4], fontsize=7.6)
    ax3.set_ylabel("收益贡献 pp")
    ax3.set_title("③ 70% 使用率下的收益贡献拆解（权重 × 杠杆 × 该腿年化）：四腿的 cs 只贡献 0.7pp，最优用法的 CTA 贡献 5.6pp", fontsize=8.8)
    ax3.legend(fontsize=7, ncol=3)
    ax3.grid(alpha=0.2, axis="y")

    para(fig, 0.06, 0.290, [
        ("三条结论", "h"),
        ("① 同样 70% 占用：最优用法 13.91% > 三腿 8.97% > 四腿 6.92% —— 差距不在杠杆，在「钱锁在对冲腿上」。", "p"),
        (f"② 资金效率（每 100% 占用换多少年化）：最优用法 {eff[2]:.1f} > 三腿 {eff[0]:.1f} > 四腿 {eff[1]:.1f}。"
         "四腿最低，因为 cs 腿 1.14 的资金系数把效率拉下来了 —— 它的 23.6% 资金只换 3.2% 年化（≈13，效率仅 0.14）。", "p"),
        ("③ 三腿在 70% 下年化最高是因为它没有 cs 腿拖累，但卖方保证金会到 39%（违规）。"
         "把三腿压到 53.8% 后年化 7.22%，仍然高于四腿 70% 的 6.92% —— 说明「加对冲」在这组样本里纯粹是花钱买分散。", "p"),
        ("如果客户/合规要求必须 β 中性，那这个问题没有解：要么接受 6.9%，要么把对冲腿的资金来源改成「用 CTA 的多头替代一部分多头篮子」"
         "（把 cs 的资金占用从 1.14 降到 0.3 左右），这需要改结构，不是调参数。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p8(pdf):
    fig = page(pdf, "七、保证金压力测试：这个使用率扛得住吗",
               "测试三件事：最差行情 × 杠杆、交易所提保证金、以及两者同时发生")
    ax = fig.add_axes([0.085, 0.685, 0.40, 0.185])
    hikes = [0, 20, 30, 50, 100]
    xs = np.arange(len(hikes))
    for tag, col, lb in [("3leg", "#8e44ad", "三腿 53.8%"), ("4leg", "#e67e22", "四腿 70%")]:
        occ = [STRESS[tag]["hike"][i]["静态占用%"] for i in range(len(hikes))]
        ax.plot(xs, occ, "o-", color=col, lw=1.8, label=lb)
    ax.plot(xs, [STRESS["best"]["hike"][i]["静态占用%"] for i in range(len(hikes))], "s--", color="#27ae60",
            lw=1.4, label="最优用法 70%")
    ax.axhline(75, color="#c0392b", ls="--", lw=1.1)
    ax.axhline(100, color="#7f1d1d", ls=":", lw=1.1)
    ax.text(0.05, 77, "自查线 75%", fontsize=6.8, color="#c0392b")
    ax.text(0.05, 102, "追保线 100%", fontsize=6.8, color="#7f1d1d")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"+{h}%" for h in hikes], fontsize=7.4)
    ax.set_xlabel("交易所提高保证金比例")
    ax.set_ylabel("静态占用 %")
    ax.set_title("③ 只提保证金、不动仓位时的占用", fontsize=9.4)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.22)

    rows = [["组合", "情形", "资金盈亏%", "冲击后占用%", "超 75% 自查线", "需减仓%", "会不会追保"]]
    for tag, nm in [("3leg", "三腿 53.8%"), ("4leg", "四腿 70%")]:
        for r in STRESS[tag]["worst"]:
            rows.append([nm, r["冲击"], f"{r['资金盈亏%']:.2f}", f"{r['冲击后占用%']:.1f}",
                         "是" if r["超75%"] else "否", f"{r['需减仓%']:.1f}", "不会"])
    y = table(fig, 0.06, 0.645, rows, [0.14, 0.10, 0.105, 0.125, 0.125, 0.10, 0.11], size=7.5, rowh=0.0235)

    rows2 = [["组合", "最难情形", "资金盈亏%", "占用%", "会不会追保（占用 >100%）"]]
    for tag, nm in [("3leg", "三腿 53.8%"), ("4leg", "四腿 70%")]:
        for r in STRESS[tag]["joint"]:
            rows2.append([nm, r["情形"], f"{r['资金盈亏%']:.1f}", f"{r['占用%']:.1f}",
                          "会" if r["会追保"] else "不会"])
    y2 = table(fig, 0.06, y - 0.03, rows2, [0.14, 0.20, 0.115, 0.09, 0.30], size=7.5, rowh=0.0235)

    para(fig, 0.06, y2 - 0.028, [
        ("判读", "h"),
        ("• 只被行情打：三腿最差 5 日亏资金 1.45%、四腿 1.96%，占用升到 54.5% / 71.4%，都还在 75% 以内 → 不需要被动减仓。"
         "这是 2026 年 11 个月的实测最差值，不是假设。", "p"),
        ("• 只提保证金：三腿要 +50% 才破 75%（需减仓 7%）、+100% 才追保；四腿 +20% 就破 75%（需减仓 10.7%）、"
         "+50% 就追保（需减仓 28.6%）。→ 四腿必须预留「提保 20%」的缓冲，也就是实际使用率别超过 60%。", "p"),
        ("• 两者一起（最难的情形）：四腿在「最差 5 日 + 提保 50%」下占用 107%，会追保 —— 这是必须提前算好的尾部。"
         "三腿在所有组合情形下都没到追保线。", "p"),
        ("可执行的风控参数（建议写进 config）：三腿 target_usage 53%、四腿 target_usage 60%（不是 70%），"
         "hard_cap 保持 75%，并加一条「交易所提保 ≥20% 时，次日按比例减到 target」的自动规则。", "q"),
    ], size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p9(pdf):
    fig = page(pdf, "八、最低资金门槛：小资金跑不动在哪一步",
               "资金不足时，cs 手数 / 套利包数 / 卖方组数无法整数化，颗粒度会把权重扭曲")
    rows = [["资金", "cs 手数", "套利包", "卖方组", "cs 名义×", "套利名义×", "卖方名义×", "CTA 名义×", "实际占用%", "年化%", "回撤%", "Calmar"]]
    for r in LADDER["4leg"]:
        rows.append([f"{r['C万']}万", r["cs手"], r["套利包"], r["卖方组"], f"{r['cs名义×']:.2f}",
                     f"{r['arb名义×']:.2f}", f"{r['sv名义×']:.2f}", f"{r['cta名义×']:.2f}",
                     f"{r['占用%']:.1f}", f"{r['年化%']:.2f}", f"{r['回撤%']:.2f}", f"{r['Calmar']:.2f}"])
    y = table(fig, 0.06, 0.878, rows, [0.075, 0.062, 0.062, 0.062, 0.075, 0.085, 0.082, 0.082, 0.085, 0.062, 0.062, 0.062],
              size=7.2, rowh=0.0225)
    fig.text(0.06, y - 0.004, "四腿（合理使用率 70%）：1 手 IM 对冲要 120 万篮子名义 → 资金 <800 万时 cs 只能为 0 手，"
                              "组合自动退化成三腿（回撤更小、年化也更低）。", fontsize=7.4, color="#666", va="top")

    rows2 = [["资金", "套利包", "卖方组", "套利名义×", "卖方名义×", "CTA 名义×", "实际占用%", "年化%", "回撤%", "Calmar"]]
    for r in LADDER["3leg"]:
        rows2.append([f"{r['C万']}万", r["套利包"], r["卖方组"], f"{r['arb名义×']:.2f}", f"{r['sv名义×']:.2f}",
                      f"{r['cta名义×']:.2f}", f"{r['占用%']:.1f}", f"{r['年化%']:.2f}", f"{r['回撤%']:.2f}",
                      f"{r['Calmar']:.2f}"])
    y2 = table(fig, 0.06, y - 0.045, rows2, [0.095, 0.075, 0.075, 0.09, 0.09, 0.085, 0.10, 0.075, 0.075, 0.07],
               size=7.4, rowh=0.0225)

    L3 = LADDER["3leg"]
    L4 = LADDER["4leg"]
    d3 = {r["C万"]: r for r in L3}
    d4 = {r["C万"]: r for r in L4}
    para(fig, 0.06, y2 - 0.03, [
        ("门槛从哪来", "h"),
        ("套利 1 包保证金 36 万（124 万名义）；卖方 1 组 20 万保证金（80 万名义）；cs 1 手对冲 120 万篮子名义。"
         "资金太小，这几条腿只能取整，实际权重会偏离设计值，占用用不满 → 收益自然打折。", "p"),
        (f"三腿：200 万就能跑（1 包套利 + 3 组卖方，占用 50.9%），年化 {d3[200]['年化%']:.2f}%、Calmar {d3[200]['Calmar']:.2f}；"
         f"300 万（1 包 + 4 组）年化 {d3[300]['年化%']:.2f}% 但 Calmar {d3[300]['Calmar']:.2f} 最高（波动只有 {d3[300]['波动%']:.2f}%）；"
         f"1000 万回到设计值 7.16%/占用 50.9%；规模再往上只提升 0.05pp（5000 万 7.21%）。"
         "→ 三腿没有明显门槛，200 万就能跑出设计值。", "p"),
        (f"四腿：800 万才有第 1 手 IM 对冲（此前 cs=0，等于三腿）。加进 1 手后占用从 40.9% 跳到 62.6%、"
         f"回撤从 −1.27% 扩大到 −2.93%、Calmar 从 {d4[500]['Calmar']:.2f} 掉到 {d4[800]['Calmar']:.2f}；"
         f"3000 万（5 手）才回到 6.87%。→ 对冲腿有明显门槛，800 万以下硬上不划算。", "p"),
        ("若只有 200~500 万：跑三腿（200 万起），尾部保护用 IM 虚值 put（成本约 1~2%/年，不占保证金），"
         "而不是硬塞一条 1.14 资金系数的对冲腿。若必须 β 中性，就接受 5.9~6.2% 的年化（比三腿少约 1pp）。", "q"),
    ], size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def p10(pdf):
    fig = page(pdf, "九、资金占用怎么管：固定名义 / 月度拉回 / 自动减仓",
               "同一个组合，三种占用管理方式的差别（三腿 53.8%、四腿 70%、最优 70%）")
    ax = fig.add_axes([0.085, 0.635, 0.86, 0.245])
    ax.plot(NAV["3leg|0.54"].index, (NAV["3leg|0.54"] / C0).to_numpy(), color="#8e44ad", lw=2.2,
            label=f"三腿 · 固定名义（年化 {DYN['3leg']['fixed_notional']['cagr']:.2f}%）")
    ax.plot(RELEV.index, (RELEV["relever_3leg"] / C0).to_numpy(), color="#8e44ad", lw=1.2, ls="--",
            label=f"三腿 · 每月拉回目标占用（{DYN['3leg']['monthly_relever']['cagr']:.2f}%）")
    ax.plot(NAV["best|0.70"].index, (NAV["best|0.70"] / C0).to_numpy(), color="#27ae60", lw=2.2,
            label=f"最优用法 · 固定名义（{DYN['best']['fixed_notional']['cagr']:.2f}%）")
    ax.plot(RELEV.index, (RELEV["relever_best"] / C0).to_numpy(), color="#27ae60", lw=1.2, ls="--",
            label=f"最优用法 · 每月拉回（{DYN['best']['monthly_relever']['cagr']:.2f}%）")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_ylabel("净值（1000 万本金）")
    ax.set_title("固定名义 vs 每月把占用拉回目标：差距全部来自「赚钱后减仓」的再平衡拖累", fontsize=9.6)
    ax.legend(fontsize=7.4, loc="upper left")
    ax.grid(alpha=0.25)
    _ticks(ax)

    rows = [["组合", "占用管理", "年化%", "波动%", "回撤%", "Calmar", "占用峰值%", "超75%天数", "自动减仓次数", "平均杠杆"],
            ]
    for tag, nm in [("3leg", "三腿 53.8%"), ("4leg", "四腿 70%"), ("best", "最优用法 70%")]:
        fn = DYN[tag]["fixed_notional"]
        mr = DYN[tag]["monthly_relever"]
        at = DYN[tag]["auto_trim"]
        rows.append([nm, "固定名义（不调）", f"{fn['cagr']:.2f}", f"{fn['vol']:.2f}", f"{fn['mdd']:.2f}",
                     f"{fn['calmar']:.2f}", f"{fn['occ_max']:.1f}", fn["days_above75"], "—", f"{CONS[tag]['k']:.2f}×"])
        rows.append(["", "每月拉回目标", f"{mr['cagr']:.2f}", f"{mr['vol']:.2f}", f"{mr['mdd']:.2f}",
                     f"{mr['calmar']:.2f}", "—", "—", "—", f"{mr['avg_lev']:.2f}×"])
        rows.append(["", "超75%自动减仓", f"{at['cagr']:.2f}", f"{at['vol']:.2f}", f"{at['mdd']:.2f}",
                     f"{at['calmar']:.2f}", "—", "—", at["n_trim"], f"{at['avg_lev']:.2f}×"])
    y = table(fig, 0.06, 0.595, rows, [0.115, 0.135, 0.072, 0.072, 0.070, 0.066, 0.082, 0.082, 0.092, 0.072],
              size=7.2, rowh=0.0215)

    para(fig, 0.06, y - 0.02, [
        ("怎么选", "h"),
        ("固定名义（不调仓）：权益涨了占用自动降到目标以下、亏了自动升高，操作量最小，但回撤时占用会顶到上限。"
         f"三腿 11 个月峰值 53.7%、四腿 74.9%（超 75% 的 0 天，因为峰值刚好卡在线上）。", "p"),
        ("每月拉回目标：把占用钉在目标上，等于「赚钱后加仓、亏钱后减仓」，波动更平滑（三腿波动 4.30→4.11），"
         f"但年化会掉 0.7~1.1pp（三腿 {DYN['3leg']['fixed_notional']['cagr']:.2f}%→{DYN['3leg']['monthly_relever']['cagr']:.2f}%，"
         f"最优 {DYN['best']['fixed_notional']['cagr']:.2f}%→{DYN['best']['monthly_relever']['cagr']:.2f}%）—— 这是再平衡拖累，正常。", "p"),
        (f"超 75% 自动减仓：本样本里几乎不触发（三腿 0 次、四腿 0 次、最优 0 次），因为它只在极端行情才动。"
         "它的价值不是收益，而是「把追保风险整段消掉」——建议作为硬规则保留，别指望它赚钱。", "p"),
        ("实操推荐：占用以「每日监控 + 月度拉回」为主、自动减仓作为保险；目标占用设成「三腿 53%、四腿 60%」，"
         "给提保和回撤各留 10pp 余量。", "q"),
    ], size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def p11(pdf):
    fig = page(pdf, "十、结论：合理的资金使用率是「约束解」，不是「越大越好」",
               "把这份报告变成三条可以写进 config 的参数")

    para(fig, 0.06, 0.888, [
        ("直接回答「加多少资金使用率才合理」", "h"),
        (f"三腿：53.8%（受「期权卖方 ≤30% 资金」约束），杠杆 2.16×，年化 {R['3leg|0.54']['cagr']:.2f}%、"
         f"回撤 {R['3leg|0.54']['mdd']:.2f}%、Calmar {R['3leg|0.54']['calmar']:.2f}。"
         f"如果不管卖方上限硬上 70%，年化 {R['3leg|0.70']['cagr']:.2f}% 但卖方保证金占 39%，属于违规杠杆。", "p"),
        (f"四腿：70%（受「总占用 ≤70%」约束），杠杆 2.07×，年化 {R['4leg|0.70']['cagr']:.2f}%、回撤 {R['4leg|0.70']['mdd']:.2f}%、"
         f"Calmar {R['4leg|0.70']['calmar']:.2f}。想加尾部保护又不想降收益，只能改结构（把 cs 的 1.14 资金系数降下来），不能靠调参数。", "p"),
        (f"最优用法（每条腿各用各的正确用法）：70% 是天花板，杠杆 2.00×，年化 {R['best|0.70']['cagr']:.2f}%、"
         f"回撤 {R['best|0.70']['mdd']:.2f}%、Calmar {R['best|0.70']['calmar']:.2f} —— 这是目前「合规 + 可执行」范围内的最好结果。", "p"),
    ], size=8.6)

    para(fig, 0.06, 0.615, [
        ("三条建议写进 portfolio/config.yaml", "h"),
        ("① `margin_rule.target_usage`: 三腿档 0.53、四腿档 0.60、hard_cap 保持 0.75；"
         "并新增「交易所提保 ≥20% → 次日减到 target」的自动规则（四腿在提保 20% 时占用即到 84%）。", "b"),
        ("② 卖方单独限额按「资金占用」而非「名义权重」表达：`option_sell.capital_cap = 0.30`，"
         "因为名义权重 55.6% 在不同使用率下对应的保证金占用可以从 30% 跳到 47%。", "b"),
        ("③ 四腿的 cs 腿加一条最小规模检查：`if capital < 8e6: skip cs_leg`（1 手 IM 对冲要 120 万篮子名义，"
         "800 万以下无法整数化），并在 <500 万时改用 IM 虚值 put 做尾部保护（成本 1~2%/年，不占资金）。", "b"),
    ], size=8.6)

    para(fig, 0.06, 0.395, [
        ("这份报告的边界（必须一起看）", "h"),
        ("• 资金侧参数（MARGIN 0.25/0.29/0.12/1.14、CASH_YIELD 1.5%）全部沿用项目既有文件，"
         "没有重新标定；真实保证金率随品种/IV/交易所政策波动，误差主要来自这里（±3pp 量级）。", "p"),
        ("• 收益侧仍是 2026-01~11 这 211 天、四条腿「日均仓 1」的名义收益 × 杠杆。样本短、单一市场状态，"
         "Sharpe 2.7 长期不可持续（项目实盘影子四年 Sharpe 1.43）。", "p"),
        ("• 未建模：期权卖方的跳空穿透（停板时平不掉）、做市冲击成本、保证金日内波动、T+1 结算时滞。"
         "这些都会让真实回撤比纸面深 0.5~1pp。", "p"),
    ], size=8.6)

    rows = [["本报告产出", "路径（根目录 D:\\tf3，归档目录 报告归档_20261204_资金使用率版_三腿四腿\\）"],
            ["PDF（本文件）", "00_三腿四腿×微调模型_资金使用率版.pdf（11 页）"],
            ["资金换算脚本", r"tf_leg_lab\ft3leg_capital.py（读 out/ft3/ft3_*.csv，5 秒）"],
            ["出图脚本", r"tf_leg_lab\ft3leg_capital_report.py"],
            ["中间数据", r"tf_leg_lab\out\ft3\cap_*.json + cap_*.csv"],
            ["图（可单独引用）", r"figs\p01~p11.png"]]
    table(fig, 0.06, 0.235, rows, [0.24, 0.62], size=7.4, rowh=0.0235)

    fig.text(0.06, 0.085, "免责声明：以上为模型能力与资金效率测评，不构成任何投资建议；历史回测不代表未来表现，杠杆会放大亏损。",
             fontsize=8.0, color="#7b241c")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    pdf_path = ARC / "00_三腿四腿×微调模型_资金使用率版.pdf"

    class _PW:
        def __init__(self, pdf):
            self.pdf, self.n = pdf, 0

        def savefig(self, fig):
            self.n += 1
            fig.savefig(FIG / f"p{self.n:02d}.png", dpi=100)
            self.pdf.savefig(fig)

    with PdfPages(pdf_path) as pdf:
        w = _PW(pdf)
        for fn in [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11]:
            fn(w)
            print("  ok", fn.__name__, flush=True)
    print("PDF ->", pdf_path, flush=True)


if __name__ == "__main__":
    main()
