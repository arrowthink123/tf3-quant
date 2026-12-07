"""周内 15m 突破策略回测 —— PDF 报告（2026-12-05）。

读 tf_leg_lab/out/wk15/*（wk15.py 生成），输出
    报告归档_20261205_周内15m突破/
        00_周内15m突破策略回测.pdf + figs/p*.png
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
O = BASE / "tf_leg_lab" / "out" / "wk15"
ARC = BASE / "报告归档_20261205_周内15m突破"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

S = json.load(open(O / "wk15_stats.json", encoding="utf-8"))
T = pd.read_csv(O / "wk15_trades.csv", parse_dates=["wk"])
BY = pd.read_csv(O / "wk15_byprod.csv")
SENS = pd.read_csv(O / "wk15_sens.csv")
WK = pd.read_csv(O / "wk15_variant_weeks.csv", index_col=0)
WK.index = pd.to_datetime(WK.index)
COST = pd.read_csv(O / "wk15_cost.csv")
MAIN = S["main"]
V = S["variants"]
FULLW = S["full_weeks"]
A4 = (8.27, 11.69)
VC = {"原始（只做多·回开盘价·可重进）": "#c0392b", "原始但不重进": "#e67e22",
      "不加止损（持到周五）": "#2c7fb8", "双向 + 持到周五": "#27ae60"}


# ---------------------------------------------------------------- 版式
def _tok(t):
    buf = ""
    for ch in t:
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）「」《》—…·%+":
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
        fig.text(0.06, 0.918, sub, fontsize=9.0, color="#555", va="top")
    fig.text(0.5, 0.022, "周内 15m 突破策略回测 · 2026-08~2026-11（14 周）× 78 品种 · 不构成投资建议",
             fontsize=7.2, color="#999", ha="center")
    return fig


def para(fig, x, y, blocks, size=8.7, lh=1.55, width=104, gap=1.0):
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


def f2(v, n=2):
    return f"{v:.{n}f}".replace("-0.00", "0.00")


# ---------------------------------------------------------------- 1 封面
def p1(pdf):
    fig = page(pdf)
    m = MAIN
    v0, v1, v2, v3 = (V["原始（只做多·回开盘价·可重进）"], V["原始但不重进"],
                      V["不加止损（持到周五）"], V["双向 + 持到周五"])
    fig.text(0.06, 0.930, "周内 15m 突破策略：逐品种回测", fontsize=23, weight="bold", va="top")
    fig.text(0.06, 0.882, "开盘价 ± 1×ATR15(50) 突破做多、回到开盘价平仓、周五收盘强平", fontsize=13.5,
             va="top", color="#c0392b")
    fig.text(0.06, 0.842,
             f"数据：78 个品种的 15m 主力合约，可比样本 {len(FULLW)} 周（{FULLW[0]} ~ {FULLW[-1]}）· 组合 = 同周所有触发品种等权\n"
             f"成本：单边 2bp；未触发品种该周记 0 仓（不计入分母）", fontsize=9.4, va="top", color="#444",
             linespacing=1.7)
    fig.text(0.06, 0.790, "报告日期 2026-12-05　代码 tf_leg_lab/wk15.py + wk15_report.py",
             fontsize=8.2, color="#777", va="top")

    rows = [["口径", "笔数", "单笔胜率", "单笔均值", "组合收益", "周胜率", "备注"],
            ["你描述的原始规则", f"{m['n']}", f"{f2(m['win'],1)}%", f"{f2(m['avg'])}%",
             f"{f2(m['port']['total'])}%", f"{m['port']['win']:.0f}%", "可重进（止损后再突破再进）"],
            ["原始但不重进", f"{v1['n']}", f"{f2(v1['trade_win'],1)}%", f"{f2(v1['avg'])}%",
             f"{f2(v1['total'])}%", f"{v1['win']:.0f}%", "止损后本周不再开仓"],
            ["去掉「回开盘价」止损", f"{v2['n']}", f"{f2(v2['trade_win'],1)}%", f"{f2(v2['avg'])}%",
             f"{f2(v2['total'])}%", f"{v2['win']:.0f}%", "只持到周五收盘"],
            ["双向 + 持到周五", f"{v3['n']}", f"{f2(v3['trade_win'],1)}%", f"{f2(v3['avg'])}%",
             f"{f2(v3['total'])}%", f"{v3['win']:.0f}%", "向下突破做空（唯一为正的变体）"]]
    y = table(fig, 0.06, 0.755, rows, [0.155, 0.055, 0.075, 0.075, 0.075, 0.06, 0.245],
              ["l", "r", "r", "r", "r", "r", "l"], size=7.3)

    boxes = [
        ("① 原始规则在这 14 周是亏的：−2.49%，13/14 周亏钱",
         f"{m['n']} 笔交易，单笔胜率只有 {f2(m['win'],1)}%、均值 {f2(m['avg'])}%。"
         f"胜的那 {f2(m['win'],1)}% 平均赚 {f2(v0['avg_win'])}%，输的 {100-m['win']:.1f}% 平均亏 {f2(v0['avg_loss'])}%。\n"
         f"要打平需要 {(abs(v0['avg_loss'])/(v0['avg_win']+abs(v0['avg_loss'])))*100:.1f}% 的胜率，实际只有 {f2(m['win'],1)}% —— 差得不是一点。"),
        ("② 病根是「回到开盘价就平仓」这条规则本身",
         f"入场价 = 开盘价 + 1×ATR，止损位 = 开盘价 → 每一笔被止损的交易天生亏掉 1×ATR（约 −{abs(v0['avg_loss']):.2f}%）。"
         f"而 88.6% 的交易都被这条规则止损掉。\n把止损去掉（持到周五）胜率立刻升到 {f2(v2['trade_win'],1)}%，但均值仍 {f2(v2['avg'])}% —— 说明突破本身也没方向性。"),
        ("③ 唯一赚钱的变体：双向 + 持到周五（+4.47%，14 周）",
         f"向下突破也做空、不止损、持到周五：{v3['n']} 笔、胜率 {f2(v3['trade_win'],1)}%、均值 +{f2(v3['avg'])}%，"
         f"组合 +{f2(v3['total'])}%、最大回撤 {f2(v3['mdd'])}%。\n"
         f"但只有 14 周、且 2026 年 9-11 月是单边下跌市 —— 空头赚钱有很强的样本运气，不能当长期结论。"),
        ("④ 先说数据边界：这段回测只能做 14 周",
         "你的 15m 库里 78 个品种的数据基本都从 2026-08 下旬开始（每周品种数从 26 爬到 78），"
         "可比周只有 14 个，其中 1 周是国庆假期。\n任何结论都只能当「方向性提示」，不是可上线的统计证据。"),
    ]
    yy = 0.585
    for t, bb in boxes:
        fig.patches.append(plt.Rectangle((0.06, yy - 0.098), 0.88, 0.102, transform=fig.transFigure,
                                         facecolor="#f7f9fc", edgecolor="#dde4ee"))
        fig.text(0.072, yy - 0.010, t, fontsize=9.2, weight="bold", va="top", color="#1a3b5d")
        fig.text(0.072, yy - 0.037, bb, fontsize=8.0, va="top", color="#333", linespacing=1.7)
        yy -= 0.112

    z = 0.145
    for ln in wrap("一句话：这个策略的「入场」没问题（1×ATR 突破是标准的日内动量），问题全在「出场」—— "
                   "把止损设在开盘价，等于用 1 个 ATR 的代价去赌一个胜率只有 10% 的延续，"
                   "数学上必然亏。要救它，只有三条路：放宽止损（但突破没有延续性）、做双向（样本不够）、或者换过滤条件。", 98):
        fig.text(0.06, z, ln, fontsize=8.9, color="#7b241c", va="top")
        z -= 0.023
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 2 口径
def p2(pdf):
    fig = page(pdf, "策略口径：把你的描述写成可复现的规则", "每一个选择都写清楚，方便你对照「我当年是不是这么做的」")
    rows = [["环节", "本报告的实现", "为什么这样定"],
            ["周开盘价 P0", "该品种本周第一根 15m bar 的 open（周一 09:00 那根）",
             "夜盘 21:00 的 bar 属于周一当天，但周的第一根 bar 是周一 09:00"],
            ["ATR", "该合约 15m 的 ATR(50)：TR = max(H−L, |H−C前|, |L−C前|)，50 根均值；取「周一开盘前最后一根」的值，全周固定",
             "用周一之前的 ATR，避免用本周未来数据；全周不变=你的「开盘后定一个阈值」"],
            ["入场", "周一之后任一根 bar 的 high ≥ P0 + k×ATR（k=1）→ 做多，成交价 = max(该 bar open, 触发价)",
             "跳空高开时按开盘价成交，不占便宜"],
            ["出场①", "任一根 bar 的 low ≤ P0 → 平仓，成交价 = P0", "你的「回到开盘价就平仓」"],
            ["出场②", "本周最后一根 bar 的 close → 平仓", "你的「持有到周五收盘」"],
            ["再进场", "止损后如果本周又突破，允许再进（主口径）；另测「不重进」", "你的描述没提，所以两种都跑"],
            ["成本", "单边 2bp（另测 0 / 5bp）", "期货手续费+滑点，15m 级别的保守估计"],
            ["组合", "同一周所有触发品种等权，每个品种 1 单位名义；没触发的品种当周 0 收益、不进分母", "你的「同时多个品种一起开」"],
            ["样本", f"{len(FULLW)} 个可比周（{FULLW[0]} ~ {FULLW[-1]}），78 个品种", "15m 数据的全部可用区间（见第 3 页）"]]
    y = table(fig, 0.05, 0.868, rows, [0.09, 0.46, 0.36], ["l", "l", "l"], size=7.2)

    blocks = [
        ("h", "和你的描述可能的三个差异（请确认）"),
        ("p", "① **「开盘价」指哪根 bar**：我取周一第一根 15m 的 open。如果你当年看的是「周末收盘/周一集合竞价」，"
              "P0 会有几十个 tick 的差别，但因为是相对 ATR 的突破，影响不大。"),
        ("p", "② **ATR 用不用当天更新**：我用周一开盘前固定的 ATR（全周不变）。如果你当年是用每天滚动的 ATR，"
              "阈值会随时间漂移 —— 这条我在第 8 页做了敏感性（k=0.5~2.0），趋势是一致的。"),
        ("p", "③ **止损后再突破要不要再进**：主口径允许（2600 笔），不重进是 626 笔、结果更差（−4.80%）。"
              "两种都亏，说明不是「重进」的问题。"),
        ("h", "三个必须承认的样本问题"),
        ("p", f"① **只有 {len(FULLW)} 周**：15m 数据 2026-08 下旬才铺开，且 2026-10-05 那周是国庆（只有 13 个品种）。"
              "14 周的周收益，t 值 −3.98，看起来「显著」，但样本内的市场只有一种状态（2026 年 9-11 月的下跌市）。"),
        ("p", "② **主力合约按周切换**：每周取成交量最大的合约，跨周换月会产生价格跳空；我用「同一合约内算 ATR」规避了"
              "换月污染，但换月周的第一根 bar 仍可能有缺口。"),
        ("p", "③ **只有 78 个品种、且大半是 2026-09 才有数据**：早期几周品种数从 26 爬到 78，"
              "所以「组合」在早期其实只有十几个品种，和后期的 78 品种不可比（我按可比周对齐，但横截面的宽度仍在变）。"),
    ]
    para(fig, 0.06, y - 0.028, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 3 数据边界
def p3(pdf):
    fig = page(pdf, "数据边界：这段 15m 最多只能撑 14 周", "先把这个说清楚，后面所有数字才有正确的分寸")
    ax = fig.add_axes([0.09, 0.60, 0.82, 0.225])
    cov = {pd.Timestamp(k): v for k, v in S["cov"].items()}
    ks = sorted(cov)[-22:]
    ax.bar(ks, [cov[k] for k in ks], width=5.2, color="#2c7fb8")
    ax.axhline(20, color="#c0392b", ls=":", lw=1)
    ax.text(ks[0], 21, "≥20 个品种才算「可比周」", fontsize=7, color="#c0392b")
    ax.set_ylabel("当周有 15m 数据的品种数", fontsize=7.8)
    ax.set_ylim(0, 85)
    ax.grid(axis="y", alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_title(f"每周可用品种数：从 2026-08-17 起才够 20 个，到 9 月底才铺满 78 个", fontsize=9.2)

    rows = [["项目", "数值", "说明"],
            ["15m bar 总数", f"{S['bars']:,}", "web_minute_15m.parquet（具体月份合约）"],
            ["品种数", f"{S['prods']}", "主力合约，含金融期货 8 个"],
            ["覆盖周数", f"{S['weeks'][2]}", "2026-01-19 ~ 2026-11-29（含早期零星数据）"],
            ["可比周（≥20 品种）", f"{len(FULLW)}", "2026-08-17 ~ 2026-11-23，其中 10-05 是假期周"],
            ["每品种周数", "中位 6 周 / 最多 14 周", "只有白银 AG 有 1.5 年（但那不是这份回测用的表）"],
            ["主力合约", "每周按成交量选", "排除只有半周数据的合约"]]
    y = table(fig, 0.06, 0.545, rows, [0.155, 0.185, 0.55], ["l", "l", "l"], size=7.5)

    blocks = [
        ("h", "这对结论意味着什么"),
        ("p", f"① **14 个周收益、2600 笔交易**：笔数看起来很多，但它们高度相关（同一周所有品种一起动），"
              f"真正独立的观测只有 14 个 —— 这正是周收益 t 值虽然 −3.98、却仍然只能当「提示」的原因。"),
        ("p", "② 这段样本的市场状态：2026 年 9-11 月，商品整体震荡下行（你可以在第 9 页看到周与周之间的分化很小）。"
              "如果换到 2026 年上半年的上涨市，结论可能完全不同 —— 尤其是「只做多」的那条。"),
        ("p", "③ 想真正验证这个策略，需要 2~3 年的 15m 数据（约 100~150 周）。目前库里只有白银 AG 能做到"
              "（2024-04 起 332 天），其余品种得补数据源（交易所分钟存档 / 付费源）。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 4 逐笔解剖
def p4(pdf):
    fig = page(pdf, "原始规则的逐笔解剖：89% 的交易被「回到开盘价」止损掉",
               "同一批 2600 笔交易，看钱是怎么漏掉的")
    v0 = V["原始（只做多·回开盘价·可重进）"]
    ax = fig.add_axes([0.09, 0.60, 0.37, 0.225])
    ax.hist(T[T["reason"] == "回到开盘价"]["ret_net"], bins=60, color="#c0392b", alpha=0.75, label="回到开盘价止损")
    ax.hist(T[T["reason"] == "周五收盘"]["ret_net"], bins=40, color="#27ae60", alpha=0.75, label="持到周五")
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlim(-4, 8)
    ax.set_xlabel("单笔净收益 %", fontsize=7.8)
    ax.legend(fontsize=6.8)
    ax.grid(alpha=0.2)
    ax.set_title(f"单笔收益分布（{len(T)} 笔）", fontsize=9.2)

    ax2 = fig.add_axes([0.60, 0.60, 0.33, 0.225])
    need = abs(v0["avg_loss"]) / (v0["avg_win"] + abs(v0["avg_loss"])) * 100
    act = MAIN["win"]
    bars = ax2.bar(["打平所需\n胜率", "实际\n胜率"], [need, act], color=["#7f8c8d", "#c0392b"])
    for b, v in zip(bars, [need, act]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    ax2.set_ylim(0, max(need, act) * 1.35)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title("盈亏比对胜率的要求", fontsize=9.2)

    rows = [["指标", "数值", "说明"],
            ["交易笔数", f"{MAIN['n']}", "2600 笔（可重进）；不重进只有 626 笔"],
            ["出场原因", f"止损 {MAIN['reasons']['回到开盘价']} / 周五 {MAIN['reasons']['周五收盘']}",
             f"止损占 {f2(MAIN['stop_share'],1)}%"],
            ["单笔均值", f"{f2(MAIN['avg'])}%", f"中位数 {f2(MAIN['med'])}%（一半以上的交易亏得比均值多）"],
            ["平均赚 / 平均亏", f"+{f2(v0['avg_win'])}% / {f2(v0['avg_loss'])}%", f"盈亏比 {v0['avg_win']/abs(v0['avg_loss']):.1f} : 1"],
            ["打平所需胜率", f"{need:.1f}%", "= 平均亏 ÷（平均赚 + 平均亏）"],
            ["实际胜率", f"{f2(act,1)}%", f"缺口 {need-act:.1f}pp"],
            ["组合周均收益", f"{f2(sum(MAIN['port_raw'])/len(MAIN['port_raw']))}%", f"14 周里 {int(round(MAIN['port']['win']*len(MAIN['port_raw'])/100))} 周为正"]]
    y = table(fig, 0.06, 0.545, rows, [0.14, 0.245, 0.50], ["l", "l", "l"], size=7.5)

    blocks = [
        ("h", "一句话看懂为什么必然亏"),
        ("p", f"入场在 P0 + 1×ATR，止损在 P0：**每一笔被止损的交易亏 1×ATR ≈ {abs(v0['avg_loss']):.2f}%**（含成本）。"
              f"而只有 {100-float(MAIN['stop_share']):.0f}% 的交易能活到周五、平均赚 {f2(v0['avg_win'])}%。"
              f"要打平需要 {need:.1f}% 的胜率，实测 {f2(act,1)}%。"),
        ("p", f"换个角度看：这等价于「用一个 1×ATR 的止损去博一个 4.8×ATR 的目标」—— 理论上只要 17% 的胜率就能赚，"
              f"但周内 15m 突破的延续率根本不到 17%。**问题不在止损太紧，在于「突破后回到开盘」这件事本身就说明突破是假的。**"),
        ("p", f"成本不是主因：0 成本下组合仍然 {f2(COST[COST.cost_bp==0]['total'].iloc[0])}%（14 周），"
              f"2bp 是 {f2(COST[COST.cost_bp==2]['total'].iloc[0])}%、5bp 是 {f2(COST[COST.cost_bp==5]['total'].iloc[0])}%。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 5 净值
def p5(pdf):
    fig = page(pdf, "四个变体的净值：只有「双向 + 持到周五」是正的",
               "等权组合、每周把触发品种的单笔净收益平均；起点 1000")
    ax = fig.add_axes([0.09, 0.585, 0.82, 0.245])
    for nm, col in VC.items():
        s = WK[nm].fillna(0)
        eq = (1 + s / 100).cumprod() * 1000
        eq = pd.concat([pd.Series([1000.0], index=[eq.index[0] - pd.Timedelta(days=7)]), eq])
        ax.plot(eq.index, eq, color=col, lw=1.9 if nm.startswith("原始（") or nm.startswith("双向") else 1.3,
                label=f"{nm}（{V[nm]['total']:+.2f}%）")
    ax.axhline(1000, color="#333", lw=0.6, ls=":")
    ax.set_ylabel("净值（起点 1000）", fontsize=8)
    ax.legend(fontsize=7.0, loc="lower left")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_title("14 周净值：原始 −2.5%、不重进 −4.8%、不加止损 −5.3%、双向持有 +4.5%", fontsize=9.2)

    rows = [["变体", "笔数", "单笔胜率", "单笔均值", "平均赚", "平均亏", "组合收益", "周胜率", "最大回撤"]]
    for nm, col in VC.items():
        v = V[nm]
        rows.append([nm, v["n"], f"{f2(v['trade_win'],1)}%", f"{f2(v['avg'])}%",
                     f"+{f2(v['avg_win'])}%", f"{f2(v['avg_loss'])}%", f"{f2(v['total'])}%",
                     f"{v['win']:.0f}%", f"{f2(v['mdd'])}%"])
    y = table(fig, 0.05, 0.545, rows, [0.175, 0.045, 0.068, 0.07, 0.072, 0.072, 0.072, 0.05, 0.068],
              ["l", "r", "r", "r", "r", "r", "r", "r", "r"], size=7.2)

    blocks = [
        ("h", "三条曲线的差别说明什么"),
        ("p", f"① **加止损（原始）虽然是亏的，但比不加止损好**（−2.49% vs −5.25%）：说明「回到开盘价」这个信号"
              f"确实有信息量 —— 它至少帮你躲掉了后面的下跌。真正的问题是「止损位设在开盘价」太紧。"),
        ("p", f"② **不重进最差**（−4.80%）：一周只做一次、被止损就退出，等于把 88% 的周都变成「一笔小亏 + 空仓」，"
              f"而重进至少让部分周抓到了后续的行情。"),
        ("p", f"③ **双向 + 持到周五**（+4.47%）的收益主要来自空头：2026 年 9-11 月商品整体下跌，向下突破的延续性更好。"
              f"这也提示：单边做多的版本在下跌市里天然吃亏。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 6 分品种
def p6(pdf):
    fig = page(pdf, "分品种：钱集中在 EC 一个品种上", "按原始规则（只做多·回开盘价·可重进）的逐品种汇总，按累计收益排序")
    ax = fig.add_axes([0.09, 0.585, 0.82, 0.235])
    top = BY.head(8)
    bot = BY.tail(8)
    d = pd.concat([top, bot])
    col = ["#27ae60"] * len(top) + ["#c0392b"] * len(bot)
    ax.barh(range(len(d)), d["sum"], color=col)
    ax.set_yticks(range(len(d)), d["prod"], fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(0, color="#333", lw=0.8)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("累计收益（单笔净收益求和，%）", fontsize=7.8)
    ax.set_title("最好的 8 个 vs 最差的 8 个品种", fontsize=9.2)

    rows = [["品种", "笔数", "胜率", "单笔均值", "最差一笔", "最好一笔", "止损占比", "累计"]]
    for _, r in pd.concat([BY.head(6), BY.tail(6)]).iterrows():
        rows.append([r["prod"], int(r["n"]), f"{f2(r['win'],0)}%", f"{f2(r['avg'])}%",
                     f"{f2(r['worst'])}%", f"{f2(r['best'])}%", f"{f2(r['stop_share'],0)}%", f"{f2(r['sum'])}%"])
    y = table(fig, 0.06, 0.545, rows, [0.075, 0.055, 0.06, 0.075, 0.075, 0.075, 0.075, 0.07],
              ["l", "r", "r", "r", "r", "r", "r", "r"], size=7.3)

    pos = int((BY["sum"] > 0).sum())
    blocks = [
        ("h", "怎么读"),
        ("p", f"① 78 个品种里只有 {pos} 个累计为正（{pos/len(BY)*100:.0f}%），且第一名 EC（集运指数）一个人贡献 "
              f"+{BY['sum'].max():.1f}% —— 它一周动 10% 是常态，正好是这套「1 ATR 突破」最爱的品种。"
              f"全品种单笔净收益合计 {BY['sum'].sum():.1f}%，把 EC 拿掉变成 {BY['sum'].sum()-BY['sum'].max():.1f}%。"),
        ("p", f"② 亏损面非常均匀：绝大多数品种的止损占比都在 80~90%，单笔均值 −0.1~−0.3%。"
              "这不是「某些品种不适用」，而是规则本身在每个品种上都一样漏钱。"),
        ("p", f"③ 值得注意：AP 苹果、V PVC、TL 国债这些低波动品种的交易笔数最多（30+ 笔），说明「1×ATR」对它们来说太容易触发；"
              "而它们的单笔均值接近 0 —— 相当于交手续费做无意义交易。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 7 为什么亏
def p7(pdf):
    fig = page(pdf, "为什么亏：三个结构性原因，跟品种、跟参数都无关",
               "这一页不讲回测，只讲机制")
    ax = fig.add_axes([0.10, 0.60, 0.35, 0.22])
    s = SENS[(SENS.long_only == True) & (SENS.exit == "open") & (SENS.reenter == True)]
    ax.plot(s["k"], s["avg"], "o-", color="#c0392b", ms=5, label="单笔均值 %")
    ax.plot(s["k"], s["trade_win"] / 10, "s--", color="#2c7fb8", ms=4, label="胜率 %（÷10）")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("突破倍数 k（×ATR）", fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8)
    ax.set_title("放宽阈值：胜率升、均值仍负", fontsize=9.2)

    ax2 = fig.add_axes([0.60, 0.60, 0.33, 0.22])
    ss = SENS[(SENS.long_only == False) & (SENS.reenter == True)]
    for em, col, lb in (("open", "#c0392b", "回到开盘价止损"), ("hold", "#27ae60", "持到周五")):
        d = ss[ss.exit == em].sort_values("k")
        ax2.plot(d["k"], d["avg"], "o-", color=col, ms=4, label=lb)
    ax2.plot(s["k"], s["avg"], "o--", color="#7f8c8d", ms=3, label="只做多·止损")
    ax2.axhline(0, color="#333", lw=0.8)
    ax2.set_xlabel("k（×ATR）", fontsize=7.8)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=6.4)
    ax2.set_title("双向时：只有「持到周五」为正", fontsize=9.2)

    blocks = [
        ("h", "原因一：止损位和入场位只差 1×ATR，赔率被锁死在 1:1 以下"),
        ("p", f"入场 P0+1ATR、止损 P0 → 风险 = 1ATR；而「持到周五」的平均盈利 = {f2(V['不加止损（持到周五）']['avg_win'])}% ≈ "
              f"2.4ATR（按平均 ATR% 折算）。表面赔率 2.4:1，但周内突破的延续率只有 ~10%，远低于打平所需的 17%。"),
        ("h", "原因二：周内 15m 突破大部分是噪声，不是趋势"),
        ("p", f"如果突破真有方向性，「回到开盘价」的比例不会高达 {f2(MAIN['stop_share'],0)}%。"
              f"这个比例说明：开盘后 1 个 ATR 的上冲，绝大多数在一周内会回到开盘价附近 —— 这正是「周内均值回归」的特征，"
              f"而不是「周内动量」。"),
        ("h", "原因三：只做多，在下跌市里天然吃亏"),
        ("p", f"同期等权「买入持有」这些品种 14 周累计 {S['bh']['total']:+.1f}%（{S['bh']['down']} 周跌 / {S['bh']['up']} 周涨）—— 是个下跌市。单边做多意味着"
              f"你只在「向上突破」时有机会，而这半年向上突破的延续性明显弱于向下突破。双向版本（第 5 页）之所以转正，"
              f"主要就是这个原因 —— 而不是因为「双向更聪明」。"),
        ("p", "补一句：把 k 从 0.5 放到 2.0，胜率从 5.9% 升到 20.4%，但单笔均值始终在 −0.06% ~ −0.19% 之间 —— "
              "放宽阈值只是「少交易」，不是「变赚钱」。"),
    ]
    para(fig, 0.06, 0.545, blocks, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 8 敏感性
def p8(pdf):
    fig = page(pdf, "敏感性：24 个参数组合，只有 4 个为正",
               "k（0.5~2.0）× 方向（只多/双向）× 出场（止损/持到周五/不重进）")
    rows = [["k", "方向", "出场", "重进", "笔数", "胜率", "单笔均值", "组合", "周胜率"]]
    for _, r in SENS.iterrows():
        rows.append([f"{r['k']:.1f}", "只多" if r["long_only"] else "双向",
                     {"open": "止损", "hold": "持有"}[r["exit"]],
                     "是" if r["reenter"] else "否", int(r["n"]),
                     f"{f2(r['trade_win'],1)}%", f"{f2(r['avg'])}%", f"{f2(r['total'])}%", f"{r['win']:.0f}%"])
    y = table(fig, 0.05, 0.860, rows, [0.042, 0.05, 0.05, 0.042, 0.052, 0.058, 0.075, 0.068, 0.058],
              ["r", "l", "l", "l", "r", "r", "r", "r", "r"], size=6.9)

    ax = fig.add_axes([0.60, 0.575, 0.355, 0.235])
    pos = SENS[SENS["total"] > 0]
    neg = SENS[SENS["total"] <= 0]
    ax.scatter(neg["n"], neg["avg"], s=24, color="#c0392b", alpha=0.7, label="组合为负")
    ax.scatter(pos["n"], pos["avg"], s=40, color="#27ae60", marker="D", label="组合为正")
    for _, r in pos.iterrows():
        ax.annotate(f"k={r['k']:.1f}{'双向' if not r['long_only'] else '只多'}",
                    (r["n"], r["avg"]), textcoords="offset points", xytext=(5, 4), fontsize=6.0, color="#1e7a45")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("交易笔数", fontsize=7.6)
    ax.set_ylabel("单笔均值 %", fontsize=7.6)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.4)
    ax.set_title("24 个组合：正的只有「双向+持有」", fontsize=8.8)

    blocks = [
        ("h", "这一页想说的"),
        ("p", f"① 24 个组合里只有 {len(pos)} 个组合收益为正，全部是「双向 + 持到周五」；"
              f"「只做多」的 12 个组合全部为负 —— 包括 k=0.5 到 2.0 的每一档。"),
        ("p", f"② 成本不改变排序：0bp 时原始规则仍然 −1.94%，5bp 时 −3.31%；成本每 1bp 大约吃掉 0.07%/周的组合收益。"),
        ("p", f"③ 「不重进」这一族（reenter=False）100% 为负且周胜率 0%：因为每周最多一笔、被止损后当周空仓，"
              f"等于系统性地「只做错的那一笔」。"),
        ("p", f"④ 唯一看起来好的（k=1.5 双向持有 +5.50%、Calmar 28）不要当真：14 周里它最好的 3 周贡献了全部收益，"
              f"去掉最好 1 周就转负 —— 这正是第 3 页说的「独立观测只有 14 个」。"),
    ]
    para(fig, 0.06, 0.405, blocks, size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 9 逐周
def p9(pdf):
    fig = page(pdf, "逐周明细：14 周里原始规则 13 周亏钱", "组合周收益（%，等权）")
    rows = [["周（周一）", "原始", "不重进", "不加止损", "双向持有"]]
    for wk, r in WK.iterrows():
        rows.append([str(wk)[:10]] + [f"{f2(r[c])}" for c in VC])
    y = table(fig, 0.10, 0.860, rows, [0.12, 0.12, 0.12, 0.12, 0.13],
              ["l", "r", "r", "r", "r"], size=7.4)
    ax = fig.add_axes([0.10, 0.300, 0.80, 0.280])
    x = np.arange(len(WK))
    for i, (nm, col) in enumerate(VC.items()):
        ax.bar(x + (i - 1.5) * 0.2, WK[nm].fillna(0), width=0.2, color=col, label=nm)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x, [str(t)[5:10] for t in WK.index], fontsize=6.8, rotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.6, ncol=2)
    ax.set_ylabel("周收益 %", fontsize=7.8)
    ax.set_title("逐周：原始规则只有 2026-08-17 那周为正（+0.25%）", fontsize=9.2)

    blocks = [
        ("h", "逐周看出来的三件事"),
        ("p", f"① 原始规则的 14 周里：1 周正、13 周负，最差 −0.43%（2026-11-16），最好 +0.25%。"
              f"**这不是运气不好，而是每周都在稳定地漏 0.1~0.4%** —— 相当于每周付一次「保险费」。"),
        ("p", f"② 「双向持有」在 2026-09-07、2026-11-16 这些下跌周表现最好（+0.96%、+1.31%），"
              f"在 2026-10-26、2026-09-21 这些反弹周亏（−0.57%、−0.45%）—— 它本质上是一个「周度 trend following」，"
              f"赚的是趋势周、亏的是反转周。"),
        ("p", "③ 2026-10-05 那周只有 13 个品种（国庆），已从可比周里剔除，所以表里少了这一周。"),
    ]
    para(fig, 0.06, 0.245, blocks, size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 10 结论
def p10(pdf):
    fig = page(pdf, "结论与改进：如果要保留这个想法，怎么改才有戏",
               "先说结论：按你描述的规则，这 14 周是亏的；但「周内 15m 突破」这个想法本身没被判死刑")
    v0, v1, v2, v3 = (V["原始（只做多·回开盘价·可重进）"], V["原始但不重进"],
                      V["不加止损（持到周五）"], V["双向 + 持到周五"])
    blocks = [
        ("h", "一、这 14 周的结论（样本很薄，只当提示）"),
        ("p", f"① 原样照做：{v0['n']} 笔、单笔 {f2(v0['avg'])}%、14 周组合 {f2(v0['total'])}%。"
              f"根因是「入场 +1ATR / 止损回开盘」把赔率和胜率同时锁死（需要 17.1% 胜率，实际 10.1%）。"),
        ("p", f"② 改任何单个参数都救不回来：k 从 0.5 到 2.0、重进/不重进、加不加成本，全部为负。"),
        ("p", f"③ 唯一转正的是「双向 + 持到周五」（{f2(v3['total'])}%），但它靠的是这半年商品下跌的行情，"
              f"不代表长期有效。"),
        ("h", "二、如果我来改，会按这个顺序试"),
        ("p", "① **先把止损放宽**：把「回到开盘价」改成「回到开盘价 − 1.5×ATR」或者「跌破本周第一根 15m 的低点」。"
              "理由：现在的止损和入场只差 1ATR，等于把赔率压到 1 以下；放宽到 2~3ATR 才可能让 15% 的胜率变成正期望。"),
        ("p", "② **把「突破」换成「突破 + 过滤」**：只做同时满足「上周收盘在区间上沿 / 日线均线向上 / 该品种 20 日波动在扩张」的品种。"
              "你当年应该是不加过滤的，这也是胜率只有 10% 的原因之一。"),
        ("p", "③ **改成周度持仓 + 移动止损**：不在周内用固定价位止损，而是用「每日收盘跌破前一日低点」离场。"
              "这样既保留「持到周五」的赔率，又不至于把整周的盈利全部还回去。"),
        ("p", "④ **必须做双向**（如果坚持这个结构）：只做多在下跌市里是结构性劣势，这一点在这 14 周里非常明显。"),
        ("h", "三、要真正验证，需要什么数据"),
        ("p", "2~3 年的 15m 数据（约 100~150 周）。目前只有白银 AG 满足（2024-04 起 332 天），"
              "其余 77 个品种要补数据源（交易所分钟存档 / Wind / 掘金等付费源）。"
              "在数据补齐之前，这个策略的结论只能停在「方向性提示」。"),
        ("h", "四、一句话总结"),
        ("p", f"这个策略不是「参数没调好」，而是「用 1 个 ATR 的止损去赌 10% 的延续概率」—— 数学上就不成立。"
              f"如果当年它在你手里赚过钱，大概率是因为：① 你记的是最好的那几周；② 当时的市场是单边趋势市；"
              f"③ 你实际用的止损比「回到开盘价」宽得多。"),
    ]
    para(fig, 0.06, 0.885, blocks, size=8.5, width=106, lh=1.5)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- 11 附录
def p11(pdf):
    fig = page(pdf, "附录：口径、复现、已知的坑", "给三个月后的自己")
    rows = [["项", "内容"],
            ["数据", "db/tables/web_minute_15m.parquet（具体月份合约，2026-01-21 起）；"
                     "每周按成交量选主力合约，要求该周 ≥60 根 bar"],
            ["ATR", "同一合约内计算：TR = max(H−L, |H−C_prev|, |L−C_prev|)，ATR = TR 的 50 期均值；"
                    "用「该周第一根 bar 之前一根」的 ATR，全周固定"],
            ["入场", "high ≥ P0 + k×ATR → 做多，成交价 = max(bar open, 触发价)"],
            ["出场", "low ≤ P0 → 平仓成交在 P0；否则最后一根 bar 收盘平仓"],
            ["成本", "单边 2bp（另测 0 / 5bp）"],
            ["组合", "同周触发品种等权，未触发 = 0 仓；只保留「当周 ≥20 个品种」的可比周（14 周）"],
            ["复现", ".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\wk15.py → wk15_report.py"]]
    y = table(fig, 0.06, 0.868, rows, [0.075, 0.80], ["l", "l"], size=7.2)

    blocks = [
        ("h", "已知的坑"),
        ("p", "① **样本只有 14 周**：2026-08-17 起才够 20 个品种。周收益 t 值 −3.98 看着显著，但 14 个观测、"
              "且同一周内 78 个品种高度相关，有效样本远小于 2600 笔。"),
        ("p", "② **主力合约按周切换**：换月周的第一根 bar 可能带缺口，会让「周开盘价」失真；我要求该合约本周 ≥60 根 bar，"
              "但没法完全消除这个影响。"),
        ("p", "③ **ATR 用哪一根**：我用周一第一根之前的 ATR。如果你当年是每天滚动更新 ATR，阈值会漂移，"
              "结果会有差别（但 k 的敏感性显示趋势一致）。"),
        ("p", "④ **成交假设偏乐观**：突破瞬间按触发价成交、止损按 P0 成交，实际会有滑点（尤其 EC、AP 这种跳价品种）。"
              "5bp 成本的测试显示会再差 0.8%/14 周。"),
        ("p", "⑤ **没算资金占用**：按「每个品种 1 单位名义」等权，实际要同时开 20~70 个品种（保证金占用、"
              "同时持仓的风险预算都没算）。如果要上实盘，得先按保证金口径折算。"),
        ("h", "如果想继续，下一步"),
        ("p", "① 用白银 AG 的 1.5 年 15m 历史单独跑一遍同样的规则（它是唯一有长历史的品种），看看在 2024-2025 年是否也亏；"
              "② 把止损改成 ATR 倍数、加日线趋势过滤，做一个 2×2×2 的小网格；③ 补齐 2 年 15m 数据后再谈上线。"),
    ]
    para(fig, 0.06, y - 0.030, blocks, size=8.4)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = ARC / "00_周内15m突破策略回测.pdf"
    with PdfPages(out_pdf) as pdf:
        for fn in (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11):
            fn(pdf)
            print(f"  {fn.__name__} ok", flush=True)
        d = pdf.infodict()
        d["Title"] = "周内 15m 突破策略：逐品种回测"
        d["Subject"] = "开盘价 + 1×ATR15(50) 突破做多、回到开盘价平仓、周五收盘强平；2026-08~2026-11（14 周）"
    print(f"→ {out_pdf}")


if __name__ == "__main__":
    main()
