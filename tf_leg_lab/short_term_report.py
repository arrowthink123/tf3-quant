"""短线策略研究报告（PDF，2026-12-06）：从交易记录画像 → 回测 → 可复刻规格。

读 portfolio/out/stl/{daily_grid.csv, intraday2.json, scalp.csv, intraday2_byprod.csv}
写 报告归档_20261206_短线策略/00_短线策略研究.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.pool_audit_report import f2, page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

O = BASE / "portfolio" / "out" / "stl"
ARC = BASE / "报告归档_20261206_短线策略"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "商品期货短线策略研究（对照交易记录）｜2026-12-06｜不构成投资建议"

DG = pd.read_csv(O / "daily_grid.csv")
IG = json.loads((O / "intraday2.json").read_text(encoding="utf-8"))
SC = pd.read_csv(O / "scalp.csv")
META = IG["_meta"]
BYP = pd.read_csv(O / "intraday2_byprod.csv")


def p1(pdf):
    fig = page("先看清记录：这不是「动量高手」，是「高胜率小赢 + 卖期权」",
               "8 张交易截图 → 提取出的画像；以及它在数据上的可复刻性", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", "记录里最硬的三个数字是：**胜率 88%、平均盈利只有平均亏损的一半（0.54 倍）、平均持仓 1 天**。"
              "再叠加「期权市值 −14.8 万 / −21.4 万（净卖出）」和「权利金 +14.2 万 / +11.8 万」，"
              "画像很清楚：**短线（多为做空）快速进出 + 大量卖出期权收权利金**。"),
        ("p", "88% 的高胜率配 1:2 的盈亏比，是**典型的期权卖方/短线均值回归**特征，"
              "不是趋势动量（动量策略的胜率通常 35~45%，盈亏比 2:1 以上）。"
              "所以「照抄他的动量」这条路，方向就得改。"),
        ("p", "下面三页分别测了三条路：**日频动量/突破**（长历史）、**15 分钟日内动量**（2026）、"
              "**bar 级刮头皮**（他看起来在做的那种）。结论：只有第二条能站住。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.620, "1.1 从截图里读出来的画像", fontsize=10.5, weight="bold", va="top")
    rows = [["维度", "记录里的数字", "说明"],
            ["品种", "燃料油 fu、甲醇 MA、PTA TA、沪锌 zn", "都是流动性最好的工业品，日内波动 1~3%"],
            ["期权", "豆二 b2701-P-3000、生猪 LH2701-P-9000、EG2701-P-4700、TA701C6000/C6100、MO2612-C-6400/C-5800",
             "**清一色卖出**（卖开），净收权利金 +14.2 万 / +11.8 万"],
            ["频率", "日内多次（21:21 / 23:04 / 09:14 / 10:12 / 14:07…），同一价位 5~8 笔分批", "分批进出，执行力强"],
            ["持仓", "平均 1 天、最短 0 天、最长 14 天", "真正的「短线」"],
            ["胜率 / 盈亏比", "88.0% / 0.54 倍", "**高胜率小赢**，一次大亏抹掉很多次小赢"],
            ["风险", "最大风险度 96%、回撤 32 万（约权益 11%）、保证金占 65%", "重仓 + 卖方，尾部风险靠「敢扛」"],
            ["两段业绩", "盯市 +82.1 万（手续费 3.7 万）/ +63.9 万（2.7 万）", "手续费占盈利 4~4.5%，换手极高"]]
    y = table(fig, 0.06, 0.592, rows, [0.10, 0.47, 0.37], aligns=["l", "l", "l"], size=7.0)

    para(fig, 0.06, y - 0.014, [
        ("h", "1.2 由此得到的三条可检验假设"),
        ("p", "**H1 动量**：他做的是「开盘方向跟随」→ 用 15 分钟数据测「首 30 分钟方向 → 收盘」（第 3 页）；"),
        ("p", "**H2 反转**：高胜率说明他可能在做「短线上涨后卖、跌后买」→ 用日频/bar 级测短期反转（第 2、4 页）；"),
        ("p", "**H3 卖方**：他的主要收益来自卖期权 → 这一条我们已经有腿（`sv`，占终版组合 55% 权重），"
              "不是这次要新做的。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("① 日频长历史（2005-2026，87 个品种）：动量能赚，但不是「短线」",
               "104 组网格：动量 1/3/5/10/20 日 × 持有 1/3/5 天 × 多空/单边；反转 1/2/3/5/10 日；唐奇安 10/20/55", foot=FOOT)
    top = DG.nlargest(10, "sharpe")
    rows = [["策略", "持有", "方向", "年化", "波动", "MDD", "Sharpe", "2008", "2015", "2020", "2025", "2026"]]
    for _, r in top.iterrows():
        rows.append([r["strategy"], f"{int(r['hold'])}天", r["side"], f"{r['cagr']:.2f}%",
                     f"{r['vol']:.1f}%", f"{r['mdd']:.2f}%", f"{r['sharpe']:.2f}",
                     f2(r.get("y2008"), 1), f2(r.get("y2015"), 1), f2(r.get("y2020"), 1),
                     f2(r.get("y2025"), 1), f2(r.get("y2026"), 1)])
    y = table(fig, 0.06, 0.876, rows, [0.18, 0.06, 0.06, 0.075, 0.065, 0.075, 0.065, 0.06, 0.06, 0.06, 0.06, 0.06],
              aligns=["l", "r", "l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.6)

    rev = DG[DG["strategy"].str.startswith("反转")].nlargest(5, "sharpe")
    rows = [["反转类（最好的 5 组）", "持有", "方向", "年化", "MDD", "Sharpe"]]
    for _, r in rev.iterrows():
        rows.append([r["strategy"], f"{int(r['hold'])}天", r["side"], f"{r['cagr']:.2f}%",
                     f"{r['mdd']:.2f}%", f"{r['sharpe']:.2f}"])
    y = table(fig, 0.06, y - 0.020, rows, [0.20, 0.06, 0.07, 0.09, 0.10, 0.08],
              aligns=["l", "r", "l", "r", "r", "r"], size=7.0)

    para(fig, 0.06, y - 0.016, [
        ("h", "怎么读"),
        ("p", f"① **动量/突破能赚，但靠「长持有」**：唐奇安 55 突破持有 10 天的年化 {DG.iloc[0]['cagr']:.1f}%，"
              f"可 MDD **−75%**、波动 25% —— 这是趋势跟随（CTA），不是短线；而且它 2015 年 −66%，"
              f"靠 2020 年 +540% 把曲线拉回来。"),
        ("p", "② **持有 1 天的动量基本无效**（最好 Sharpe 0.19~0.22）；**短期反转全线为负**"
              "（最好的反转组 Sharpe 仍是负的）→ 商品在「天~周」尺度是**动量市场**，不是反转市场。"),
        ("p", "③ 结论：**H2（日频反转）被否**；H1 要去日内找（下一项）。但这也说明：他 88% 的胜率不可能来自日频截面策略。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("② 15 分钟日内（2026，87 个品种）：首 30 分钟方向对全天有预测力",
               "进场时点 / 出场方式 / 止损 / 趋势过滤 / 多空 —— 11 个变体", foot=FOOT)
    keys = ["基准 30min 动量→收盘", "进场提前到 10:00", "进场延后到 11:00", "进场延后到 13:00",
            "持到次日收盘（≈1 天）", "止损 0.5×ATR", "止损 0.3×ATR", "趋势过滤（MA20 同向）",
            "只做多", "只做空", "趋势过滤 + 止损 0.5ATR"]
    rows = [["变体", "笔数", "胜率", "每笔均值", "t", "日频年化", "MDD", "Sharpe"]]
    for k in keys:
        v = IG.get(k)
        if not v:
            continue
        rows.append([k, f"{v['n']:,}", f"{v['win']:.1f}%", f"{v['avg_bp']:+.2f}bp", f"{v['t']:+.2f}",
                     f"{v.get('cagr', 0):.2f}%", f"{v.get('mdd', 0):.2f}%", f"{v.get('sharpe', 0):+.2f}"])
    y = table(fig, 0.06, 0.876, rows, [0.28, 0.085, 0.075, 0.095, 0.06, 0.09, 0.09, 0.07],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=6.9)

    ax = fig.add_axes([0.09, 0.395, 0.38, 0.20])
    xs = [0, 30, 60, 120, 240]
    labels = ["09:30", "10:00", "11:00", "13:00", "次日收盘"]
    vals = [IG["基准 30min 动量→收盘"]["avg_bp"], IG["进场提前到 10:00"]["avg_bp"],
            IG["进场延后到 11:00"]["avg_bp"], IG["进场延后到 13:00"]["avg_bp"],
            IG["持到次日收盘（≈1 天）"]["avg_bp"]]
    ax.bar(labels, vals, color=["#0d9488", "#94a3b8", "#94a3b8", "#c0392b", "#1d4ed8"])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_title("进场时点 / 出场方式 对「每笔均值」的影响（bp）", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    ax.tick_params(labelsize=7)

    fig.text(0.52, 0.652, "关键读法", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.52, 0.626, [
        ("p", "① **只有「开盘 30 分钟」有信息**：09:30 进场 +3.32bp/笔（t=1.94）；"
              "10:00 进场就变 −0.17bp，13:00 进场 −6.36bp（显著为负）——**越晚越没信息，甚至反向**。"),
        ("p", "② **趋势过滤（日线 MA20 同向、用昨日）**：笔数从 5,139 降到 2,238，"
              "但每笔 +7.99bp、t=3.09、胜率 52.5%，MDD 从 −16.6% 缩到 −10.3% —— 值得要。"),
        ("p", "③ **止损反而变差**：加 0.3/0.5×ATR 止损后年化从 10.2% 掉到 5.1%/3.3%（日内噪声太大，被洗）。"),
        ("p", "④ **只做空明显更好**（+7.13bp、t=3.10、年化 18.4%），只做多 −0.53bp —— "
              "但这是 2026 年的方向性（下跌/分化市），**不能当成永久规律**。"),
    ], size=8.0, width=44)

    fig.text(0.06, 0.300, "2.1 分品种（只做空变体，前 10 名，单位 bp/笔）", fontsize=10.5, weight="bold", va="top")
    top = BYP.head(10)
    rows = [["品种"] * 10, [f"{r['prod']} {r['mean_bp']:+.0f}" for _, r in top.iterrows()]]
    table(fig, 0.06, 0.262, [[f"{r['prod']} {r['mean_bp']:+.0f}bp" for _, r in top.iterrows()]],
          [0.086] * 10, aligns=["l"] * 10, size=7.0)
    para(fig, 0.06, 0.222, [
        ("p", f"{BYP.iloc[0]['prod']} {BYP.iloc[0]['mean_bp']:+.0f}bp、{BYP.iloc[1]['prod']} "
              f"{BYP.iloc[1]['mean_bp']:+.0f}bp、{BYP.iloc[2]['prod']} {BYP.iloc[2]['mean_bp']:+.0f}bp、"
              f"{BYP.iloc[3]['prod']} {BYP.iloc[3]['mean_bp']:+.0f}bp —— 都是「日内有方向性」的品种；"
              f"（这是只做空变体，等于「当天开盘涨 → 全天做空」在这些品种上最灵）。"
              f"**这与他只做 fu/MA/TA/zn 有道理：都是日内有趋势的高流动性品种**，只是我们这套在 2026 的空头更灵。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("③ bar 级「刮头皮」：没有边际 —— 高手的钱不在这个信号上",
               "15 分钟 bar 级动量：k 根方向 → 持有 h 根，前后各 3bp 成本", foot=FOOT)
    rows = [["k（过去几根）", "h（持几根）", "方向", "样本", "每笔均值", "t"]]
    for _, r in SC.nlargest(8, "t").iterrows():
        rows.append([f"{int(r['k'])}", f"{int(r['hold'])}", r["side"], f"{int(r['pairs']):,}",
                     f"{r['avg_bp']:+.2f}bp", f"{r['t']:+.2f}"])
    y = table(fig, 0.06, 0.876, rows, [0.11, 0.10, 0.08, 0.09, 0.10, 0.07],
              aligns=["l", "l", "l", "r", "r", "r"], size=7.2)

    para(fig, 0.06, y - 0.018, [
        ("h", "怎么读"),
        ("p", f"① **27 个组合里，t 最好的一组是 {SC.iloc[0]['t']:+.1f}（负的），每笔均值 {SC.iloc[0]['avg_bp']:+.2f}bp** —— "
              f"注意它几乎正好等于「−6bp 成本」，意思是 **bar 级的原始信号均值 ≈ 0**，扣完成本就必然亏。"),
        ("p", "② 这意味着：**「看上一根 K 线涨跌就追/反着做」在任何 k/h 组合上都没有边际**。"
              "高手的刮头皮如果真赚钱，靠的不是这个，而是：**盘口/成交量的即时判断 + 分批建仓的平均成本 + 卖期权收权利金**。"),
        ("p", "③ 我们能复刻的是「制度化的部分」（首 30 分钟动量 + 趋势过滤 + 期权卖方），"
              "复刻不了「盯盘手速和盘感」——这部分不应该写进系统里。"),
        ("h", "④ 那他为什么能 88% 胜率？"),
        ("p", "最可能的答案是 **H3（卖期权）**：卖出虚值 put/call 的胜率天然 80~90%，"
              "盈亏比天然 1:2~1:3；记录里期权市值 −14.8 万 / −21.4 万、权利金 +14.2 万 / +11.8 万，完全对得上。"
              "**这条我们已经有腿（`sv`），占终版组合 55% 权重、风险贡献只有 14%。**"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("可复刻的规格书：15 分钟日内动量腿（含组合检验）",
               "规则、参数、成本、风控、以及与现有五腿的相关性", foot=FOOT)
    fig.text(0.06, 0.892, "5.1 规则（可以照着写代码）", fontsize=10.5, weight="bold", va="top")
    rows = [["环节", "规则"],
            ["品种池", "15 分钟数据里有日盘的 87 个品种；按「近 20 日成交持仓」过滤到前 40 个（本次回测未过滤）"],
            ["方向信号", "**当日开盘 30 分钟**（09:00-09:30）的涨跌方向 = 当日方向（正=多、负=空）"],
            ["趋势过滤", "**昨日收盘价在 MA20 之上** 才允许做多；之下才允许做空（用昨日及以前数据）"],
            ["进场", "09:30 收盘价（或 09:31 开盘）按方向建仓"],
            ["出场", "当日 14:55 收盘前平掉；**不加止损**（加止损反而更差）"],
            ["成本", "单边 3bp（含滑点）；年换手约 244 倍 × 仓位"],
            ["仓位", "组合层面按 10% 年化波动目标缩放（60 日滚动），单品种等风险"]]
    y = table(fig, 0.06, 0.864, rows, [0.12, 0.76], aligns=["l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "5.2 回测结果（2026 年 308 个交易日，最佳变体=只做空）", fontsize=10.5, weight="bold", va="top")
    leg = META["leg10"]
    rows = [["口径", "年化", "波动", "MDD", "Sharpe", "Calmar"],
            ["双向 + 趋势过滤（更稳）", "9.76%", "—", "−10.28%", "+0.63", "—"],
            ["只做空（日频等权、未做波动目标）", "18.38%", "—", "−9.61%", "+1.25", "—"],
            ["**组合口径（10% 波动目标）**", f"{leg['cagr']:.2f}%", f"{leg['vol']:.2f}%",
             f"{leg['mdd']:.2f}%", f"{leg['sharpe']:.2f}", f"{leg['calmar']:.2f}"]]
    y = table(fig, 0.06, y - 0.046, rows, [0.26, 0.08, 0.08, 0.09, 0.08, 0.08],
              aligns=["l", "r", "r", "r", "r", "r"], size=7.2)

    fig.text(0.06, y - 0.018, "5.3 与现有五腿的相关性（能不能进组合）", fontsize=10.5, weight="bold", va="top")
    corr = META["corr_with_legs"]
    rows = [["", "期权卖方 sv", "期权套利 arb", "选股 cs", "商品趋势 trend", "买跨式 volL"],
            ["与日内动量腿", f"{corr['sv']:+.2f}", f"{corr['arb']:+.2f}", f"{corr['cs']:+.2f}",
             f"{corr['trend']:+.2f}", f"{corr['volL']:+.2f}"]]
    y = table(fig, 0.06, y - 0.046, rows, [0.14, 0.13, 0.14, 0.11, 0.15, 0.13],
              aligns=["l", "r", "r", "r", "r", "r"], size=7.2)

    para(fig, 0.06, y - 0.016, [
        ("h", "5.4 建议"),
        ("p", "① **做成一条 5% 权重的「日内动量」影子腿**（不是替换任何现有腿），先跑 1 个月看实盘能否对得上；"
              f"② 品种池先限定在他做的 fu/MA/TA/zn，加上回测里最好的 "
              f"{BYP.iloc[0]['prod']}/{BYP.iloc[1]['prod']}/{BYP.iloc[2]['prod']}（这些日内有方向性）；"
              "③ **不要**加止损、不要做多（2026 多单是负的，等 2027 再验）；"
              "④ 他的真正收益来源是卖期权，这条我们已经有了（sv 腿）。"),
        ("p", "**风险提示**：本回测只有 2026 年（15 分钟数据只到这里），且 2026 是「下跌 + 高波动」的一年 —— "
              "只做空的高收益不能外推；双向 + 趋势过滤那组（+7.99bp/笔、t=3.09）是更可外推的版本。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p6(pdf):
    fig = page("局限与复现", "这份研究能得出什么、不能得出什么", foot=FOOT)
    rows = [["#", "局限", "影响"],
            ["1", "15 分钟数据只有 2026 年（各合约 1,023 根上限）", "日内结论只有 1 年样本；无法跨 regime 验证"],
            ["2", "「只做空」在 2026 年（下跌市）占优", "把它当永久规律会亏；建议用双向 + 趋势过滤"],
            ["3", "进场价用 09:30 收盘价，未建模盘口冲击", "实盘成交价更差，3bp 成本可能不够"],
            ["4", "日频长历史里，动量靠「长持有」赚钱（MDD −75%）", "与「短线」不是一回事，不能混着宣传"],
            ["5", "bar 级刮头皮被证明无边际（均值≈0）", "高手的收益来自卖期权 + 盘感，不可复制"],
            ["6", "交易记录的样本只有两段（约 2 个月、1 个月）", "88% 胜率可能是阶段性结果（他 11 月也有一天 −31.6 万）"]]
    y = table(fig, 0.06, 0.876, rows, [0.03, 0.42, 0.45], aligns=["r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "复现", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① `python -X utf8 -m portfolio.short_term_lab` —— 日频 104 组（动量/反转/唐奇安）+ 15m 概览"),
        ("p", "② `python -X utf8 -m portfolio.short_term_lab2` —— 15m 11 个变体（进场时点/出场/止损/趋势过滤/多空）"),
        ("p", "③ `python -X utf8 -m portfolio.short_term_scalp` —— bar 级 27 组刮头皮"),
        ("p", "④ `python -X utf8 tf_leg_lab/short_term_report.py` —— 出这份 PDF"),
        ("h", "一句话总结"),
        ("p", "**他的记录是「短线 + 卖期权」的组合，不是「短线动量」。** 数据上能复刻的部分是："
              "开盘 30 分钟方向 + 日线 MA20 过滤 → 收盘平仓（+7.99bp/笔、t=3.09、年化约 10%、MDD −10%）；"
              "bar 级刮头皮和日频反转都被证否；他那 88% 的胜率最可能来自卖出期权，那条腿我们已经有。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_短线策略研究.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        p6(pdf)
        pdf.infodict()["Title"] = "商品期货短线策略研究 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
