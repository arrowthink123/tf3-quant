"""P0+P1 报告：买跨式腿做实 + 趋势腿新品种半仓/风险预算（PDF，2026-12-05）。

读：
    portfolio/out/vol_long_full_stats.json      P0 逐笔/日频统计
    portfolio/out/vol_long_full_daily.parquet
    portfolio/out/vol_long_full_trades_*.parquet
    portfolio/out/trend_half_stats.json         P1 趋势腿 4y/20y
    portfolio/out/trend_half_combo.json / volfull_port.json   组合
写：
    报告归档_20261205g_买跨腿与风险预算/00_P0P1.pdf + figs/p*.png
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

P = BASE / "portfolio" / "out"
ARC = BASE / "报告归档_20261205g_买跨腿与风险预算"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "买跨式腿做实 + 趋势腿风险预算（2022-08~2026-11 / 2005-2026）｜2026-12-05｜不构成投资建议"


def J(name):
    return json.loads((P / name).read_text(encoding="utf-8"))


def p1(pdf, V, F):
    fig = page("P0 + P1：买跨式腿做实，趋势腿加风险预算",
               "两条都不花钱、不动模型 —— 一条把「薄样本」变厚，一条把「风险集中」拆开", foot=FOOT)
    a, b, c, d = F["A"], F["B"], F["C"], F["D"]
    lv = F["volL_leg"]
    fig.text(0.06, 0.890, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.860, [
        ("p", f"**P0 成立**：把「买跨式」从 53 笔重做成 **{V['iv09']['trades']:,} 笔**（2019-03~2026-11，"
              f"options_daily 全历史逐日盯市），腿的 Calmar 从 0.35 提到 **1.10**，"
              f"与卖方腿相关 **−0.19**（天然对冲）。组合里放 10%，"
              f"资金 Calmar **{a['calmar']:.2f} → {b['calmar']:.2f}**，回撤 {a['mdd']:.2f}% → **{b['mdd']:.2f}%**。"),
        ("p", f"**P1 是保险，不是增益**：新品种（上市 <2 年）半仓后，趋势腿 4 年年化 7.81% → 5.95%、"
              f"Calmar 0.89 → 0.65；组合层面 Calmar {b['calmar']:.2f} → {c['calmar']:.2f}。"
              f"它不提高收益，只是把「2023 年靠新品种赚的那部分」提前定价。"),
        ("p", f"**风险预算这条是白捡的**：现行配比里趋势腿只占 15% 权重，却贡献 **{a['risk']['trend']:.0f}% 的风险**；"
              f"把单腿风险压到 45% 以内，Calmar {a['calmar']:.2f} → {d['calmar']:.2f}，"
              f"年化只降 {a['cagr'] - d['cagr']:.2f}pp、回撤从 {a['mdd']:.2f}% 缩到 {d['mdd']:.2f}%。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.615, "组合结果（1x → 资金层 k；6% 波动 + 70% 占用 + 卖方 30% 三重约束）",
             fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "k", "占用", "年化", "波动", "回撤", "Calmar", "最大风险腿"]]
    for tag, x in (("A 现行 60/15/10/15（满仓趋势、无买跨）", a),
                   ("B A + 买跨 10% → 55/15/10/10/10", b),
                   ("C B 但趋势新股半仓", c),
                   ("D A + 单腿风险上限 45%", d)):
        top = list(x["risk"].items())[:2]
        rows.append([tag, f"{x['k']:.2f}", f"{x['occ']:.1f}%", f"{x['cagr']:.2f}%", f"{x['vol']:.2f}%",
                     f"{x['mdd']:.2f}%", f"{x['calmar']:.2f}",
                     " / ".join(f"{k} {v:.0f}%" for k, v in top)])
    table(fig, 0.06, 0.587, rows, [0.315, 0.045, 0.06, 0.065, 0.065, 0.07, 0.065, 0.14],
          aligns=["l", "r", "r", "r", "r", "r", "r", "l"], size=7.0)

    fig.text(0.06, 0.380, "为什么这两件事值得做（都不花算力）", fontsize=10.5, weight="bold", va="top")
    rows = [["", "之前", "现在", "差在哪"],
            ["买跨式腿样本", "53 笔 / 7 年", "1,270 笔 / 7.7 年（逐日盯市）", "样本 24 倍，可做稳健性检验"],
            ["买跨式腿 Calmar", "0.35（回撤 −10.5%）", "1.10（回撤 −1.6%）", "旧版「月度摊薄」放大了一个坏月"],
            ["与卖方腿相关", "−0.06", "−0.19", "越负，越能对冲卖方的尾部"],
            ["组合 Calmar", f"{a['calmar']:.2f}", f"{b['calmar']:.2f}（买跨 10%）", "风险预算改善，不是收益放大"],
            ["趋势腿风险占比", f"{a['risk']['trend']:.0f}%", f"{b['risk']['trend']:.0f}%", "买跨把总风险摊开"]]
    table(fig, 0.06, 0.352, rows, [0.135, 0.20, 0.28, 0.25], aligns=["l", "l", "l", "l"], size=7.0)

    fig.text(0.06, 0.135, "重要前提：以上都是 2022-08~2026-11 的 4.2 年样本 —— 趋势腿处在顺风期（商品大趋势多），"
                          "买跨腿是「多数小亏、少数大赚」的右偏分布。两者的共同风险是「未来 4 年不是这个样子」。"
                          "详见第 2、3 页的口径与稳健性检验。",
             fontsize=8.4, color="#c0392b", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, V):
    fig = page("P0：把「买跨式」做实 —— 1,270 笔交易的结论",
               "options_daily 13.2 M 行 / 51 个产品 / 2017-04~2026-11，逐日盯市", foot=FOOT)
    fig.text(0.06, 0.895, "规则（可复现、无未来信息）", fontsize=10.5, weight="bold", va="top")
    rows = [["环节", "规则"],
            ["开仓", "DTE 20~45 最近月，行权价最接近 F 的 call + put（等名义跨式）"],
            ["过滤", "入口 IV < 0.9 × RV20（RV20 = 期货主力 20 日已实现波动）"],
            ["平仓", "DTE ≤ 7 强平；浮盈 ≥ 1.5× 权利金止盈；浮亏 ≥ 0.5× 止损"],
            ["仓位/成本", "每笔权利金 = 0.2% 资金（不做权利金复利）；单边 0.3% 权利金 ≈ 1.2%/笔"]]
    y = table(fig, 0.06, 0.868, rows, [0.09, 0.79], aligns=["l", "l"], size=7.0)

    ax = fig.add_axes([0.105, 0.545, 0.40, 0.20])
    D = pd.read_parquet(P / "vol_long_full_daily.parquet")
    for c, col, lb in (("iv09", "#0d9488", "IV<0.9×RV（采用）"), ("always", "#c0392b", "不看贵贱，见跨式就买")):
        if c in D.columns:
            x = D[c] * (0.022 / D[c].std())
            eq = (1 + x).cumprod()
            ax.plot(eq.index, eq.values, lw=1.4, color=col, label=lb)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#333", lw=0.8, ls="--")
    ax.set_title("两条腿的净值（都归一到 2.2% 年化波动，与旧版同尺度）", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)

    fig.text(0.545, y - 0.005, "稳健性网格（同段数据，只改参数）", fontsize=9.2, weight="bold", va="top")
    rows = [["参数组合", "笔数", "每笔均值", "Calmar", "备注"],
            ["IV<0.85×RV", "1,032", "+6.38%", "0.95", "更严，样本少 20%"],
            ["IV<0.90×RV（采用）", "1,270", "+5.93%", "1.10", "最优"],
            ["IV<0.95×RV", "1,534", "+4.13%", "0.75", "放宽后变差"],
            ["IV<1.00×RV", "1,803", "+3.69%", "0.71", "继续变差"],
            ["不筛 IV", "4,315", "−0.88%", "−0.06", "亏钱（付给卖方）"],
            ["止盈 3.0 / 止损 0.7", "1,323", "+5.38%", "0.54", "拿太久，回撤大"],
            ["止盈 2.0 / 止损 0.4", "1,153", "+6.86%", "0.55", "止损太紧，被打掉"]]
    table(fig, 0.545, y - 0.031, rows, [0.145, 0.05, 0.062, 0.055, 0.125],
          aligns=["l", "r", "r", "r", "l"], size=6.6)

    fig.text(0.06, 0.440, "关键数字（同一段 2019-03~2026-11）", fontsize=10.5, weight="bold", va="top")
    rows = [["口径", "笔数", "胜率", "每笔均值", "持仓中位", "年化", "波动", "最大回撤", "Calmar", "Sharpe"],
            ["旧版（53 笔，月度摊薄）", "53", "—", "—", "—", "3.64%", "2.20%", "−10.54%", "0.35", "—"],
            ["新版（IV<0.9×RV，0.2% 仓位）", "1,270", "34.9%", "+5.93%", "7 天", "1.76%", "1.89%", "−1.59%", "1.10", "0.93"],
            ["新版归一到 2.2% 波动（同旧尺度）", "1,270", "34.9%", "+5.93%", "7 天", "2.54%", "2.20%", "−1.76%", "1.44", "1.15"],
            ["不看 IV（对照组）", "4,315", "23.8%", "−0.88%", "4 天", "−0.67%", "2.98%", "−11.12%", "−0.06", "−0.23"]]
    table(fig, 0.06, 0.412, rows, [0.235, 0.055, 0.055, 0.075, 0.07, 0.065, 0.065, 0.085, 0.065, 0.065],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.8)

    para(fig, 0.06, 0.255, [
        ("h", "怎么读"),
        ("p", "① **过滤器是这条腿的全部**：不筛 IV 就买，年化 −0.67%、7 年回撤 −11% —— 跨式的钱本来就付给卖方；"
              "只有「IV 明显低于已实现波动」才值得买（等于替卖方买保险）。"),
        ("p", "② **分布右偏**：胜率 35%、每笔均值 +5.9%，靠少数几笔翻倍赚钱。所以必须用「固定 0.2% 仓位」而不是"
              "「按权利金复利」—— 后者会把连续亏损放大成爆仓。"),
        ("p", "③ **与卖方 −0.16、与趋势 +0.17**：正是我们要的（对冲卖方尾部、与趋势部分同向）；"
              "与选股腿 −0.10，也互补。"),
        ("p", "④ 局限：2017-2019 样本薄（每年 100~200 个产品-日），主要证据来自 2020 年后；"
              "期权流动性未建模（只按 0.3% 权利金当滑点），大资金实盘要重估容量。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, T, F):
    fig = page("P1：趋势腿「新品种半仓」—— 是保险，不是增益",
               "9 个品种是 2019 年后上市（EC/LC/AO/BR/SA/PK/LH/BZ/PL），2023 年的超额几乎全靠它们", foot=FOOT)
    L = T["legs"]
    fig.text(0.06, 0.892, "3.1 趋势腿：满仓 vs 新品种半仓", fontsize=10.5, weight="bold", va="top")
    rows = [["口径", "满仓（现行）", "新品种半仓", "差"],
            ["4 年（2022-08~2026-11）年化", f"{L['4y']['old']['cagr']:.2f}%", f"{L['4y']['half']['cagr']:.2f}%",
             f"{L['4y']['half']['cagr'] - L['4y']['old']['cagr']:+.2f}pp"],
            ["4 年 Calmar", f"{L['4y']['old']['calmar']:.2f}", f"{L['4y']['half']['calmar']:.2f}",
             f"{L['4y']['half']['calmar'] - L['4y']['old']['calmar']:+.2f}"],
            ["4 年 最大回撤", f"{L['4y']['old']['mdd']:.2f}%", f"{L['4y']['half']['mdd']:.2f}%",
             f"{L['4y']['half']['mdd'] - L['4y']['old']['mdd']:+.2f}pp"],
            ["20 年（2005-2026）年化", f"{L['20y']['old']['cagr']:.2f}%", f"{L['20y']['half']['cagr']:.2f}%",
             f"{L['20y']['half']['cagr'] - L['20y']['old']['cagr']:+.2f}pp"],
            ["20 年 Calmar", f"{L['20y']['old']['calmar']:.2f}", f"{L['20y']['half']['calmar']:.2f}",
             f"{L['20y']['half']['calmar'] - L['20y']['old']['calmar']:+.2f}"],
            ["20 年 最大回撤", f"{L['20y']['old']['mdd']:.2f}%", f"{L['20y']['half']['mdd']:.2f}%",
             f"{L['20y']['half']['mdd'] - L['20y']['old']['mdd']:+.2f}pp"],
            ["20 年最差年份", f"{L['20y']['old']['worst_yr']:.2f}%", f"{L['20y']['half']['worst_yr']:.2f}%",
             f"{L['20y']['half']['worst_yr'] - L['20y']['old']['worst_yr']:+.2f}pp"]]
    y = table(fig, 0.06, 0.864, rows, [0.30, 0.15, 0.15, 0.13], aligns=["l", "r", "r", "r"], size=7.2)

    fig.text(0.06, 0.700, "3.2 风险预算：15% 的权重，57% 的风险", fontsize=10.5, weight="bold", va="top")
    ax = fig.add_axes([0.11, 0.455, 0.42, 0.21])
    keys = ["trend", "cs", "sv", "arb", "volL"]
    cols = {"trend": "#0d9488", "cs": "#1d4ed8", "sv": "#f59e0b", "arb": "#94a3b8", "volL": "#c0392b"}
    CNK = {"trend": "趋势", "cs": "选股", "sv": "卖方", "arb": "套利", "volL": "买跨"}
    labels = ["A 现行\n60/15/10/15", "B +买跨10%\n55/15/10/10/10", "C B+半仓趋势"]
    bottom = np.zeros(3)
    for k in keys:
        vals = np.array([F["A"]["risk"].get(k, 0), F["B"]["risk"].get(k, 0), F["C"]["risk"].get(k, 0)])
        if vals.sum() == 0:
            continue
        ax.bar(labels, vals, bottom=bottom, color=cols[k], label=CNK[k])
        bottom += vals
    ax.axhline(45, color="#111", ls="--", lw=1)
    ax.set_title("风险贡献（%，虚线 = 45% 上限）", fontsize=9.5)
    ax.legend(fontsize=7, ncol=3, loc="lower center")
    ax.tick_params(labelsize=6.8)

    b, c, d, a = F["B"], F["C"], F["D"], F["A"]
    para(fig, 0.575, 0.680, [
        ("h", "3.3 组合层面"),
        ("p", f"A 现行：k={a['k']:.2f}、年化 {a['cagr']:.2f}%、回撤 {a['mdd']:.2f}%、"
              f"Calmar **{a['calmar']:.2f}**，趋势风险 {a['risk']['trend']:.0f}%。"),
        ("p", f"B +买跨 10%：k={b['k']:.2f}、年化 {b['cagr']:.2f}%、回撤 {b['mdd']:.2f}%、"
              f"Calmar **{b['calmar']:.2f}**，趋势风险降到 {b['risk']['trend']:.0f}%。"),
        ("p", f"C B 但趋势半仓：Calmar **{c['calmar']:.2f}**（年化 −{b['cagr'] - c['cagr']:.2f}pp）—— 这就是保险的价格。"),
        ("p", f"D 只做风险上限（不加买跨）：Calmar {d['calmar']:.2f}，年化 {d['cagr']:.2f}%。"),
        ("p", "**加买跨比单纯压低趋势划算**：同样的风险预算（趋势 37% vs 40%），B 比 D 多赚 "
              f"{b['cagr'] - d['cagr']:.2f}pp 年化、Calmar 高 {b['calmar'] - d['calmar']:.2f}。"),
    ], size=8.2, width=46)

    para(fig, 0.06, 0.300, [
        ("h", "3.4 为什么「新品种半仓」值得做，尽管它降指标"),
        ("p", "① 27 个品种里 9 个是 2019 年后上市（EC 只有 2.9 年、BZ/PL 不到 1.5 年），"
              "「等风险配权」给它们的风险预算和 20 年老品种一样多，但它们的可交易性（涨跌停、流动性、保证金）差得多；"),
        ("p", "② 2023 年（组合样本内最顺的一年）全 27 品种 +9.55%、老 18 品种 **−0.06%**、"
              "上市满 2 年才交易 +3.07% —— **超额几乎全是新品种贡献**，这部分不可复现；"),
        ("p", "③ 所以半仓不是「优化」，而是「把运气折价」：4 年 Calmar 0.89 → 0.65，"
              "换来的是「不会在 2027 年因为一个上市 1 年的品种把趋势腿打穿」。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf, F):
    a, b, c, d = F["A"], F["B"], F["C"], F["D"]
    fig = page("落地建议：先上 B（买跨 10%），半仓作为保险选项", "以及三条必须盯着的风险", foot=FOOT)
    fig.text(0.06, 0.890, "4.1 推荐动作", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["买跨式腿从 5% 提到 10%（用重算版，IV<0.9×RV）", "做",
             f"Calmar {a['calmar']:.2f}→{b['calmar']:.2f}、回撤 {a['mdd']:.2f}%→{b['mdd']:.2f}%，且 0 保证金（不占卖方额度）"],
            ["趋势腿新品种（上市<2年）半仓", "可选（保险）",
             f"让 Calmar 从 {b['calmar']:.2f} 降到 {c['calmar']:.2f}，代价 {b['cagr'] - c['cagr']:.2f}pp 年化；换来的是「2023 式运气」不可复现的保险"],
            ["单腿风险贡献 ≤45% 硬约束写进 config", "做",
             f"纯风控：Calmar {a['calmar']:.2f}→{d['calmar']:.2f}，回撤 {a['mdd']:.2f}%→{d['mdd']:.2f}%"],
            ["继续追 TimesFM 的 IC", "不做", "已证明 IC +117% → 组合 Calmar +0.00（§11.211）"],
            ["提高杠杆到占用 85%", "不做", "波动会先撞 6% 红线（A 方案：k 被压到 1.32）"]]
    y = table(fig, 0.06, 0.862, rows, [0.285, 0.09, 0.51], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "4.2 三条必须盯着的风险", fontsize=10.5, weight="bold", va="top")
    y = para(fig, 0.06, y - 0.046, [
        ("p", "① **买跨腿是右偏分布**：胜率 35%，靠少数几笔翻倍。若连续 12 个月没大行情，这条腿会持续小亏 —— "
              "必须按「保险费」记账，否则会在最难受的时候砍掉它。"),
        ("p", "② **趋势腿处在顺风期**：4.2 年样本里商品趋势多，20 年口径 Calmar 只有 0.68。新品种半仓只能缓解，"
              "消除不了「震荡市连续小亏」。"),
        ("p", "③ **差值是回撤路径，不是收益能力**：A/B 的日收益序列高度重叠（共用同三个腿），"
              f"Calmar {a['calmar']:.2f}→{b['calmar']:.2f} 主要来自回撤变小。要 12 个月才能确认。"),
        ("h", "4.3 下一步（建议顺序）"),
        ("p", "1）把「单腿风险 ≤45%」写进 `portfolio/config.yaml`（今天就能做，纯风控）；"),
        ("p", "2）买跨腿按 10% 挂影子账本（`portfolio/shadow_rec.json` 加 volL 10%），与实盘并行 1 个月；"),
        ("p", "3）12 个月后复核：若买跨腿滚动 12 个月收益为负且回撤 > 年化，降回 5%。"),
    ], size=8.5, width=101)

    fig.text(0.06, 0.430, "4.4 这一步之后，还剩下哪些「免费」的事", fontsize=10.5, weight="bold", va="top")
    rows = [["候选", "成本", "预期", "说明"],
            ["日内 t+0 腿可行性探针", "0 元，1 天", "决定做/不做", "bars1m 已入库；与所有日频腿零相关，分散价值最高，但必须先证扣成本有正期望"],
            ["数据补齐 + 幸存者偏差复核", "0 元，1~2 天", "把基线修准", "Tushare bydate 还缺 1,674 天；2010-2019 中证1000 成分自建，洗掉 cs 腿的超额虚高"],
            ["跨品种价差（T-TS / 豆棕油 / IF-IM）", "0 元，2~3 天", "+0.1~0.2 Calmar", "替代 Calmar 只有 0.63 的期权套利腿，与现有腿相关性天然低"],
            ["商品分板块趋势（黑/能化/农产/贵金属）", "0 元，2 天", "趋势腿更稳", "现在 27 品种一锅炒，板块轮动时集中回撤；拆 4 条可做板块风险预算"],
            ["实盘（CTP 通道）", "取决于券商", "最大未知", "paper 与 live 的滑点/成交差，比再跑 300 元模型值钱"]]
    y2 = table(fig, 0.06, 0.402, rows, [0.24, 0.10, 0.13, 0.42], aligns=["l", "l", "l", "l"], size=7.0)
    fig.text(0.06, y2 - 0.008, "一句话：接下来最有价值的不再是「更准的模型」，而是「更多不占保证金、相关性又低的腿」，"
                               "以及「把基线和执行坐实」。", fontsize=8.6, color="#c0392b", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    V = J("vol_long_full_stats.json")
    T = J("trend_half_stats.json")
    F = J("p0p1_final.json")
    out = ARC / "00_P0P1.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, V, F)
        p2(pdf, V)
        p3(pdf, T, F)
        p4(pdf, F)
        pdf.infodict()["Title"] = "P0+P1 买跨腿与风险预算 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
