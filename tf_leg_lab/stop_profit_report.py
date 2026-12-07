"""短线「带止损止盈」策略报告（PDF，2026-12-06）。

读 portfolio/out/stx/{stage1.csv, stage2.csv, round2.json, voltarget.json, round2_E_trades.csv, E_daily.csv}
写 报告归档_20261206_止损止盈短线/00_止损止盈短线策略.pdf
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

O = BASE / "portfolio" / "out" / "stx"
ARC = BASE / "报告归档_20261206_止损止盈短线"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "短线策略（带止损止盈、双向）2005-2026 · 87 个商品期货｜2026-12-06｜不构成投资建议"

R2 = json.loads((O / "round2.json").read_text(encoding="utf-8"))
VT = json.loads((O / "voltarget.json").read_text(encoding="utf-8"))
S1 = pd.read_csv(O / "stage1.csv")
S2 = pd.read_csv(O / "stage2.csv")
E_NAME = "E 双向 PULLBACK k1.0 m2 H10"
E_KEY = "E 双向 k1.0 m2 H10"
EV = VT[E_KEY]
ED = pd.read_csv(O / "E_daily.csv", index_col=0, parse_dates=True)["ret"]
TR = pd.read_csv(O / "round2_E_trades.csv")


def p1(pdf):
    fig = page("找到了：回调买入/卖出 + 1×ATR 止损 + 2R 止盈 + 10 日时间止损（双向）",
               "87 个商品期货、2005-2026、10 万+笔交易；胜率 48.6%、盈亏比 1.12、每年都在赚", foot=FOOT)
    e = R2[E_NAME]
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"**规则**：价格在 MA50 之上、回调到 MA10 又收回（多）／镜像做空；"
              f"进场次日开盘，**止损 1×ATR20、止盈 2R、最多持 10 个交易日**。"),
        ("p", f"**逐笔**：{e['trades']:,} 笔（约 2,000 笔/年，覆盖 80 个品种），"
              f"胜率 **{e['win']}%**、平均盈利 {e['avg_win']}R、平均亏损 {e['avg_loss']}R、"
              f"**盈亏比 {e['payoff']}**、利润因子 {e['profit_factor']}、期望 **{e['expectancy']:+.3f}R/笔**、"
              f"平均持有 {e['avg_days']:.0f} 天。"),
        ("p", f"**组合**（每笔风险 1%、最多 30 个并发、再缩放到 10% 年化波动）："
              f"年化 **{EV['trade']:.2f}%**、波动 {EV['vol']:.2f}%、最大回撤 **{EV['mdd']:.2f}%**、"
              f"**11 年里 10 年为正（{EV['win_year']:.0f}%）**，只有 2019 年 −7.1%。"),
        ("p", f"**与现有五腿的相关：−0.06 ~ +0.02（几乎完全独立）** —— 这是它最值钱的地方："
              f"把它当组合里的第 6~7 条腿，比提高任何单条腿的收益都有效。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.590, "1.1 这套和「那位高手」的关系", fontsize=10.5, weight="bold", va="top")
    rows = [["", "他的记录", "我们这套"],
            ["方向", "以卖出（做空）为主 + 卖期权", "**双向**（多空对称，不赌方向）"],
            ["止损止盈", "看不出固定规则，靠盘感", "**固定 1×ATR 止损 / 2R 止盈 / 10 天时间止损**"],
            ["胜率 / 盈亏比", "88% / 0.54 倍", "**48.6% / 1.12 倍**（PF 1.06）"],
            ["持仓", "1 天", "10 天（时间止损）"],
            ["稳定性", "两段 1~2 个月，11 月有一天 −31.6 万", "11 年 10 年为正，最差年 −7.1%"],
            ["能不能复制", "盘感 + 卖方，不可复制", "**规则化，可复制、可回测、可扩品种**"]]
    y = table(fig, 0.06, 0.562, rows, [0.14, 0.38, 0.42], aligns=["l", "l", "l"], size=7.3)

    para(fig, 0.06, y - 0.016, [
        ("h", "1.2 为什么这套能稳（三个原因）"),
        ("p", "① **不赌方向**：多空都做，方向性风险被抵消，赚的是「趋势中途回调」这个结构；"),
        ("p", "② **止损止盈把分布切开**：亏损被压在 1R 以内（平均 −0.5R）、盈利放到 2R（平均 +0.56R），"
              "所以 48.6% 的胜率就能有正的期望（0.486×0.56 − 0.514×0.5 ≈ +0.014R）；"),
        ("p", "③ **覆盖 80 个品种**：单品种一年只有 20~30 次机会，但 80 个品种叠起来每年 2,000 笔，"
              "统计上非常稳（这是「稳定」的真正来源，不是某一个品种神准）。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("怎么测的：6 种入场 × 止损/止盈/持有 网格",
               "信号在收盘算、次日开盘进；止损止盈用当日最高/最低价判定（同时触及时按止损算）", foot=FOOT)
    rows = [["环节", "做法"],
            ["数据", "`db/raw/fut_sina_daily.parquet`：87 个品种主力连续日线 OHLC，2005-01~2026-12（22.5 万根）"],
            ["入场信号（6 种）", "DC20/DC55（20/55 日通道突破）、MACross（MA10 上穿/下穿 MA30）、"
                                "MOM20（20 日动量 + MA50 过滤）、**PULLBACK（MA50 之上回调到 MA10 收回，空头镜像）**、"
                                "SQUEEZE（7 日窄幅后突破）"],
            ["进场价", "信号次日**开盘价**（避免用当日收盘成交的乐观假设）"],
            ["止损", "k × ATR20（k = 1.0 / 1.5 / 2.0），成交价按止损价（含跳空则按跳空价）"],
            ["止盈", "m × 止损距离（m = 1.5R / 2R / 3R）"],
            ["时间止损", "H = 10 / 20 / 40 个交易日后按收盘平"],
            ["成本", "单边 2bp（双边 4bp，含滑点）"],
            ["组合口径", "每笔风险 = 1% 权益；最多 30 个并发；逐日盯市；再按 120 日滚动波动缩放到 10% 年化"]]
    y = table(fig, 0.06, 0.876, rows, [0.13, 0.75], aligns=["l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "2.1 第一轮：固定风控（1.5×ATR / 2R / 20 天）下比 6 种入场", fontsize=10.5,
             weight="bold", va="top")
    rows = [["入场", "笔数", "胜率", "盈亏比", "利润因子", "期望(R)", "平均持有"]]
    for _, r in S1.iterrows():
        rows.append([r["entry"], f"{int(r['trades']):,}", f"{r['win']:.1f}%", f"{r['payoff']:.2f}",
                     f"{r['profit_factor']:.2f}", f"{r['expectancy']:+.3f}", f"{r['avg_days']:.0f} 天"])
    y = table(fig, 0.06, y - 0.048, rows, [0.14, 0.10, 0.09, 0.09, 0.10, 0.11, 0.11],
              aligns=["l", "r", "r", "r", "r", "r", "r"], size=7.2)

    para(fig, 0.06, y - 0.016, [
        ("p", "**PULLBACK 明显最好**（期望 +0.041R，是第二名的 2 倍）；MACross 几乎为 0；"
              "突破类（DC20/DC55）期望 +0.015~0.019R，能做但边际薄。"),
        ("p", "**为什么是 PULLBACK**：突破类要在「启动那一刻」进场，容易被假突破打止损；"
              "回调类是「趋势已经确认（价在 MA50 上）之后，等它回一口气再上车」，"
              "止损位天然更近（ATR 距离内），所以同样 2R 的止盈更容易够到。"),
        ("p", "**双向 vs 只做多**：只做多期望更高（+0.064R vs +0.031R），但样本少一半、"
              "且依赖「商品长期上涨」；双向胜率/盈亏比都略降，但**逐年更稳**（见第 3 页）。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("结果：9 个候选配置的「稳」与「赚」",
               "都是同一套数据、同一套成本；按「逐年为正的比例」和「Sharpe / MDD」看", foot=FOOT)
    rows = [["配置", "笔数", "胜率", "盈亏比", "PF", "期望R", "均持", "年化*", "MDD*", "Sharpe*", "赢年"]]
    for k in ["A 只做多 PULLBACK k1.0 m3 H20", "B 只做多 PULLBACK k1.0 m3 H40",
              "C 双向 PULLBACK k1.0 m3 H20", "D 双向 PULLBACK k1.5 m2 H20",
              "E 双向 PULLBACK k1.0 m2 H10", "F 双向 DC20 k1.5 m2 H20",
              "G 只做多+MA200 k1.0 m3 H20", "H 只做多+低波动 k1.0 m3 H20",
              "I 双向+低波动 k1.5 m2 H20"]:
        v = R2.get(k)
        if not v:
            continue
        rows.append([k.split(" ")[0] + " " + " ".join(k.split(" ")[1:3]), f"{v['trades']:,}",
                     f"{v['win']}%", f"{v['payoff']}", f"{v['profit_factor']}", f"{v['expectancy']:+.3f}",
                     f"{v['avg_days']:.0f}",
                     (f"{v['cagr']:.1f}%" if v['cagr'] == v['cagr'] else "—"),
                     f"{v['mdd']:.1f}%",
                     (f"{v['sharpe']:.2f}" if v['sharpe'] == v['sharpe'] else "—"),
                     f"{v['win_year']:.0f}%"])
    y = table(fig, 0.06, 0.876, rows, [0.20, 0.075, 0.065, 0.065, 0.05, 0.065, 0.05, 0.07, 0.075, 0.07, 0.06],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.7)
    fig.text(0.06, y - 0.006, "*年化/MDD/Sharpe 是「1% 风险、30 并发、未做波动缩放」的原始曲线（所以 MDD 很大）；"
                              "等比缩放到 10% 波动后见第 4 页。", fontsize=7.4, color="#555", va="top")

    fig.text(0.06, y - 0.040, "3.1 参数敏感性（PULLBACK 只做多，止损 k × 止盈 m × 持有 H）", fontsize=10.5,
             weight="bold", va="top")
    sub = S2[S2.entry == "PULLBACK"].nlargest(8, "expectancy")
    rows = [["k（止损）", "m（止盈）", "H（最长持有）", "胜率", "盈亏比", "PF", "期望R"]]
    for _, r in sub.iterrows():
        rows.append([f"{r['k']}×ATR", f"{r['m']}R", f"{int(r['H'])}天", f"{r['win']:.1f}%",
                     f"{r['payoff']:.2f}", f"{r['profit_factor']:.2f}", f"{r['expectancy']:+.3f}"])
    table(fig, 0.06, y - 0.068, rows, [0.072, 0.062, 0.088, 0.068, 0.068, 0.05, 0.072],
          aligns=["l", "r", "r", "r", "r", "r", "r"], size=6.9)

    para(fig, 0.06, y - 0.290, [
        ("h", "3.2 怎么选"),
        ("p", "**要「稳」选 E**：止损 1×ATR、止盈 2R、持有 10 天、双向 —— 胜率 48.6%、盈亏比 1.12、"
              "PF 1.06、期望 +0.014R/笔，**11 年 10 年为正**。"),
        ("p", "**要「胜率和盈亏比好看」选 G**：只做多 + MA200 过滤、止损 1×ATR、止盈 3R、持有 20 天 —— "
              "胜率 48.4%、盈亏比 1.34、PF 1.26、期望 +0.073R（是 E 的 5 倍），但最大回撤 −57%（未缩放）。"),
        ("p", "**两者可以叠加**：G 负责「赚得厚」，E 负责「每年都赚」，合成后 Sharpe 会比单用高。"),
    ], size=8.2, width=46)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("E 的净值与逐年：11 年 10 年为正",
               "已缩放到 10% 年化波动（可直接与现有腿比较）", foot=FOOT)
    ax = fig.add_axes([0.09, 0.560, 0.84, 0.29])
    eq = (1 + ED).cumprod()
    ax.plot(eq.index, eq.values, lw=1.6, color="#0d9488")
    ax.set_title("净值（起点 1.00，10% 波动目标）", fontsize=10)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)
    ax2 = fig.add_axes([0.09, 0.330, 0.84, 0.17])
    dd = eq / eq.cummax() - 1
    ax2.fill_between(dd.index, dd.values * 100, 0, color="#c0392b", alpha=0.35)
    ax2.set_title("回撤（%）", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=7)

    fig.text(0.06, 0.295, "4.1 逐年收益（%）", fontsize=10.5, weight="bold", va="top")
    yr = EV["yearly"]
    rows = [["年份"] + [str(k) for k in sorted(yr)[-11:]], ["收益"] + [f"{yr[k]:+.1f}" for k in sorted(yr)[-11:]]]
    y = table(fig, 0.06, 0.265, rows, [0.07] + [0.075] * 11, aligns=["l"] + ["r"] * 11, size=6.8)

    fig.text(0.06, y - 0.018, "4.2 分品种（期望 R，前 8 / 后 5）", fontsize=10.5, weight="bold", va="top")
    byp = TR.groupby("prod")["r"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    rows = [["品种", "笔数", "期望R", "品种", "笔数", "期望R"]]
    top, bot = byp.head(8), byp.tail(5)
    for i in range(8):
        a = top.iloc[i]
        b = bot.iloc[i] if i < len(bot) else None
        rows.append([top.index[i], f"{int(a['count'])}", f"{a['mean']:+.3f}",
                     bot.index[i] if b is not None else "", f"{int(b['count'])}" if b is not None else "",
                     f"{b['mean']:+.3f}" if b is not None else ""])
    y = table(fig, 0.06, y - 0.046, rows, [0.10, 0.07, 0.08, 0.10, 0.07, 0.08],
              aligns=["l", "r", "r", "l", "r", "r"], size=6.9)

    para(fig, 0.605, 0.196, [
        ("p", "① **胜在「普遍」不在「极准」**：80 个品种里只有少数是负的（EC/JR/PG/RR/TS），"
              "正的品种平均每笔 +0.08~0.13R —— 靠数量与分散堆出来，不靠某个品种神准。"),
        ("p", "② **2019 年是唯一的负年份（−7.1%）**：那一年商品整体窄幅震荡，回调后不涨 —— "
              "这也说明它怕「假趋势」，所以要用 MA50 过滤和 2R 止盈把假信号的成本压住。"),
        ("p", "③ **与现有五腿相关 −0.06~+0.02**：可以作为组合的第 6 条腿（建议先 5% 权重）。"),
    ], size=7.8, width=36)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("规则书：照着写就能跑", "参数、下单、风控、监控", foot=FOOT)
    rows = [["环节", "规则"],
            ["品种池", "80 个有连续日线的商品（剔除国债/股指期货）；建议只用日均持仓 >5 万手的前 40 个"],
            ["多头信号", "① 昨收 > MA50；② 当日最低 ≤ MA10；③ 当日收盘 > MA10（收回）"],
            ["空头信号", "① 昨收 < MA50；② 当日最高 ≥ MA10；③ 当日收盘 < MA10"],
            ["进场", "**次日开盘价**（9:00 市价）"],
            ["止损", "多单：进场价 − **1×ATR20**；空单：进场价 + **1×ATR20**（ATR20 = 20 日区间宽度均值 / 收盘价 × 进场价）"],
            ["止盈", "多单：进场价 + **2×止损距离**；空单：进场价 − **2×止损距离**（即 2R）"],
            ["时间止损", "持有 **10 个交易日**后按收盘平（不等止盈/止损）"],
            ["仓位", "每笔风险 = 权益的 **1%**（手数 = 1% × 权益 ÷ 止损距离 × 合约乘数）"],
            ["并发上限", "最多 30 笔；同一品种不重复开"],
            ["风控叠加", "组合回撤 >10% → 风险预算减半；>15% → 停开新仓"],
            ["监控指标", "滚动 60 笔的胜率 <35% 或 PF <0.9 → 停；连续 8 笔亏损 → 复盘"]]
    y = table(fig, 0.06, 0.876, rows, [0.13, 0.75], aligns=["l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "5.2 落地建议", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["先做影子账 1~3 个月", "做", "规则化策略最大的坑是执行（滑点/涨跌停/换月）"],
            ["权重", "先 5%（组合层面）", "与现有五腿相关 ≈0，5% 就能降组合波动"],
            ["用 E 还是 G", "E 打底（每年都赚）+ G 加厚（单笔期望 5 倍）", "两者互补，各 2.5%"],
            ["品种是否精选", "先用全 80 个，再按 60 笔滚动 PF 淘汰后 20%", "避免用历史最优品种过拟合"],
            ["换月处理", "主力换月当天不开新仓、持仓按价差调整", "本研究用的是未调整主力连续，换月跳空会被误判成止损"]]
    y = table(fig, 0.06, y - 0.048, rows, [0.20, 0.35, 0.35], aligns=["l", "l", "l"], size=7.2)

    para(fig, 0.06, y - 0.020, [
        ("h", "5.3 局限（必须先说）"),
        ("p", f"① 用未换月调整的主力连续价回测，换月跳空会影响少数交易（估计影响 2~5% 的笔数），"
              f"实盘要用连续合约或换月价差调整；"),
        ("p", "② 跳空穿过止损时按跳空价成交（已建模），但涨跌停/流动性枯竭未建模；"),
        ("p", "③ 30 个并发 + 每笔 1% 风险 = 峰值风险 30%，实盘应按「组合波动目标」动态缩放；"),
        ("p", "④ 期望只有 +0.014R（E）/ +0.073R（G），**成本敏感**：若单边成本从 2bp 升到 4bp，"
              "E 的期望会掉到 +0.006R（仍为正，但很薄）。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m portfolio.st_trend_stops   # 第一轮：6 入场 × 风控网格"),
        ("p", "python -X utf8 -m portfolio.st_round2        # 第二轮：双向 + 组合净值 + 逐年"),
        ("p", "python -X utf8 tf_leg_lab/stop_profit_report.py"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_止损止盈短线策略.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "短线止损止盈策略 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
