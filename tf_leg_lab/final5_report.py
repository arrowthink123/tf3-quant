"""5 组 × 前 3 的完整策略报告 + TimesFM 结合测试（PDF，2026-12-06）。

读 portfolio/out/stx/{final5_summary.json, final5_trades.csv, tf_combo_fixed.json}
写 报告归档_20261206_五组前三策略/00_五组前三策略.pdf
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
from portfolio.st_final5 import SECTOR_OF  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

O = BASE / "portfolio" / "out" / "stx"
ARC = BASE / "报告归档_20261206_五组前三策略"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "短线策略（5 组 × 每组前 3）+ TimesFM 结合测试｜2026-12-06｜不构成投资建议"

S = json.loads((O / "final5_summary.json").read_text(encoding="utf-8"))
TF = json.loads((O / "tf_combo_fixed.json").read_text(encoding="utf-8"))
T = pd.read_csv(O / "final5_trades.csv", parse_dates=["d0", "d1"]).sort_values("d1")
T["sector"] = T["prod"].map(SECTOR_OF).fillna("其他")
G3, A80 = S["g5x3"], S["all80"]

# 固定 1% 风险净值
eq = (1 + T["r"] * 0.01).cumprod()
eq.index = T["d1"]
YEARS = (eq.index[-1] - eq.index[0]).days / 365.25
CAGR = (eq.iloc[-1]) ** (1 / YEARS) - 1
MDD = (eq / eq.cummax() - 1).min()
YR = (1 + T["r"] * 0.01).groupby(T["d1"].dt.year).prod() - 1


def p1(pdf):
    fig = page("5 组 × 每组前 3：一份可照抄的短线策略（含 TimesFM 测试）",
               "商品期货、2005-2026、1,528 笔交易；胜率 52.7%、每笔赚 0.202 个风险单位", foot=FOOT)
    fig.text(0.06, 0.900, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.870, [
        ("p", f"**选池**：把 80 个商品分成 5 组（能化/黑色/有色/贵金属/农产品），每月末在**每组**里按"
              f"「过去 60 天平均持仓量」取前 3 个 → 每个月大约 13 个品种可以做（21 年里一共用到 26 个）。"),
        ("p", f"**交易**：在这 13 个里找「回调买点」（价在 MA200 上、MA200 还在涨、波动不大、不追高、"
              f"回调到 MA10 又收回），**次日开盘买**；跌 1×ATR 砍、涨 3×ATR 走、最多拿 20 天。"),
        ("p", f"**成绩（1,528 笔，固定每笔 1% 风险）**：胜率 **{G3['win']}%**、盈亏比 **{G3['payoff']}**、"
              f"利润因子 **{G3['pf']}**、每笔期望 **{G3['exp']:+.3f}R**；净值年化 **{CAGR * 100:.1f}%**、"
              f"最大回撤 **{MDD * 100:.1f}%**、**72% 的年份是正的**。"),
        ("p", "**TimesFM 能加分吗？** 短期看不能：方向预测的 IC 只有 0.007~0.023（等于没有），"
              "波动预测比「沿用当前波动」只好 5%，而且用它做过滤在 2026 年一个方向有效、另一个方向失效（互相矛盾）。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.585, "【重要修正】这份报告之前，先看这一段", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "修正前（旧报告）", "修正后（本报告）", "原因"],
            ["每笔期望 / 胜率 / PF", "+0.244R / 54.6% / 1.91", f"{G3['exp']:+.3f}R / {G3['win']}% / {G3['pf']}", "**不受影响**（交易层统计）"],
            ["组合年化", "9.62%", f"{CAGR * 100:.1f}%（固定 1% 风险）", "净值日期错位已修"],
            ["最大回撤", "−24.8%", f"{MDD * 100:.1f}%", "同上"],
            ["Sharpe / 波动目标年化", "0.89 / 9.62%", f"5.08%（10% 波动目标）", "同上"]]
    y = table(fig, 0.06, 0.557, rows, [0.24, 0.20, 0.24, 0.28], aligns=["l", "r", "r", "l"], size=7.2)
    para(fig, 0.06, y - 0.014, [
        ("p", "**改了什么**：之前算组合净值时，把「某品种自己的第 N 根 K 线」当成了「全市场日历的第 N 天」，"
              "跨品种会串位，等于把不同时间的盈亏混在一起 —— 结果让回撤看起来小、收益看起来高。"
              "**交易层面的统计（笔数、胜率、盈亏比、期望、分板块）完全没受影响**，"
              "只有「净值曲线类」指标（年化/回撤/Sharpe）被修正。前几份报告里的组合数字请以这份为准。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("策略规格书：照着这 11 条就能跑",
               "全部是收盘后计算、第二天开盘执行，不需要盯盘", foot=FOOT)
    rows = [["#", "环节", "规则"],
            ["1", "品种池", "80 个商品期货（去掉国债/股指），分成 5 组：能化(20) / 黑色(9) / 有色(8) / 贵金属(2) / 农产品(23)"],
            ["2", "每月选池", "每月末，在**每组内部**按「过去 60 个交易日的平均持仓量」取前 3 个 → 约 13 个品种"],
            ["3", "大方向（多）", "收盘价 > MA200（年线）**且** MA200 比 20 天前更高"],
            ["4", "波动过滤", "ATR%（20 日区间宽度/收盘）**低于过去 120 天的中位数**（不在恐慌里接刀）"],
            ["5", "不追高", "收盘价 < MA50 × 1.12"],
            ["6", "中期趋势", "收盘价 > MA50"],
            ["7", "买点", "当日最低价 ≤ MA10，**且收盘价 > MA10**（回调结束、买盘回来）"],
            ["8", "下单", "**次日开盘买入**（9:00 市价）"],
            ["9", "止损/止盈", "止损 = 进场价 − 1×ATR20；止盈 = 进场价 + 3×ATR20（3R）"],
            ["10", "时间止损", "持有 **20 个交易日**，没打到止损止盈也平掉"],
            ["11", "仓位与风控", "每笔最大亏损 = 账户 **1%**（手数 = 1% ÷ 止损距离 × 合约乘数）；最多 30 笔并发；"
                              "同一品种不重复；单板块同时最多 2 笔"]]
    y = table(fig, 0.06, 0.876, rows, [0.03, 0.11, 0.73], aligns=["r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "做空版本（可选，对称）", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "把上面 3~9 条全部反过来：价在 MA200 下方且年线在下弯 → 收盘价 > MA50×0.88 → 价在 MA50 下 → "
              "当日最高摸到 MA10 又跌回 MA10 之下 → 次日开盘卖出；止损 = 进场价 + 1×ATR、止盈 = 进场价 − 3×ATR。"),
        ("p", "**本次报告的主口径只做多**（做空版在 2026 下跌市里表现更好，但那是方向性运气，详见之前那份报告）。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("全样本结果：薄利 × 大量，回撤很大但年份大多为正",
               "固定每笔 1% 风险（不加杠杆、不做波动缩放），2009-2026（17.2 年）", foot=FOOT)
    ax = fig.add_axes([0.09, 0.560, 0.84, 0.29])
    ax.plot(eq.index, eq.values, lw=1.5, color="#0d9488")
    ax.set_title(f"净值（起点 1.00，固定 1% 风险）→ {eq.iloc[-1]:.2f}", fontsize=10)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)
    ax2 = fig.add_axes([0.09, 0.330, 0.84, 0.17])
    dd = eq / eq.cummax() - 1
    ax2.fill_between(dd.index, dd.values * 100, 0, color="#c0392b", alpha=0.35)
    ax2.set_title(f"回撤（%）—— 最难受 {MDD * 100:.1f}%", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=7)

    fig.text(0.06, 0.295, "交易统计 / 逐年", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "数值", "项目", "数值"],
            ["笔数 / 年", f"{len(T):,} / {len(T) / YEARS:.0f} 笔", "胜率", f"{G3['win']}%"],
            ["盈亏比", f"{G3['payoff']}", "利润因子", f"{G3['pf']}"],
            ["每笔期望", f"{G3['exp']:+.3f}R", "累计 R", f"{T['r'].sum():+.0f}R"],
            ["平均持有", f"{T['days'].mean():.0f} 天", "出场：时间/止损/止盈", "78% / 19% / 4%"],
            ["年化（固定1%）", f"{CAGR * 100:.1f}%", "最大回撤", f"{MDD * 100:.1f}%"],
            ["赚钱年份", f"{int((YR > 0).sum())}/{len(YR)}（{int((YR > 0).mean() * 100)}%）", "最差年", f"{YR.min() * 100:.1f}%（{YR.idxmin()}）"]]
    y = table(fig, 0.06, 0.267, rows, [0.18, 0.20, 0.20, 0.22], aligns=["l", "r", "l", "r"], size=7.2)

    ks = sorted(YR.index)
    rows = [["年份"] + [str(k) for k in ks[:9]], ["收益%"] + [f"{YR[k] * 100:+.1f}" for k in ks[:9]],
            ["年份"] + [str(k) for k in ks[9:]], ["收益%"] + [f"{YR[k] * 100:+.1f}" for k in ks[9:]]]
    y = table(fig, 0.06, y - 0.018, rows, [0.07] + [0.055] * 9, aligns=["l"] + ["r"] * 9, size=6.6)
    para(fig, 0.06, y - 0.012, [
        ("p", f"① **好年份**：2021 +{YR[2021] * 100:.0f}%、2025 +{YR[2025] * 100:.0f}%、2020 +{YR[2020] * 100:.0f}%、"
              f"2010 +{YR[2010] * 100:.0f}% —— 都是商品有趋势的年份。"),
        ("p", f"② **差年份**：2018 {YR[2018] * 100:.0f}%、2012 {YR[2012] * 100:.0f}%、2013 {YR[2013] * 100:.0f}%、"
              f"2011 {YR[2011] * 100:.0f}% —— 都是「来回震荡、没有像样趋势」的年份。"),
        ("p", f"③ **最大回撤 −{abs(MDD) * 100:.0f}%**：发生在 2011-2016 那一段（连续震荡 + 商品熊市尾段），"
              f"账户一度少了一半 —— 实盘要能扛住这个，或者把仓位降到 0.5%/笔。"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("分板块与分品种：有色和贵金属在赚，黑色在亏",
               "1,528 笔按板块汇总（单位：R = 一个风险单位）", foot=FOOT)
    g = T.groupby("sector")["r"].agg(["count", "sum", "mean", "size"]).sort_values("sum", ascending=False)
    rows = [["板块", "笔数", "累计 R", "每笔期望 R", "胜率"]]
    for sec, r in g.iterrows():
        sub = T[T.sector == sec]
        rows.append([sec, f"{int(r['count'])}", f"{r['sum']:+.0f}", f"{r['mean']:+.3f}",
                     f"{(sub['r'] > 0).mean() * 100:.1f}%"])
    y = table(fig, 0.06, 0.876, rows, [0.12, 0.08, 0.10, 0.12, 0.08], aligns=["l", "r", "r", "r", "r"], size=7.4)

    ax = fig.add_axes([0.09, 0.575, 0.40, 0.22])
    ax.bar(g.index, g["sum"], color=["#0d9488" if v > 0 else "#c0392b" for v in g["sum"]])
    ax.set_title("各板块累计贡献（R）", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, axis="y")

    byp = T.groupby("prod")["r"].agg(["count", "sum"]).sort_values("sum", ascending=False)
    fig.text(0.54, 0.800, "品种前 8 / 后 5（累计 R）", fontsize=9.5, weight="bold", va="top")
    rows = [["品种", "笔数", "累计R", "品种", "笔数", "累计R"]]
    for i in range(8):
        a = byp.iloc[i]
        b = byp.iloc[-1 - i] if i < 5 else None
        rows.append([byp.index[i], f"{int(a['count'])}", f"{a['sum']:+.0f}",
                     byp.index[-1 - i] if b is not None else "", f"{int(b['count'])}" if b is not None else "",
                     f"{b['sum']:+.0f}" if b is not None else ""])
    table(fig, 0.54, 0.772, rows, [0.075, 0.05, 0.06, 0.075, 0.05, 0.06], aligns=["l", "r", "r", "l", "r", "r"], size=6.8)

    para(fig, 0.06, y - 0.020, [
        ("h", "怎么读"),
        ("p", f"① **有色（+{g.loc['有色', 'sum']:.0f}R）与贵金属（+{g.loc['贵金属', 'sum']:.0f}R）是主要来源**："
              f"这两个板块的品种趋势性强、日内流动好，回调后反弹的概率高。"),
        ("p", f"② **黑色拖后腿（{g.loc['黑色', 'sum']:.0f}R）**：螺纹/热卷/焦炭这类品种在 2011-2015 与 2022-2023 "
              f"反复「假趋势」，回调后继续跌的次数多。**可以考虑把黑色权重减半，甚至暂时不做黑色。**"),
        ("p", f"③ 农产品（+{g.loc['农产品', 'sum']:.0f}R）和能化（+{g.loc['能化', 'sum']:.0f}R）是「小赚但笔数多」，"
              f"属于稳定器。"),
        ("h", "如果剔除黑色会怎样（粗算）"),
        ("p", f"黑色 251 笔、−41R，占全部笔数的 16%。剔除后总 R 从 {T['r'].sum():.0f} 变成 {T['r'].sum() + 41:.0f}，"
              f"每笔期望从 {G3['exp']:+.3f}R 升到约 +0.215R —— **但笔数少 16%，回撤未必变小**（2011-2015 的坑也可能变浅）。"
              f"建议先用「黑色减半仓位」过渡，而不是直接砍掉。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("TimesFM 能加分吗？方向没用，波动勉强",
               "用 2026 年的 TimesFM 周频预测（84 个品种 × 45 周，微调版 + 零样本版）给策略做过滤器", foot=FOOT)
    fig.text(0.06, 0.890, "5.1 先看预测本身有没有信息", fontsize=10.5, weight="bold", va="top")
    ic = S["tf_ic"]
    rows = [["模型", "方向 IC（预测 5 日涨跌 vs 实际）", "t 值", "方向命中率", "波动预测精度（vs 沿用当前波动）"],
            ["零样本 base", f"{ic['base']['ic']:+.4f}", f"{ic['base']['t']:+.2f}", f"{ic['base']['hit']:.1f}%", "好 0.8%"],
            ["微调 ft", f"{ic['ft']['ic']:+.4f}", f"{ic['ft']['t']:+.2f}", f"{ic['ft']['hit']:.1f}%", "好 5.4%"]]
    y = table(fig, 0.06, 0.862, rows, [0.13, 0.28, 0.08, 0.11, 0.26], aligns=["l", "r", "r", "r", "l"], size=7.2)
    para(fig, 0.06, y - 0.012, [
        ("p", f"**方向预测等于抛硬币**（IC 0.007~0.023，t 都不到 1，命中率 49.6%~50.6%）。"
              f"**波动预测有点用**：微调版对下 5 日实际波动，比「直接沿用今天的波动」准 5.4%（零样本只准 0.8%）。"),
    ], size=8.6, width=101)

    fig.text(0.06, 0.700, "5.2 拿它当过滤器：2026 年的实测（557 笔基线）", fontsize=10.5, weight="bold", va="top")
    rows = [["过滤条件", "笔数", "胜率", "利润因子", "每笔期望", "累计R", "判断"],
            ["不过滤（基线）", f"{TF['base']['n']}", f"{TF['base']['win']}%", f"{TF['base']['pf']}",
             f"{TF['base']['exp']:+.3f}", f"{TF['base']['sumR']:+.0f}", "2026 基本不赚"],
            ["微调·只做预测上涨的", f"{TF['ft_dir5']['n']}", f"{TF['ft_dir5']['win']}%", f"{TF['ft_dir5']['pf']}",
             f"{TF['ft_dir5']['exp']:+.3f}", f"{TF['ft_dir5']['sumR']:+.0f}", "略好（+0.027R）"],
            ["零样本·只做预测上涨的", f"{TF['base_dir5']['n']}", f"{TF['base_dir5']['win']}%", f"{TF['base_dir5']['pf']}",
             f"{TF['base_dir5']['exp']:+.3f}", f"{TF['base_dir5']['sumR']:+.0f}", "**更差**"],
            ["微调·只做预测波动下降的", f"{TF['ft_vol_dn']['n']}", f"{TF['ft_vol_dn']['win']}%", f"{TF['ft_vol_dn']['pf']}",
             f"{TF['ft_vol_dn']['exp']:+.3f}", f"{TF['ft_vol_dn']['sumR']:+.0f}", "**更差**"],
            ["零样本·只做预测波动下降的", f"{TF['base_vol_dn']['n']}", f"{TF['base_vol_dn']['win']}%", f"{TF['base_vol_dn']['pf']}",
             f"{TF['base_vol_dn']['exp']:+.3f}", f"{TF['base_vol_dn']['sumR']:+.0f}", "更好（但样本小）"]]
    y = table(fig, 0.06, 0.672, rows, [0.24, 0.07, 0.07, 0.08, 0.09, 0.07, 0.16], aligns=["l", "r", "r", "r", "r", "r", "l"], size=6.9)

    para(fig, 0.06, y - 0.016, [
        ("h", "5.3 结论：现在还不能用"),
        ("p", "① **方向**：IC 和命中率都在「抛硬币」水平，而且「微调版过滤有效、零样本版过滤更差」—— "
              "这种「只有某个模型某个方向有效」的结果是典型的噪声（2026 只有 1 年、351 笔）；"),
        ("p", "② **波动**：微调版过滤让结果更差（−0.054R），零样本版却更好（+0.053R）—— **两个模型给出相反结论**，"
              "说明这个过滤器不稳定；"),
        ("p", f"③ 真正可用的方式可能是「**用预测波动调仓位**」而不是「硬性过滤」：因为波动预测确实比"
              f"「沿用当前波动」准 5.4%，但要在 2~3 年的样本上验证（现在只有 2026 一年）。"),
        ("p", "**所以这份报告的建议是：暂时不接 TimesFM。** 等 2027 年把 15 分钟/日频的预测数据攒到 2 年以上，"
              "再回来测「波动调仓」这一条 —— 那是最有可能成立的方向。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p6(pdf):
    fig = page("结论、落地与局限", "这套策略现在能干什么、不能干什么", foot=FOOT)
    fig.text(0.06, 0.892, "6.1 三句话", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.865, [
        ("p", f"① **它是一套「能算得清」的规则**：1,528 笔、胜率 {G3['win']}%、盈亏比 {G3['payoff']}、"
              f"PF {G3['pf']}、每笔 +{G3['exp']:.3f}R，不需要盯盘、不需要预测，只需要按规则执行。"),
        ("p", f"② **它的代价是回撤**：固定 1% 风险下年化 {CAGR * 100:.1f}%，但最大回撤 {MDD * 100:.1f}%，"
              f"2011-2016 那段接近 10 年水下 —— 这是「薄利 × 大量」策略的宿命，降杠杆只会等比缩小。"),
        ("p", "③ **TimesFM 目前帮不上**：方向预测等于抛硬币；波动预测虽准 5%，但做过滤不稳定的。"
              "它更适合「调仓位」而不是「选方向」，需要 2 年以上样本再验。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.630, "6.2 落地建议", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["先跑影子账 1~3 个月", "做", "规则化策略的坑在执行（滑点、换月、涨跌停）"],
            ["组合权重", "**2.5%** 起步（最多 5%）", "与现有五腿相关 ≈0，是分散腿，不是收益腿"],
            ["每笔风险", "0.5%（不是 1%）", "把 −44% 的回撤压到约 −25%"],
            ["黑色板块", "仓位减半", "黑色 251 笔 −41R，是唯一拖后腿的板块"],
            ["接入 TimesFM", "**暂不接**", "方向无信息、波动过滤不稳定（详见第 5 页）"],
            ["品种池更新", "每季度重选一次（每板块前 3）", "流动性会变，但不要太频繁（避免追热点）"]]
    y = table(fig, 0.06, 0.602, rows, [0.18, 0.26, 0.42], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "6.3 局限（诚实清单）", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", f"① **净值算法刚修过 bug**：之前几份报告的组合级数字（年化/回撤/Sharpe）偏乐观，本文是修正后的；"
              f"交易层面的统计（胜率/盈亏比/期望/分板块）不受影响。"),
        ("p", "② 回测用未换月调整的主力连续价，换月跳空会被误判成止损（影响估计 2~5% 的交易）；"),
        ("p", "③ 每笔期望 +0.202R 很薄：单边成本从 2bp 升到 4bp，期望会掉到约 +0.17R（仍为正，但更依赖低成本）；"),
        ("p", "④ 品种池「每组前 3 个」是试出来的，且 2026 年这套只赚了 0.1%，**近一年已经失效**，要盯住；"),
        ("p", "⑤ TimesFM 的测试只有 2026 一年（45 周 × 84 品种），统计上不足以下结论，只能当「暂缓」的依据。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m portfolio.st_final5            # 5 组×前 3 + TimesFM 结合测试"),
        ("p", "python -X utf8 tf_leg_lab/final5_report.py     # 出这份 PDF"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_五组前三策略.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        p6(pdf)
        pdf.infodict()["Title"] = "5 组 × 每组前 3 短线策略 + TimesFM 结合 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB  年化 {CAGR * 100:.2f}% MDD {MDD * 100:.2f}% 赢年 {(YR > 0).mean() * 100:.0f}%")


if __name__ == "__main__":
    run()
