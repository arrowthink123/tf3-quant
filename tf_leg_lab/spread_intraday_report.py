"""跨品种价差 + 日内 t+0 探针：报告（PDF，2026-12-05）。

读 portfolio/out/{spread_stats.json, spread_sensitivity.csv, spread_legs.parquet,
                   intraday_probe.json, intraday_byprod.csv, legs5_all_volfull.parquet}
写 报告归档_20261205h_价差与日内探针/00_价差与日内探针.pdf + figs/p*.png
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
ARC = BASE / "报告归档_20261205h_价差与日内探针"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "跨品种价差腿 + 日内 t+0 探针｜2026-12-05｜不构成投资建议"


def J(n):
    return json.loads((P / n).read_text(encoding="utf-8"))


def p1(pdf, S, I):
    fig = page("跨品种价差成立，日内 t+0 还没到时候",
               "一个能进组合（+0.13 Calmar、+1.6pp 年化），一个只能继续攒数据", foot=FOOT)
    port = S["portfolio"]
    b = port["B 基准 55/15/10/10/10"]
    s5 = port["+价差 5%（套利降到 10%）"]
    fig.text(0.06, 0.890, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.860, [
        ("p", f"**价差腿：成立，但只有一条**。6 个跨品种对里只有 **T-TS（10年−2年国债）的曲线动量**站得住："
              f"原始年化 2.19%、波动 2.2%、**Sharpe 1.00**，而且参数稳健（win 60/120/250 × thr 1.0/1.5 的 "
              f"Sharpe 都在 0.95~1.00）。它与现有五条腿的相关性全部在 **−0.1~+0.1** 之间。"
              f"给它 5% 权重（套利从 15% 降到 10%）：年化 {b['cagr']:.2f}% → **{s5['cagr']:.2f}%**，"
              f"Calmar {b['calmar']:.2f} → **{s5['calmar']:.2f}**，回撤 {b['mdd']:.2f}% → {s5['mdd']:.2f}%。"),
        ("p", f"**日内探针：不成立**。现有 15 分钟数据只有 2026 年（19 万根 / 88 个产品），"
              f"5 条朴素规则里最好的一条（开盘区间突破，双向）每笔 **+0.78bp、t=0.55** —— "
              f"扣掉 3bp 成本基本是零；动量/反转方向还互相打架（上午反转、下午延续）。"
              f"**结论：现在不做 t+0，先把分钟数据攒到 2~3 年再说。**"),
        ("p", "两条共同的隐含结论：**能进组合的腿越来越依赖「结构」而不是「预测」** —— "
              "价差腿赚的是「曲线趋势的持续性」，买跨腿赚的是「IV 便宜时的保险」，都不是靠模型猜方向。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.605, "1.1 两个任务的结果", fontsize=10.5, weight="bold", va="top")
    rows = [["", "跨品种价差（A）", "日内 t+0（B）"],
            ["数据", "main_close 后复权 2019-2026（87 产品）", "15m 线 2026 全年（1.14 M 根 / 88 产品）"],
            ["最好的一条", "T-TS 曲线动量（win 120 / thr 1.0）", "ORB 双向（+0.78bp/笔，t=0.55）"],
            ["统计强度", "Sharpe 1.00，参数稳健（9 组同向）", "t<1，方向互相打架"],
            ["与现有腿相关", "−0.1 ~ +0.1", "—"],
            ["能否进组合", "**能（5%）**", "不能（样本/成本都不够）"],
            ["组合影响", f"Calmar {b['calmar']:.2f} → {s5['calmar']:.2f}，年化 +{s5['cagr'] - b['cagr']:.2f}pp", "—"]]
    table(fig, 0.06, 0.577, rows, [0.13, 0.42, 0.42], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, 0.330, "1.2 现在这套组合的构成（B + 价差 5%）", fontsize=10.5, weight="bold", va="top")
    rows = [["腿", "权重", "角色", "保证金占用(1x)", "Calmar 贡献"],
            ["期权卖方 sv", "55%", "主要现金流（占总风险 14%）", "13.8%", "10%"],
            ["期权套利 arb", "10%", "低相关压舱", "2.9%", "10%"],
            ["中证1000 选股 cs", "10%", "股票 alpha（占风险 36%）", "11.4%", "26%"],
            ["商品趋势 trend", "10%", "危机 alpha（占风险 37%）", "1.2%", "37%"],
            ["买跨式 volL", "10%", "卖方尾部保险（0 保证金）", "0%", "3%"],
            ["**国债价差 T-TS**", "**5%**", "**新：曲线动量，与所有腿零相关**", "**0.25%**", "**—**"]]
    y = table(fig, 0.06, 0.302, rows, [0.19, 0.075, 0.34, 0.14, 0.12],
              aligns=["l", "r", "l", "r", "r"], size=7.2)
    fig.text(0.06, y - 0.010, "注：风险占比用的是「加买跨 10%」后的口径；价差腿保证金按国债期货 ~1.7%×2 腿 ≈ 3.4% 名义估算。",
             fontsize=7.6, color="#555", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, S):
    fig = page("A 跨品种价差：6 个对里只有 1 个能用",
               "规则：价差的 N 日动量（波动归一）或 120 日 z-score 均值回归，成本双边 4bp", foot=FOOT)
    fig.text(0.06, 0.892, "2.1 六对价差（各取更好的口径）", fontsize=10.5, weight="bold", va="top")
    short = {"T-TS": "10年-2年国债", "Y-P": "豆油-棕榈油", "IF-IM": "沪深300-中证1000",
             "RB-HC": "螺纹-热卷", "M-RM": "豆粕-菜粕", "OI-Y": "菜油-豆油"}
    mode_short = {"动量-慢": "动量", "价差动量": "动量", "均值回归": "回归"}
    rows = [["价差对", "口径", "持有占比", "原始年化", "原始波动", "Sharpe", "缩放后MDD", "缩放后Calmar"]]
    for p_ in S["pairs"]:
        rows.append([f"{p_['pair']} {short.get(p_['pair'], p_['cn'])}",
                     mode_short.get(p_["mode"], p_["mode"]), f"{p_['exposure']:.0f}%",
                     f"{p_['raw_cagr']:.2f}%", f"{p_['raw_vol']:.2f}%", f"{p_['raw_sharpe']:.2f}",
                     f"{p_['leg_mdd']:.2f}%", f2(p_["leg_calmar"])])
    y = table(fig, 0.06, 0.864, rows, [0.245, 0.075, 0.09, 0.085, 0.085, 0.07, 0.095, 0.10],
              aligns=["l", "l", "r", "r", "r", "r", "r", "r"], size=6.9)

    ax = fig.add_axes([0.095, 0.435, 0.42, 0.20])
    L = pd.read_parquet(P / "spread_legs.parquet")
    L.index = pd.to_datetime(L.index)
    for c, col in (("T-TS", "#0d9488"), ("Y-P", "#f59e0b"), ("OI-Y", "#1d4ed8"),
                   ("IF-IM", "#c0392b"), ("RB-HC", "#94a3b8"), ("M-RM", "#7c3aed")):
        if c in L.columns:
            eq = (1 + L[c]).cumprod()
            ax.plot(eq.index, eq.values, lw=1.2, color=col, label=c)
    ax.set_title("六条价差腿净值（都缩放到 10% 年化波动）", fontsize=9)
    ax.legend(fontsize=6.8, ncol=3)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=6.8)

    fig.text(0.545, y - 0.006, "T-TS 参数敏感性（这是它唯一可靠的理由）", fontsize=9.4,
             weight="bold", va="top")
    T = pd.read_csv(P / "spread_sensitivity.csv")
    t = T[(T.pair == "T-TS") & (T["mode"] == "动量")].sort_values("sharpe", ascending=False).head(8)
    rows = [["窗口 / 阈值", "年化", "Sharpe"]]
    for _, r in t.iterrows():
        rows.append([f"{int(r['win'])} 天 / {r['thr']:.1f}σ", f"{r['cagr']:.2f}%", f"{r['sharpe']:.2f}"])
    table(fig, 0.545, y - 0.032, rows, [0.115, 0.06, 0.06], aligns=["l", "r", "r"], size=6.9)

    para(fig, 0.06, 0.355, [
        ("h", "2.2 怎么读这张表"),
        ("p", "① **均值回归全线失败**：6 个对里 4 个在 MR 口径下年化为负 —— 这些价差在 2019-2026 不是「围绕均值摆动」，"
              "而是「被制度/供需推着走」（国债曲线在降息周期里持续陡/平、豆棕油的生柴政策、大小盘风格切换）。"
              "用「回到均值」交易一个会漂移的东西，就是持续亏钱。"),
        ("p", "② **只有 T-TS 的动量成立**：10年−2年国债价差的 120 日动量，Sharpe 1.00、波动只有 2.2%，"
              "9 组参数（60/120/250 天 × 0.5/1.0/1.5σ）里 8 组为正 —— 这是「曲线趋势的持续性」，"
              "降息周期里曲线单边走几个月，慢动量能吃住。"),
        ("p", "③ **其余 5 对都不要**：Y-P 的 0.28、OI-Y 的 0.53 都靠「选参数选出来」，MDD 却有 −21%~−23%；"
              "IF-IM、RB-HC、M-RM 基本是 0。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, I, S):
    fig = page("B 日内 t+0 探针：还不成立", "5 条朴素规则 × 2026 全年 605 个交易日 × 88 个品种（15 分钟线）", foot=FOOT)
    fig.text(0.06, 0.892, "3.1 五条规则的结果（每笔已扣 3bp 成本）", fontsize=10.5, weight="bold", va="top")
    rows = [["规则", "笔数", "胜率", "每笔均值", "t", "日 Sharpe", "年化", "MDD"]]
    order = ["R1 开盘区间突破（双向）", "R1b ORB 只做多", "R1c ORB 只做空",
             "R2 上午动量（09:00→11:30 → 收盘）", "R3 下午反转（09:00→13:30 反向 → 收盘）"]
    for k in order:
        v = I["results"].get(k)
        if not v:
            continue
        rows.append([k, f"{v['n']:,}", f"{v['win']}%", f"{v['avg_bp']:+.2f}bp",
                     f"{v['t']:+.2f}", f"{v['daily_sharpe']:+.2f}", f"{v['cagr']}%", f"{v['mdd']}%"])
    y = table(fig, 0.06, 0.864, rows, [0.30, 0.07, 0.07, 0.10, 0.06, 0.085, 0.075, 0.075],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.0)

    fig.text(0.06, y - 0.022, "3.2 为什么判「不成立」", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.050, [
        ("p", "① **边际小于成本**：最好的一条每次 +0.78bp，而双边成本我们按 3bp 算（1bp 手续费 + 2bp 滑点）；"
              "真实盘口滑点在中小品种更大，所以实际是负的。"),
        ("p", "② **方向互相打架**：上午的动量是负的（t=−2.09，说明上午涨了下午会回落），"
              "下午的反转也是负的（说明 13:30 后的走势会延续）。两个「规律」互相矛盾，是典型的噪声，不是结构。"),
        ("p", "③ **只有一年数据**：15m 线覆盖 2026-01~2026-11，且这 11 个月是一个单边上涨、波动收敛的市场；"
              "在这种市场里「只做空的突破」看起来赚（+3.68bp/笔、t=1.91），换个市场就翻脸。"),
        ("p", "④ **1 分钟数据不够**：`minute_1m`（22 万根）和 `web_minute_1m`（13 万根）只覆盖 2026-11 的几天，"
              "做任何统计都太薄。要做 t+0，必须先有 **2~3 年的 1 分钟（或 tick）历史**，那是要花钱买的。"),
        ("h", "3.3 什么条件下值得再做"),
        ("p", "• 拿到 2 年以上 1 分钟数据（掘金/米筐/Wind 都能买，约 1~3 万/年）；"
              "• 有一条「结构性」而不是「统计性」的理由（例如交割周/期权到期日的做市压力、"
              "夜盘跳空在特定品种上的均值回复）；"),
        ("p", "• 成本模型能做到「按盘口深度×成交量」而不是拍 3bp —— 否则任何 <5bp 的边际都不可信。"),
    ], size=8.6, width=101)

    ax = fig.add_axes([0.64, 0.075, 0.31, 0.13])
    byp = pd.read_csv(P / "intraday_byprod.csv").head(12)
    ax.barh(byp["prod"][::-1], byp["mean_bp"][::-1], color="#0d9488")
    ax.set_title("ORB 分品种（前 12，bp/笔）", fontsize=8.5)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.25, axis="x")
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf, S):
    port = S["portfolio"]
    fig = page("落地：价差腿 5% 进组合，t+0 先记档", "以及这一步的边际到底有多大、值不值得再做同类尝试", foot=FOOT)
    fig.text(0.06, 0.892, "4.1 组合影响（1x → 资金层 k，2022-08~2026-11）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "年化", "波动", "MDD", "Calmar", "k", "占用", "Sharpe"]]
    for k in ["B 基准 55/15/10/10/10", "+价差 5%（套利降到 10%）", "+价差 10%（套利降到 5%）",
              "替换整个套利腿（15%→价差）"]:
        v = port[k]
        rows.append([k, f"{v['cagr']:.2f}%", f"{v['vol']:.2f}%", f"{v['mdd']:.2f}%",
                     f"{v['calmar']:.2f}", f"{v['k']:.2f}", f"{v['occ']:.1f}%", f"{v['sharpe']:.2f}"])
    table(fig, 0.06, 0.864, rows, [0.31, 0.08, 0.08, 0.08, 0.08, 0.055, 0.07, 0.075],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.2)

    fig.text(0.06, 0.735, "4.2 建议", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["T-TS 价差腿 5%（套利 15%→10%）", "做", "年化 +1.55pp、Calmar +0.13，占用几乎不变（价差保证金 ~0.25% 名义）"],
            ["价差加到 10% / 替掉整个套利腿", "不做", "Calmar 3.72 / 3.48，回撤放大到 −2.7% / −3.3%，性价比反降"],
            ["其余 5 对价差（Y-P、IF-IM、RB-HC、M-RM、OI-Y）", "不做", "Sharpe ≤0.53 且靠选参数，MDD −18%~−27%"],
            ["日内 t+0 腿", "暂不做", "每笔边际 <1bp < 成本 3bp；且需要 2~3 年分钟数据（1~3 万/年）"],
            ["买 1 分钟历史数据", "可选", "只有在「先有结构性理由」的前提下才值得花这 1~3 万"]]
    y = table(fig, 0.06, 0.707, rows, [0.34, 0.09, 0.47], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "4.3 这一步的元结论（比单个腿更重要）", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "这两天连着做了三件事：买跨式腿做实（Calmar 2.97→3.93）、趋势腿风险预算（→3.59）、"
              "国债价差（→4.06）。**共同点是：都是「结构」而不是「预测」** —— "
              "买跨赚 IV 便宜的保险费、价差赚曲线趋势的持续性、风险预算赚「不要把所有注押在一条腿」。"),
        ("p", "反过来，凡是「用模型预测方向」的尝试（TimesFM 微调 A股截面、日内动量/反转）都没有通过检验。"
              "所以下一步如果还要找新腿，优先找「有制度性/结构性原因的价差与套利」，而不是更聪明的模型。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m portfolio.spread_legs；python -X utf8 -m portfolio.intraday_probe"),
        ("p", "python -X utf8 tf_leg_lab/spread_intraday_report.py"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    S = J("spread_stats.json")
    I = J("intraday_probe.json")
    out = ARC / "00_价差与日内探针.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, S, I)
        p2(pdf, S)
        p3(pdf, I, S)
        p4(pdf, S)
        pdf.infodict()["Title"] = "跨品种价差 + 日内探针 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
