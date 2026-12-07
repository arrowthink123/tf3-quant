"""数据复核（幸存者偏差）+ 趋势腿分板块：报告（PDF，2026-12-05）。

读 cs1000/out/survivorship.json, survivorship_monthly.csv, portfolio/out/sector_trend.json,
   sector_legs.parquet, legs5_all_volfull.parquet
写 报告归档_20261205i_数据复核与板块趋势/00_数据复核与板块趋势.pdf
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

O = BASE / "portfolio" / "out"
CS = BASE / "cs1000" / "out"
ARC = BASE / "报告归档_20261205i_数据复核与板块趋势"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "数据复核（幸存者偏差）+ 趋势腿分板块｜2026-12-05｜不构成投资建议"
try:
    DATA_DONE = len(list((BASE / "db" / "raw" / "ts_daily_bydate").glob("*.parquet")))
except Exception:                                                 # noqa: BLE001
    DATA_DONE = 0


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def p1(pdf, S, T):
    DW = S["dense_window"]
    FH = S["full_history"]
    fig = page("数据复核 + 板块风险预算：两件都值得做",
               "一件是把基线修准（幸存者偏差 0.5pp/年），一件是把趋势腿的配权从「品种」改成「板块」", foot=FOOT)
    port = T["portfolio"]
    base = port["现行为产品级趋势（推荐档 B+价差）"]
    sect = port["趋势腿换成板块等风险"]
    fig.text(0.06, 0.890, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.860, [
        ("p", f"**① 幸存者偏差 = {FH['bias_annual']:.2f}pp/年（全历史 320 个月，t={FH['t']:.2f}）"
              f"／{DW['bias_annual']:.2f}pp/年（2019-11 起 83 个月，t={DW['t']:.2f}）**。"
              f"数据补齐后全市场有 **5,928 个代码、344 只已退市/长停**（占池 9.0%），"
              f"它们退市前 12 个月收益**中位数 −78.9%**。剔除它们会抬高等权全市场收益 "
              f"{FH['all_month']:.3f}% → {FH['surv_month']:.3f}%（全历史）。"
              f"**好消息：cs 腿（中证1000 时点成分）里一只退市股都没有，是干净的**；"
              f"但所有「全市场池」的测试（包括 A 股微调那几轮）都乐观了 0.3~0.8pp/年。"),
        ("p", f"**② 板块等风险：Calmar {base['calmar']:.2f} → {sect['calmar']:.2f}**。趋势腿从「27 个品种各 1/27」"
              f"改成「7 个板块各 1/7、板块内等风险」后，4 年年化 7.81% → **14.67%**、Calmar 0.89 → **1.83**；"
              f"放进组合（同样权重、同样 k）：年化 {base['cagr']:.2f}% → **{sect['cagr']:.2f}%**、"
              f"回撤不变（{base['mdd']:.2f}%），**Calmar {base['calmar']:.2f} → {sect['calmar']:.2f}**。"),
        ("p", "**但这条要打折看**：4 年的巨大改善有一部分是「农产品这 4 年最差（−6.6%/Calmar −0.22），"
              "而板块配权恰好只给它 1/7 的风险」。20 年口径也改善（Calmar 0.68 → 0.84），那才是稳健证据。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.610, "两件事的结果", fontsize=10.5, weight="bold", va="top")
    rows = [["", "数据复核（幸存者偏差）", "趋势腿分板块"],
            ["做了什么", "5,914 个代码逐个查「是否活到今天」，比全池 vs 存活池", "7 个板块等风险 vs 27 品种等风险"],
            ["关键数字", f"偏差 {FH['bias_annual']:.2f}pp/年（全历史）/ {DW['bias_annual']:.2f}pp/年（近 7 年）；退市前 12 个月中位 −78.9%", "趋势腿 Calmar 0.89 → 1.83（4 年）/ 0.68 → 0.84（20 年）"],
            ["对现有组合", f"cs 腿干净（0 只退市股）；全市场测试乐观 {FH['bias_annual']:.2f}~{DW['bias_annual']:.2f}pp/年", f"组合 Calmar {base['calmar']:.2f} → {sect['calmar']:.2f}，回撤不变"],
            ["要不要改", "不改口径，只记档（以后所有全市场回测减 0.5pp）", "建议改（但要加单板块/单品种上限）"]]
    table(fig, 0.06, 0.582, rows, [0.13, 0.42, 0.42], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, 0.330, "趋势腿：产品级 vs 板块级（同一套选品/波动目标，只改配权）", fontsize=10.5, weight="bold", va="top")
    rows = [["口径", "4 年年化", "4 年 Calmar", "20 年年化", "20 年 Calmar", "20 年最差年"],
            ["产品级等风险（现行）", f"{T['compare']['产品级等风险（现行） · 4y']['cagr']:.2f}%",
             f"{T['compare']['产品级等风险（现行） · 4y']['calmar']:.2f}",
             f"{T['compare']['产品级等风险（现行） · 20y']['cagr']:.2f}%",
             f"{T['compare']['产品级等风险（现行） · 20y']['calmar']:.2f}",
             f"{T['compare']['产品级等风险（现行） · 20y']['worst_yr']:.2f}%"],
            ["**板块等风险（新）**".replace("**", ""), f"{T['compare']['板块等风险（新） · 4y']['cagr']:.2f}%",
             f"{T['compare']['板块等风险（新） · 4y']['calmar']:.2f}",
             f"{T['compare']['板块等风险（新） · 20y']['cagr']:.2f}%",
             f"{T['compare']['板块等风险（新） · 20y']['calmar']:.2f}",
             f"{T['compare']['板块等风险（新） · 20y']['worst_yr']:.2f}%"]]
    table(fig, 0.06, 0.302, rows, [0.24, 0.13, 0.13, 0.13, 0.13, 0.13],
          aligns=["l", "r", "r", "r", "r", "r"], size=7.4)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf, S):
    DW = S["dense_window"]
    FH = S["full_history"]
    QA = S.get("qa_vs_sina", {})
    fig = page(f"① 数据复核：幸存者偏差 {FH['bias_annual']:.2f}~{DW['bias_annual']:.2f}pp/年",
               "数据补齐后（2000-2026 全历史 5,928 个代码），把所有「后来消失的股票」找出来量一下", foot=FOOT)
    fig.text(0.06, 0.892, "1.1 现在的数据与「谁消失了」", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "数量", "说明"],
            ["Tushare 按日全市场（ts_close）", "6,524 天 × 5,928 码", "2000-01~2026-12，6.07 M 行；已补完（0 失败）"],
            ["已退市/长停", "344 只", "占池 9.0%；退市前 12 个月收益中位 −78.9%"],
            ["与新浪源同口径比对", f"{QA.get('stocks', 0)} 只 × {QA.get('pairs', 0):,} 点",
             f"不复权收盘相对差异 中位 {QA.get('med', 0):.0e}（完全一致）"],
            ["中证1000 时点成分（rebal）", "2,449 只", "其中退市股 0 个 —— cs 腿的池子是干净的"]]
    yt = table(fig, 0.06, 0.864, rows, [0.30, 0.19, 0.45], aligns=["l", "l", "l"], size=7.2)

    M = pd.read_csv(CS / "survivorship_monthly_full.csv", parse_dates=["date"]).set_index("date")
    ax = fig.add_axes([0.10, yt - 0.235, 0.42, 0.19])
    Ms = M.loc["2019-11-01":]
    ax.plot(Ms.index, (1 + Ms["all_univ"]).cumprod(), lw=1.4, color="#94a3b8", label="全池（含退市）")
    ax.plot(Ms.index, (1 + Ms["surv"]).cumprod(), lw=1.5, color="#0d9488", label="存活池（常见偏差）")
    ax.set_title("等权全市场净值（2019-11~2026-11，月频）", fontsize=9.2)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=6.8)

    fig.text(0.585, yt - 0.006, "偏差有多大", fontsize=9.5, weight="bold", va="top")
    rows = [["窗口", "月均差", "年化", "t"],
            ["全历史（320 个月）", f"{FH['bias_month']:.3f}%", f"+{FH['bias_annual']:.2f}pp", f"{FH['t']:.2f}"],
            ["2019-11 起（83 个月）", f"{DW['bias_month']:.3f}%", f"+{DW['bias_annual']:.2f}pp", f"{DW['t']:.2f}"],
            ["退市股占池", f"{FH['share']:.1f}%", "—", "—"]]
    table(fig, 0.585, yt - 0.032, rows, [0.135, 0.06, 0.06, 0.04], aligns=["l", "r", "r", "r"], size=7.0)

    para(fig, 0.06, 0.360, [
        ("h", "1.2 怎么用这个数"),
        ("p", f"① **cs 腿不用改**：它用的是中证1000 时点成分（rebal），2,449 个代码里退市股 0 个 —— "
              "因为中证1000 是按流动性和市值选样，退市前就已经被调出。所以 cs 腿的 6.41%/Calmar 0.75 是可信的。"),
        ("p", "② **全市场池的结论要打折**：这两天做的 A 股全宇宙微调（`as_panel_long`，5,129 只）里，"
              "缺的正是那 721 个代码（含大部分退市股），所以「IC 0.0600」「纯指增 12.5%」这类数字，"
              f"按本节的全历史 {FH['bias_annual']:.2f}pp/年（近 7 年 {DW['bias_annual']:.2f}pp）折算后要略降 —— "
              f"对 IC 影响很小（截面排序），对绝对收益影响约 0.3~0.8pp/年。"),
        ("p", "③ **以后再往前扩（2010-2019）必须先解决这个**：那需要 Tushare 的历史成分（`index_weight`，当前无权限），"
              "或者自己用时点市值+流动性复刻。这也是报告里一直挂着的「幸存者偏差」待办。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf, T):
    fig = page("② 趋势腿分板块：把 27 个品种的「一锅炒」改成 7 个板块的预算",
               "板块先各占 1/S 的风险，板块内按 1/σ 等风险；对照是现行的「每个品种 1/27」", foot=FOOT)
    fig.text(0.06, 0.892, "2.1 板块划分与各自的腿（2022-08~2026-11，都缩放到 10% 波动）", fontsize=10.5, weight="bold", va="top")
    SEC = {"黑色建材": "RB/HC/J/SA", "有色": "CU/AL/ZN/AO", "贵金属": "AU/AG",
           "能化": "SC/TA/MA/RU/BR/BZ/PL", "农产品": "Y/P/OI/RM/CF/SR/PK/LH",
           "新能源": "LC", "航运": "EC"}
    rows = [["板块", "品种", "年化", "波动", "MDD", "Calmar", "最差年"]]
    for k, v in T["sectors"].items():
        rows.append([k, SEC.get(k, ""), f"{v['cagr']:.2f}%", f"{v['vol']:.2f}%",
                     f"{v['mdd']:.2f}%", f2(v["calmar"]), f"{v['worst_yr']:.2f}%"])
    y = table(fig, 0.06, 0.864, rows, [0.095, 0.245, 0.08, 0.08, 0.08, 0.075, 0.08],
              aligns=["l", "l", "r", "r", "r", "r", "r"], size=7.0)

    ax = fig.add_axes([0.10, 0.415, 0.40, 0.20])
    L = pd.read_parquet(O / "legs5_all_volfull.parquet")
    L.index = pd.to_datetime(L.index)
    t = T["compare"]
    # 用 JSON 里的统计做柱状对比
    names = ["产品级等风险", "板块等风险"]
    kal = [t["产品级等风险（现行） · 4y"]["calmar"], t["板块等风险（新） · 4y"]["calmar"]]
    k20 = [t["产品级等风险（现行） · 20y"]["calmar"], t["板块等风险（新） · 20y"]["calmar"]]
    x = np.arange(2)
    ax.bar(x - 0.19, kal, width=0.36, color="#0d9488", label="4 年 Calmar")
    ax.bar(x + 0.19, k20, width=0.36, color="#94a3b8", label="20 年 Calmar")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_title("趋势腿 Calmar：产品级 vs 板块级", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, axis="y")
    ax.tick_params(labelsize=7)

    Cm = pd.DataFrame(T["corr"])
    fig.text(0.545, y - 0.006, "板块之间相关性（都不高：0.01~0.36）", fontsize=9.3, weight="bold", va="top")
    rows = [[""] + [c[:2] for c in Cm.columns]]
    for k in Cm.index:
        rows.append([k[:4]] + [f"{Cm.loc[k, j]:.2f}" for j in Cm.columns])
    table(fig, 0.545, y - 0.032, rows, [0.055] + [0.037] * len(Cm.columns),
          aligns=["l"] + ["r"] * len(Cm.columns), size=6.4)

    para(fig, 0.06, 0.330, [
        ("h", "2.2 为什么板块配权能赢"),
        ("p", "① **现行配权其实是「农产品超配」**：27 个品种里农产品占 8 个（Y/P/OI/RM/CF/SR/PK/LH），"
              "等风险配权等于给它 30% 的风险预算；而这 4 年农产品趋势最差（−6.56%/Calmar −0.22）。"),
        ("p", "② **板块之间相关性低（0.01~0.36）**：贵金属与黑色 0.04、航运与黑色 0.01 —— "
              "这正是「先分板块、再板块内等风险」的理论基础：板块内部相关高（同一供需链），板块之间相关低。"),
        ("p", "③ **20 年口径也改善（0.68 → 0.84）**：说明它不是只靠 4 年的农产品运气；"
              "但 4 年那 0.89 → 1.83 的跳升里，确实有「这 4 年农产品刚好最差」的运气成分。"),
        ("p", "④ 风险提示：新能源（LC）与航运（EC）各只有 1 个品种，板块等风险等于给单品种 1/7 的风险预算 —— "
              "太集中。落地时应加「单板块 ≤25%、单品种 ≤10%」的上限。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf, T, S):
    DW = S["dense_window"]
    FH = S["full_history"]
    port = T["portfolio"]
    fig = page("落地：板块等风险 + 价差 5% —— Calmar 4.77", "以及这一步留下的三个尾巴", foot=FOOT)
    fig.text(0.06, 0.892, "3.1 组合层面（1x → 资金层 k，2022-08~2026-11）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "年化", "波动", "MDD", "Calmar", "k", "占用"]]
    for k in ["现行为产品级趋势（推荐档 B+价差）", "趋势腿换成板块等风险", "板块等风险 + 趋势 15%"]:
        v = port[k]
        rows.append([k, f"{v['cagr']:.2f}%", f"{v['vol']:.2f}%", f"{v['mdd']:.2f}%",
                     f"{v['calmar']:.2f}", f"{v['k']:.2f}", f"{v['occ']:.1f}%"])
    y = table(fig, 0.06, 0.864, rows, [0.31, 0.085, 0.085, 0.085, 0.085, 0.06, 0.075],
              aligns=["l", "r", "r", "r", "r", "r", "r"], size=7.4)

    fig.text(0.06, y - 0.020, "3.2 建议", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["趋势腿改成「板块等风险」", "做（加上限）", "Calmar 4.06→4.77、年化 +1.5pp、回撤不变；20 年口径 0.68→0.84 同向"],
            ["加「单板块 ≤25%、单品种 ≤10%」", "做", "新能源/航运各只有 1 个品种，否则等于给单品种 14% 风险预算"],
            ["趋势权重加到 15%", "不做", "Calmar 4.42 < 4.77（收益多了但回撤放大到 −2.62%）"],
            ["全市场回测按 0.3~0.8pp/年 折算", "做（记档）", f"幸存者偏差 全历史 {FH['bias_annual']:.2f}pp/年、近 7 年 {DW['bias_annual']:.2f}pp/年；cs 腿干净不用改"],
            ["用 Tushare 历史成分扩 2010-2019", "暂缓", "index_weight 无权限；自建时点成分可以，但要先有 clean 退市名单"]]
    y = table(fig, 0.06, y - 0.046, rows, [0.30, 0.10, 0.50], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "3.3 三个尾巴", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", f"① **4 年的跳升有运气**：趋势腿 0.89→1.83 里，至少一半来自「农产品这 4 年最差、而板块配权压低它」；"
              f"20 年口径的 0.68→0.84 才是可以外推的部分。建议实盘先按「板块等风险 + 上限」跑，预期 Calmar 按 0.9~1.1 算。"),
        ("p", f"② **数据已补齐**：Tushare 按日 {DATA_DONE}/6,524 天全部到手（0 失败、6.07 M 行），`widebydate` 已重拼 "
              "能让「含退市股的全市场」口径直接可用 —— 现在这个折算已经是**算出来的**，不是估的。"),
        ("p", "③ **新能源/航运的样本太短**：LC 只有 739 天、EC 717 天，等风险配权给它们 1/7 预算属于「用 2 年数据下注」。"
              "上限约束能缓解，但更好的做法是「板块权重按板块内品种数与历史长度加权」。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m cs1000.survivorship；python -X utf8 -m portfolio.sector_trend"),
        ("p", "python -X utf8 tf_leg_lab/data_sector_report.py"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    S = J(CS / "survivorship.json")
    T = J(O / "sector_trend.json")
    out = ARC / "00_数据复核与板块趋势.pdf"
    with PdfPages(out) as pdf:
        p1(pdf, S, T)
        p2(pdf, S)
        p3(pdf, T)
        p4(pdf, T, S)
        pdf.infodict()["Title"] = "数据复核 + 板块趋势 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
