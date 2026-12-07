"""中证500 vs 中证1000：逐日 TimesFM 预测 + 同规则增强回测（PDF，2026-12-05）。

读 cs500/out/{bt_summary.json, bt_robust.json, bt_*.csv}
写 报告归档_20261205k_中证500逐日预测/00_中证500逐日预测.pdf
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

O = BASE / "cs500" / "out"
ARC = BASE / "报告归档_20261205k_中证500逐日预测"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "中证500 vs 中证1000：逐日 TimesFM 预测 + 同规则增强｜2026-12-05｜不构成投资建议"

S = json.loads((O / "bt_summary.json").read_text(encoding="utf-8"))
R = json.loads((O / "bt_robust.json").read_text(encoding="utf-8"))
S5, S5b, S10 = S["cq500_ftasl2"], S["cq500_base"], S["cq1000_ftasl2"]


def load(u, m):
    B = pd.read_csv(O / f"bt_{u}_{m}.csv", index_col=0, parse_dates=True)
    return B


def p1(pdf):
    fig = page("中证500：同一套逐日预测，选出来的篮子没有跑赢指数",
               "中证1000 有效、中证500 基本无效 —— 差别不在模型，在「池子」", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"**中证500（市值排名 301~800 的时点代理池）**：逐日打分、月度调仓、缓冲带 80%、前 35%、"
              f"流通市值配平，2024-07~2026-12 多头年化 **{S5['long_only']['cagr']:.2f}%**，"
              f"指数 000905 **{S5['bench']['cagr']:.2f}%**，复刻篮子 **{S5['replica']['cagr']:.2f}%** → "
              f"**纯选股 alpha {S5['alpha_rep_ann']:+.2f}%/年（IR {S5['alpha_rep_ir']:+.2f}），"
              f"相对指数 {S5['excess_ann']:+.2f}%/年** —— 就是「没有 alpha」。"),
        ("p", f"**中证1000（官方时点成分、同一套规则）**：多头 {S10['long_only']['cagr']:.2f}%，"
              f"指数 000852 {S10['bench']['cagr']:.2f}%，复刻 {S10['replica']['cagr']:.2f}% → "
              f"**alpha {S10['alpha_rep_ann']:+.2f}%/年（IR {S10['alpha_rep_ir']:+.2f}），相对指数 "
              f"{S10['excess_ann']:+.2f}%**。零样本（不微调）在 500 上是 **{S5b['alpha_rep_ann']:+.2f}%**，"
              f"说明微调确实起了作用（−1.67% → +0.82%），但还不够。"),
        ("p", "**最关键的一条**（第 4 页会展开）：两个池子的 alpha **几乎全部来自 2026 年**。"
              "2024 下半年、2025 全年都是负的（500：−3.2%/−0.6%；1000：−0.3%/−1.8%），"
              "2026 年才转正（+5.4%/+7.0%）。所以这不是「500 不行、1000 行」，"
              "而是「**这两年模型只在 2026 有 alpha**」，只是 1000 的幅度更大。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.570, "核心对照（同规则、同窗口、同成本）", fontsize=10.5, weight="bold", va="top")
    rows = [["指标", "中证500（ftasl2）", "中证500（零样本）", "中证1000（ftasl2）"],
            ["多头年化", f"{S5['long_only']['cagr']:.2f}%", f"{S5b['long_only']['cagr']:.2f}%",
             f"{S10['long_only']['cagr']:.2f}%"],
            ["指数年化", f"{S5['bench']['cagr']:.2f}%（000905）", f"{S5b['bench']['cagr']:.2f}%",
             f"{S10['bench']['cagr']:.2f}%（000852）"],
            ["复刻篮子年化", f"{S5['replica']['cagr']:.2f}%", f"{S5b['replica']['cagr']:.2f}%",
             f"{S10['replica']['cagr']:.2f}%"],
            ["**纯选股 alpha**", f"{S5['alpha_rep_ann']:+.2f}%（IR {S5['alpha_rep_ir']:+.2f}）",
             f"{S5b['alpha_rep_ann']:+.2f}%（IR {S5b['alpha_rep_ir']:+.2f}）",
             f"{S10['alpha_rep_ann']:+.2f}%（IR {S10['alpha_rep_ir']:+.2f}）"],
            ["相对指数超额", f"{S5['excess_ann']:+.2f}%（IR {S5['ir']:+.2f}）",
             f"{S5b['excess_ann']:+.2f}%（IR {S5b['ir']:+.2f}）",
             f"{S10['excess_ann']:+.2f}%（IR {S10['ir']:+.2f}）"],
            ["IC(5日) / t", f"{S5['ics']['ic5']['mean']:.4f} / {S5['ics']['ic5']['t']:.1f}",
             f"{S5b['ics']['ic5']['mean']:.4f} / {S5b['ics']['ic5']['t']:.1f}",
             f"{S10['ics']['ic5']['mean']:.4f} / {S10['ics']['ic5']['t']:.1f}"],
            ["IC(20日) / t", f"{S5['ics']['ic20']['mean']:.4f} / {S5['ics']['ic20']['t']:.1f}",
             f"{S5b['ics']['ic20']['mean']:.4f} / {S5b['ics']['ic20']['t']:.1f}",
             f"{S10['ics']['ic20']['mean']:.4f} / {S10['ics']['ic20']['t']:.1f}"],
            ["空股指后的年化 / MDD", f"{S5['hedged']['cagr']:.2f}% / {S5['hedged']['mdd']:.2f}%",
             f"{S5b['hedged']['cagr']:.2f}% / {S5b['hedged']['mdd']:.2f}%",
             f"{S10['hedged']['cagr']:.2f}% / {S10['hedged']['mdd']:.2f}%"]]
    table(fig, 0.06, 0.542, rows, [0.24, 0.225, 0.225, 0.225],
          aligns=["l", "r", "r", "r"], size=7.2)
    fig.text(0.06, 0.215, "口径：2024-07-31~2026-12-04（569 个交易日）；月度调仓、缓冲带 80%、前 35%、"
                          "流通市值配平、单边 12bp；500 空 IC、1000 空 IM（β 中性、手数取整）。"
                          "「纯选股 alpha」= 多头 − 同池同权重复刻篮子，剔除指数涨跌后的真实选股能力。",
             fontsize=7.8, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("怎么做：数据、股票池、逐日预测", "先把「中证500 的成分」造出来 —— 官方权重拿不到，用市值排名代理", foot=FOOT)
    rows = [["环节", "做法", "说明"],
            ["股票池（500）", "每月底按流通市值排名取第 301~800 名（500 只）",
             "中证500 编制本来就是「剔除沪深300 后按市值/流动性选 500 只」；53 个月共 1,278 个代码，无未来信息"],
            ["股票池（1000）", "官方时点成分 rebal.parquet（2,449 个代码，月度）", "两者唯一的口径差异"],
            ["预测", "TimesFM 3.0 微调版（ftasl2：5,129 只 × 2000-2026、LoRA r16、lr 3e-4）",
             "**每个交易日** 出一次（ctx 256 / h 32），中证500 平均 500 只/天、共 579 个决策日、28.9 万窗"],
            ["分数", "slope = p5 − last（预测点位斜率，主口径）；score = slope/(σ20·√5)（对照）",
             "用户要求的「按预测点位斜率排序」= slope"],
            ["交易规则", "月度调仓（用不晚于调仓日的最近一次逐日预测）；池内取前 35%；**缓冲带 80%**；"
                        "流通市值权重配平；单边 12bp", "与中证1000 之前那份完全一致"],
            ["对冲", "500 空 IC、1000 空 IM；β 用过去 80 日估，手数取整", "δ=0 口径"],
            ["算力", "优云 4090：500（base+ftasl2）589s×2 + 1000（ftasl2）1,174s ≈ 39 分钟 ≈ **1.5 元**",
             "推理 1.0~2.0 s/决策日"]]
    y = table(fig, 0.06, 0.878, rows, [0.13, 0.42, 0.40], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "为什么用「市值代理池」而不是官方成分", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① Tushare 的 `index_weight`（历史成分与权重）**当前 token 无权限**，免费源也拿不到 2024-2026 的逐月成分；"),
        ("p", "② 我们**有**全市场 5,192 只的流通市值（2000-2026）与含退市股的价格（5,928 只），"
              "用「当时」的市值排名构造池子是**没有未来信息**的；"),
        ("p", "③ 代理池的偏差方向是「更接近沪深300 边界」—— 它会**削弱**小盘因子，"
              "所以中证500 的结论如果偏悲观，真实 500 成分可能略好一点，但不会改变量级（alpha 0~1.4%）；"),
        ("p", "④ 中证1000 用的是官方时点成分，所以 500 vs 1000 的对比里，1000 那边更干净 —— "
              "这一点在解读时要打折（即：500 若用官方成分，可能追回一点，但 IC 与 IR 的差距不是池子误差能补上的）。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("IC：500 的预测也不算差，但「转成钱」的效率低",
               "IC 衡量排序能力，IR 衡量能不能赚钱 —— 两者中间隔着一个「池子宽度 × 权重结构」", foot=FOOT)
    B5, B10 = load("cq500", "ftasl2"), load("cq1000", "ftasl2")
    ax = fig.add_axes([0.09, 0.560, 0.42, 0.25])
    for B, col, lb in ((B5, "#0d9488", "中证500"), (B10, "#1d4ed8", "中证1000")):
        eq = (1 + B["alpha_rep"]).cumprod()
        ax.plot(eq.index, eq.values, lw=1.5, color=col, label=f"{lb} 选股 alpha（vs 复刻篮子）")
    ax.axhline(1.0, color="#333", lw=0.8, ls="--")
    ax.set_title("累计选股 alpha（1.00 = 不赚不亏）", fontsize=9.5)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=6.8)

    ax2 = fig.add_axes([0.57, 0.560, 0.36, 0.25])
    yrs = [2024, 2025, 2026]
    v5 = [(1 + B5["alpha_rep"])[B5.index.year == y].prod() - 1 for y in yrs]
    v10 = [(1 + B10["alpha_rep"])[B10.index.year == y].prod() - 1 for y in yrs]
    x = np.arange(3)
    ax2.bar(x - 0.19, [v * 100 for v in v5], width=0.36, color="#0d9488", label="中证500")
    ax2.bar(x + 0.19, [v * 100 for v in v10], width=0.36, color="#1d4ed8", label="中证1000")
    ax2.axhline(0, color="#333", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["2024(下半年)", "2025", "2026"], fontsize=7)
    ax2.set_title("逐年选股 alpha（%）", fontsize=9.5)
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25, axis="y")
    ax2.tick_params(labelsize=7)

    fig.text(0.06, 0.500, "3.1 数字对照", fontsize=10.5, weight="bold", va="top")
    rows = [["", "中证500", "中证1000", "差"],
            ["IC(5 日)", f"{S5['ics']['ic5']['mean']:.4f}（t={S5['ics']['ic5']['t']:.1f}）",
             f"{S10['ics']['ic5']['mean']:.4f}（t={S10['ics']['ic5']['t']:.1f}）",
             f"{S10['ics']['ic5']['mean'] - S5['ics']['ic5']['mean']:+.4f}"],
            ["IC(20 日)", f"{S5['ics']['ic20']['mean']:.4f}（t={S5['ics']['ic20']['t']:.1f}）",
             f"{S10['ics']['ic20']['mean']:.4f}（t={S10['ics']['ic20']['t']:.1f}）",
             f"{S10['ics']['ic20']['mean'] - S5['ics']['ic20']['mean']:+.4f}"],
            ["纯选股 alpha（年化）", f"{S5['alpha_rep_ann']:+.2f}%", f"{S10['alpha_rep_ann']:+.2f}%",
             f"{S10['alpha_rep_ann'] - S5['alpha_rep_ann']:+.2f}pp"],
            ["信息比 IR", f"{S5['alpha_rep_ir']:+.2f}", f"{S10['alpha_rep_ir']:+.2f}",
             f"{S10['alpha_rep_ir'] - S5['alpha_rep_ir']:+.2f}"],
            ["IC→IR 的换算效率", f"{S5['alpha_rep_ir'] / S5['ics']['ic5']['mean']:.1f}",
             f"{S10['alpha_rep_ir'] / S10['ics']['ic5']['mean']:.1f}", "1000 高 ~40%"]]
    y = table(fig, 0.06, 0.472, rows, [0.22, 0.22, 0.22, 0.14], aligns=["l", "r", "r", "r"], size=7.2)

    para(fig, 0.06, y - 0.016, [
        ("p", f"① **IC 差不多**：500 的 IC(5日) 0.0475 与 1000 的 0.0556 是一个量级（都显著），"
              f"所以「模型在 500 上预测更差」不成立。"),
        ("p", f"② **差别在「宽度 × 权重」**：中证500 的市值权重更集中（大票占比重），"
              f"IC 高一点点也换不来钱；中证1000 权重更均匀，同样的 IC 能撑起更高的 IR。"),
        ("p", f"③ **alpha 全在 2026**：两个池子 2024 下半年、2025 全年都是负的，2026 才转正 —— "
              f"这说明「这两年」的 alpha 很可能是一次 regime（2026 年小盘/成长的排序特别适合这套打分），"
              f"而不是模型本身稳定有效。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("稳健性：换口径、换选股比例，结论会不会变",
               "两个池子 × 两种打分 × 三种选股比例 = 12 组，看 alpha / IR 的分布", foot=FOOT)
    rows = [["池子 / 打分 / 前 N%", "多头年化", "复刻篮子", "alpha", "IR", "相对指数"]]
    order = ["cq500|slope|top20", "cq500|slope|top35", "cq500|slope|top50",
             "cq500|score|top20", "cq500|score|top35", "cq500|score|top50",
             "cq1000|slope|top20", "cq1000|slope|top35", "cq1000|slope|top50",
             "cq1000|score|top20", "cq1000|score|top35", "cq1000|score|top50"]
    for k in order:
        v = R[k]
        u, rc, top = k.split("|")
        rows.append([f"{'中证500' if u == 'cq500' else '中证1000'} / {rc} / {top[3:]}%",
                     f"{v['long']:.2f}%", f"{v['rep']:.2f}%", f"{v['alpha']:+.2f}%",
                     f"{v['ir']:+.2f}", f"{v['ex']:+.2f}%"])
    y = table(fig, 0.06, 0.876, rows, [0.28, 0.12, 0.12, 0.10, 0.08, 0.11],
              aligns=["l", "r", "r", "r", "r", "r"], size=6.9)

    fig.text(0.06, y - 0.020, "怎么读", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① **中证500：12 组里只有 4 组 alpha 为正**（slope/top35 +0.82%、slope/top50 +0.98%、"
              "score/top35 +0.99%、score/top50 +1.35%），IR 最高 0.32；相对指数最好 +0.18%（几乎为零）。"
              "**这属于「噪声里的正数」，不能当成可交易的 alpha。**"),
        ("p", "② **中证1000：12 组里 12 组都是正的**（最低 +2.14%），最好 score/top50 = +3.29%（IR 0.93）。"
              "而且「选更多」（top50）比「选更少」（top20）更好 —— 与「IC 不高时靠宽度取胜」的常识一致。"),
        ("p", "③ 两个池子都表现出「score 比 slope 稳」（风险调整后的分数在组合层面更好用），"
              "与之前中证1000 那份报告（slope 的 IC 高、score 的残差 IC 高）是不同的角度，"
              "落地时以 **score 为准**更合适。"),
        ("p", "④ 成本口径：单边 12bp，月度换仓、缓冲带 80% 把年换手压到 300% 以内；"
              "若换成周度换仓，成本翻 4 倍，500 那点 alpha 会直接转负。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("结论：中证500 先不做；中证1000 保留，但要盯 2026 的 alpha 能不能续",
               "把这轮结果放回组合里看：值多少 Calmar", foot=FOOT)
    fig.text(0.06, 0.892, "5.1 三句话", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.865, [
        ("p", f"① **中证500 不值得做**：同一套逐日预测 + 同规则，纯选股 alpha {S5['alpha_rep_ann']:+.2f}%/年"
              f"（IR {S5['alpha_rep_ir']:+.2f}），相对指数 {S5['excess_ann']:+.2f}%；"
              f"最好的参数组合也只有 +1.35%（IR 0.32）。**这在扣完成本后就是 0。**"),
        ("p", f"② **中证1000 的 alpha 是真的，但只有 2026 有**：全窗口 {S10['alpha_rep_ann']:+.2f}%/年（IR {S10['alpha_rep_ir']:+.2f}），"
              f"可是 2024 下半年 −0.25%、2025 −1.82%、2026 +7.02%。"
              f"**如果 2027 年回到 2024-2025 的样子，这条腿就没有 alpha。**"),
        ("p", f"③ **对冲成本是另一道坎**：中证500 空 IC 后年化 {S5['hedged']['cagr']:.2f}%（MDD {S5['hedged']['mdd']:.2f}%），"
              f"中证1000 空 IM 后 {S10['hedged']['cagr']:.2f}%（MDD {S10['hedged']['mdd']:.2f}%）—— "
              f"两者都远低于「多头 + 复刻」的组合，说明这两年**基差帮了倒忙**。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.640, "5.2 建议", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["把 cs 腿扩到中证500", "不做", "alpha 0~1.4%/年、IR ≤0.32，扣成本后为 0"],
            ["中证1000 cs 腿的选股比例", "从 top35 改 top50、打分用 score", "12 组里最好（+3.29%、IR 0.93）；宽度 > 集中"],
            ["中证1000 cs 腿的权重", "保持 10%", "它已占组合 31.7% 风险，再加就破 45% 上限"],
            ["2027 年复跑同样的逐日流程", "做（已写进清单）", "验证 2026 的 alpha 是不是运气"],
            ["继续追「更多指数」（沪深300）", "不做", "500 已经证明：池子越大/越主流，alpha 越薄"]]
    y = table(fig, 0.06, 0.612, rows, [0.28, 0.20, 0.44], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "5.3 这轮花了多少", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "优云 4090 共开机约 45 分钟（中证500 两个模型 20 分钟、中证1000 一个模型 20 分钟、"
              "起停与传输 5 分钟）≈ **1.6 元**；本地回测与报告生成约 10 分钟，0 元。"),
        ("p", "产出：`cs500/out/as_preds_{base,ftasl2}_cq500.parquet`（28.9 万行）、"
              "`cs1000/out/as_preds_ftasl2_cq1000.parquet`（57.9 万行）、回测日频 `bt_*.csv`、汇总 `bt_summary.json`。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m cs500.universe          # 造 500 的时点代理池"),
        ("p", "python3 -m cs500.as_fc_daily --universe cq500 --models base,ftasl2 --outdir cs500/out   # 云端"),
        ("p", "python -X utf8 -m cs500.backtest_cs      # 回测（500 / 1000 同规则）"),
        ("p", "python -X utf8 tf_leg_lab/cs500_report.py  # 出这份 PDF"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_中证500逐日预测.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "中证500 逐日预测 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
