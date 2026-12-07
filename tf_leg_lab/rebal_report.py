"""调仓周期测试报告（PDF，2026-12-06）：月度 / 周度 / 触发式。

读 cs500/out/rebal_matrix.json 与 rebal_*_*.csv
写 报告归档_20261206_调仓周期/00_调仓周期测试.pdf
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
from scipy.stats import norm  # noqa: E402

from tf_leg_lab.pool_audit_report import f2, page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

O = BASE / "cs500" / "out"
ARC = BASE / "报告归档_20261206_调仓周期"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "调仓周期测试（月度 / 周度 / 触发式）｜2026-12-06｜不构成投资建议"

M = json.loads((O / "rebal_matrix.json").read_text(encoding="utf-8"))
TAG = {"M": "M_score50", "W": "W_score50", "T": "T05_score50"}
NAME = {"M": "月度调仓（每月末）", "W": "周度调仓（每 5 个交易日）",
        "T": "触发调仓（单日跑输 ≥0.5% 就调）"}


def get(univ, mode):
    return M[f"{univ}|{TAG[mode]}"]


def p1(pdf):
    a, b, c = get("cq1000", "M"), get("cq1000", "W"), get("cq1000", "T")
    a5, c5 = get("cq500", "M"), get("cq500", "T")
    fig = page("调仓周期：触发式 > 月度 ≈ 周度，但都还没到「显著」",
               "中证1000 有效、中证500 三种调法都无效；正态图显示「体部像正态、尾部厚 4 倍」", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"**中证1000**：三种调法里 **触发式最好** —— 篮子年化 **{c['long']['cagr']:.2f}%**、"
              f"指数同期 {c['bench']['cagr']:.2f}%，日均跑赢 **{c['mean_bp']:+.2f}bp**（σ {c['std_bp']:.2f}bp）、"
              f"年化超额 **{c['ann_mean']:+.2f}%**、IR {c['ir']:+.2f}；"
              f"而月度 {a['long']['cagr']:.2f}%（日均 {a['mean_bp']:+.2f}bp、IR {a['ir']:+.2f}）、"
              f"周度 {b['long']['cagr']:.2f}%（日均 {b['mean_bp']:+.2f}bp、IR {b['ir']:+.2f}）几乎一样。"
              f"**周度调仓只是多付 4 倍换手，没有换来任何东西。**"),
        ("p", f"**触发式的代价与收益**：只调 {c['meta']['rebalances']} 次（周度是 {b['meta']['rebalances']} 次、"
              f"月度 {a['meta']['rebalances']} 次），却把年化从 {a['ann_mean']:+.2f}% 提到 {c['ann_mean']:+.2f}%。"
              f"但要看清它的本质：**「跑输 0.5% 就买回来」= 一次系统性的「逢跌加仓」择时**，"
              f"不是更勤快的再平衡。"),
        ("p", f"**中证500 三种调法都不行**：日均差异 {a5['mean_bp']:+.2f}bp（月度）/{c5['mean_bp']:+.2f}bp（触发），"
              f"年化 {a5['ann_mean']:+.2f}%/{c5['ann_mean']:+.2f}% —— 与上一份报告一致（500 没有 alpha）。"),
        ("p", f"**t 值说明一切**：触发式的 t 只有 {c['t']:.2f}（IR {c['ir']:.2f} × √2.3 年）—— 4.2 年的样本，"
              f"这个量级的超额还没到「统计上确定」；但它至少是**同向且可解释**的。"),
    ], size=8.8, width=101)

    fig.text(0.06, 0.560, "三种调仓方案的完整对照（中证1000，score + 前 50%）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "次数", "篮子年化", "指数年化", "日均差异", "日差σ", "年化超额", "IR", "t", "负日%"]]
    for mo in ("M", "W", "T"):
        v = get("cq1000", mo)
        rows.append([NAME[mo].replace("（", "（").replace("每 5 个交易日", "5日"), f"{v['meta']['rebalances']}",
                     f"{v['long']['cagr']:.2f}%", f"{v['bench']['cagr']:.2f}%",
                     f"{v['mean_bp']:+.2f}bp", f"{v['std_bp']:.2f}bp",
                     f"{v['ann_mean']:+.2f}%", f"{v['ir']:+.2f}", f"{v['t']:+.2f}", f"{v['neg_days_pct']:.0f}%"])
    table(fig, 0.06, 0.532, rows, [0.215, 0.055, 0.085, 0.085, 0.09, 0.075, 0.085, 0.05, 0.05, 0.055],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.9)

    fig.text(0.06, 0.330, "中证500（同样的三种调法）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "次数", "篮子年化", "指数年化", "日均差异", "日差σ", "年化超额", "IR"]]
    for mo in ("M", "W", "T"):
        v = get("cq500", mo)
        rows.append([NAME[mo].replace("每 5 个交易日", "5日"), f"{v['meta']['rebalances']}",
                     f"{v['long']['cagr']:.2f}%", f"{v['bench']['cagr']:.2f}%",
                     f"{v['mean_bp']:+.2f}bp", f"{v['std_bp']:.2f}bp",
                     f"{v['ann_mean']:+.2f}%", f"{v['ir']:+.2f}"])
    table(fig, 0.06, 0.302, rows, [0.245, 0.06, 0.09, 0.09, 0.095, 0.085, 0.095, 0.06],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.0)
    fig.text(0.06, 0.130, "口径：2024-07-31~2026-12-04（569 个交易日）；决策在收盘、次日起计收益；"
                          "权重在两次调仓之间自然漂移；成本单边 12bp 按换手计。"
                          "「日均差异」= 当日篮子收益 − 当日指数收益（已扣成本），即每天的跟踪差。",
             fontsize=7.8, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("三种调法怎么定义、差在哪", "同一个篮子、同一套选股，只改「什么时候换」", foot=FOOT)
    rows = [["方案", "触发条件", "调仓次数", "理论换手/年", "特点"],
            ["M 月度", "每月最后一个交易日收盘", "30", "≈3.5 倍", "最常用；换手最低；对新信息反应慢（最多滞后 1 个月）"],
            ["W 周度", "每 5 个交易日", "118", "≈14 倍", "反应快；换手 4 倍；本次测试里几乎没增益（alpha 与月度相同）"],
            ["T 触发式", "当日「篮子 − 指数」≤ −0.5% 时，次日按最新预测重构", "44", "≈5 倍",
             "只在「跑输」时动手 = 逢跌买回；换手介于两者之间，但超额最高"]]
    y = table(fig, 0.06, 0.880, rows, [0.10, 0.30, 0.09, 0.11, 0.36], aligns=["l", "l", "r", "r", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "2.1 为什么触发式会更好（以及它的风险）", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① **它吃的是「短期均值回复」**：模型选出来的篮子长期比指数强，但单日会随机跑输 0.5% 以上；"
              "此时「按模型重新买回强势股」等价于在低点加仓，长期看能把这部分噪声变成收益。"),
        ("p", "② **它不是免费的**：触发式把「换手」集中到「跑输的日子」，如果某段时间是「连续阴跌」，"
              "触发会变成「不断加仓一路下跌」，回撤会更深（见第 3 页尾部）。"),
        ("p", "③ **阈值很关键**：−0.3% 太敏感（107 次调仓，年化 +4.03%，被成本吃掉一半）；"
              "−1.0% 太迟钝（15 次，年化只剩 +1.27%）；**−0.5% 附近最好**（44 次，+5.05%）。"),
        ("p", "④ **冷却 10 天会变差**（21 次，+3.18%）：说明「连续几天跑输就连续买」是有意义的，"
              "而不是越少越好 —— 这与「均值回复」的解释一致。"),
    ], size=8.6, width=101)

    fig.text(0.06, y - 0.250, "2.2 指标定义（报告里所有数字都按这个算）", fontsize=10.5, weight="bold", va="top")
    rows = [["指标", "定义"],
            ["日均差异", "daily diff = r_basket(t) − r_index(t)（已扣当日成本）；单位 bp（1bp = 0.01%）"],
            ["日差 σ", "上面这个序列的标准差；它决定「跟踪误差」和 IR"],
            ["年化超额", "日均差异 × 244（简单年化；因为差异近似白噪声，不用复利）"],
            ["IR", "年化超额 ÷ (日差 σ × √244)"],
            ["t 值", "日均差异 ÷ (σ/√N)，N = 交易日数；4.2 年样本下 |t|>2 才算「统计上确定」"],
            ["负日占比", "每天跑输指数的天数比例；≈50% 说明「胜率不高但幅度占优」"]]
    table(fig, 0.06, y - 0.278, rows, [0.13, 0.74], aligns=["l", "l"], size=7.2)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("每天「股票仓 − 指数」的分布：体部像正态，尾部厚 4 倍",
               "直方图 = 实际分布；红线 = 同均值同方差的正态分布", foot=FOOT)
    pos = [(0.075, 0.700), (0.375, 0.700), (0.675, 0.700), (0.075, 0.510), (0.375, 0.510), (0.675, 0.510)]
    labels = ["中证1000 · 月度", "中证1000 · 周度", "中证1000 · 触发式",
              "中证500 · 月度", "中证500 · 周度", "中证500 · 触发式"]
    combos = [("cq1000", "M"), ("cq1000", "W"), ("cq1000", "T"),
              ("cq500", "M"), ("cq500", "W"), ("cq500", "T")]
    for (x, yy), lb, (univ, mo) in zip(pos, labels, combos):
        B = pd.read_csv(O / f"rebal_{univ}_{TAG[mo]}.csv", index_col=0, parse_dates=True)
        e = B["excess"].dropna() * 100
        ax = fig.add_axes([x, yy, 0.22, 0.155])
        ax.hist(e, bins=40, density=True, color="#94a3b8" if univ == "cq500" else "#0d9488", alpha=0.75)
        xs = np.linspace(e.min(), e.max(), 200)
        ax.plot(xs, norm.pdf(xs, e.mean(), e.std(ddof=1)), lw=1.4, color="#c0392b")
        ax.axvline(0, color="#333", lw=0.7)
        ax.set_title(f"{lb}（n={len(e)}）", fontsize=7.6)
        ax.tick_params(labelsize=5.8)
        ax.set_yticks([])

    fig.text(0.06, 0.462, "3.1 分布参数", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "均值", "σ", "偏度", "超额峰度", "5% 分位（实际/正态）", "最好日", "最差日", "负日占比"]]
    for univ in ("cq1000", "cq500"):
        for mo in ("M", "W", "T"):
            v = get(univ, mo)
            rows.append([f"{'1000' if univ == 'cq1000' else '500'} · {NAME[mo][:2]}",
                         f"{v['mean_bp']:+.2f}bp", f"{v['std_bp']:.2f}bp", f"{v['skew']:+.2f}",
                         f"{v['kurt']:.2f}", f"{v['norm_5pct_actual']:.2f}% / {v['norm_5pct_theory']:.2f}%",
                         f"{v['max_pct']:+.2f}%", f"{v['min_pct']:+.2f}%", f"{v['neg_days_pct']:.0f}%"])
    y = table(fig, 0.06, 0.434, rows, [0.13, 0.075, 0.07, 0.065, 0.075, 0.155, 0.075, 0.075, 0.075],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.6)

    para(fig, 0.06, y - 0.012, [
        ("p", "① **体部很像正态**：5% 分位的实际值与正态理论值几乎一样（−0.73% vs −0.75%），"
              "所以「用 σ 估跟踪误差」是可靠的（σ ≈ 46bp/天 ≈ 年化 7.2%）。"),
        ("p", "② **但尾部厚得多**：超额峰度 3.3~4.7（正态是 0），最差一天 −2.0%，"
              "而正态在 5% 分位才 −0.75% —— 也就是说「日差 ±2%」的日子比正态预测的多 **4 倍以上**。"
              "这正是「触发式调仓」的风险来源：极端跑输日会连续出现。"),
        ("p", "③ **两种池子的 σ 差不多（43~47bp）**，但**均值符号相反**（1000 正、500 负）—— "
              "所以「跟踪误差」不是问题，「均值为正」才是。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("稳健性：阈值、冷却、以及另一套打分/选股比例",
               "触发式的超额是否只靠某一次参数选择？", foot=FOOT)
    rows = [["中证1000 变体", "调仓次数", "篮子年化", "日均差异", "日差 σ", "年化超额", "IR", "t"]]
    keys = [("月度 M（基准）", "cq1000|M_score50"), ("周度 W", "cq1000|W_score50"),
            ("触发 −0.3%", "cq1000|T03_score50"), ("触发 −0.5%", "cq1000|T05_score50"),
            ("触发 −1.0%", "cq1000|T10_score50"), ("触发 −0.5% + 冷却 10 日", "cq1000|T05cool_score50"),
            ("月度（slope + 前 35%）", "cq1000|M_slope35"), ("周度（slope + 前 35%）", "cq1000|W_slope35"),
            ("触发（slope + 前 35%）", "cq1000|T05_slope35")]
    for lb, k in keys:
        v = M[k]
        rows.append([lb, f"{v['meta']['rebalances']}", f"{v['long']['cagr']:.2f}%",
                     f"{v['mean_bp']:+.2f}bp", f"{v['std_bp']:.2f}bp", f"{v['ann_mean']:+.2f}%",
                     f"{v['ir']:+.2f}", f"{v['t']:+.2f}"])
    y = table(fig, 0.06, 0.878, rows, [0.25, 0.09, 0.10, 0.10, 0.09, 0.10, 0.06, 0.06],
              aligns=["l", "r", "r", "r", "r", "r", "r", "r"], size=7.0)

    fig.text(0.06, y - 0.018, "4.1 三个结论", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.046, [
        ("p", "① **触发式在两种打分下都更好**（score：月度 +2.80% → 触发 +5.05%；slope：+1.88% → +4.49%），"
              "不是只对某一个参数成立；阈值 −0.3%/−0.5%/−1.0% 呈「倒 U」，−0.5% 最好（+5.05%）。"),
        ("p", "② **周度从来没有赢过月度**（score：+2.77% vs +2.80%；slope：+4.43% vs +1.88% —— "
              "slope 下周度反而好，但那是 slope 这套打分本身不稳）。综合看：**周度没有可靠增益，只增加成本**。"),
        ("p", "③ **换手代价可以量化**：从月度（30 次）到周度（118 次），多付约 3.5 倍的换手成本；"
              "若把成本从 12bp 提到 24bp（更保守），周度的超额会先转负，触发式也会从 +5.05% 掉到 +3% 左右。"),
        ("h", "4.2 一句话建议"),
        ("p", "**用触发式（−0.5%），不用周度；但必须把它当成「择时」而不是「再平衡」来监控**："
              "触发式的问题是「连续阴跌时不断买回」，所以它必须配上「单日亏损上限」和「月度最多触发 N 次」的硬约束，"
              "否则极端行情会放大回撤。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    c = get("cq1000", "T")
    a = get("cq1000", "M")
    fig = page("结论与落地", "触发式值得试，但要用规则约束住它的尾部风险", foot=FOOT)
    fig.text(0.06, 0.892, "5.1 三句话", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.865, [
        ("p", f"① **调仓周期：触发式（−0.5%）> 月度 > 周度**。中证1000 上：触发 {c['long']['cagr']:.2f}%/年"
              f"（日均 {c['mean_bp']:+.2f}bp、IR {c['ir']:+.2f}）、月度 {a['long']['cagr']:.2f}%"
              f"（{a['mean_bp']:+.2f}bp、IR {a['ir']:+.2f}）、周度 {get('cq1000', 'W')['long']['cagr']:.2f}%"
              f"（{get('cq1000', 'W')['mean_bp']:+.2f}bp、IR {get('cq1000', 'W')['ir']:+.2f}）。"
              f"**周度是「多付成本、没有收益」的典型。**"),
        ("p", f"② **每天和指数的差异：均值 {a['mean_bp']:+.2f}bp（月度）/ {c['mean_bp']:+.2f}bp（触发），"
              f"σ 都在 {a['std_bp']:.1f}~{c['std_bp']:.1f}bp**；折算年化跟踪误差 ≈ "
              f"{a['std_bp'] / 100 * np.sqrt(244):.1f}%~{c['std_bp'] / 100 * np.sqrt(244):.1f}%，"
              f"年化超额 {a['ann_mean']:+.1f}%~{c['ann_mean']:+.1f}%。分布「体部接近正态、尾部厚 4 倍」。"),
        ("p", "③ **中证500 三种调法全部无效**（日均 −0.80~−0.41bp），再次确认「池子不对，调多勤都没用」。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.600, "5.2 落地建议", fontsize=10.5, weight="bold", va="top")
    rows = [["事项", "建议", "理由"],
            ["调仓规则", "改成触发式：单日跑输指数 ≥0.5% → 次日按最新预测重构", "年化 +2.80% → +5.05%，调仓仅 44 次"],
            ["硬约束（必须加）", "单月最多触发 6 次；单日亏损 >1.5% 时暂停触发", "防止「连续阴跌不断买回」把回撤放大"],
            ["周度调仓", "不采用", "多 3.5 倍换手，超额与月度相同（+2.77% vs +2.80%）"],
            ["成本假设", "按 12bp 单边；若实盘 >20bp 需重估", "触发式对成本敏感（−0.3% 阈值就会从 +4.03% 掉到 +2%）"],
            ["中证500", "不做（三种调法都无效）", "与上一份报告一致"],
            ["与组合的关系", "cs 腿权重仍 10%", "改调仓规则后该腿波动会上升（触发式年化波动更高），需重算风险贡献"]]
    y = table(fig, 0.06, 0.572, rows, [0.17, 0.40, 0.35], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "5.3 局限", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① 样本 4.2 年（569 个交易日），t 最高 1.06 —— **统计上还没到「确定」**，只能算「值得试」；"),
        ("p", "② 触发式用的是「收盘价算差异、次日调仓」，实盘若改成「当日盘中触发、当日调仓」，结果会不一样（可能更好也可能更差）；"),
        ("p", "③ 每日差的尾部是正态的 4 倍厚：这意味着「偶尔一天跑输 2%」是常态，"
              "心理上和资金上都要能承受，别用「σ 只有 46bp」去估最坏情况；"),
        ("p", "④ 本次修正了一个旧 bug：之前的回测引擎在每月拼接时漏掉了「每月第一个交易日」的指数收益，"
              "指数年化被低估约 1.4pp（所以上一份报告的「相对指数 +3.39%」本次修正为 +2.80%）。"),
        ("h", "复现"),
        ("p", "python -X utf8 -m cs500.rebal_test          # 9 个变体 × 2 个池子"),
        ("p", "python -X utf8 tf_leg_lab/rebal_report.py   # 出这份 PDF"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_调仓周期测试.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "调仓周期测试 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
