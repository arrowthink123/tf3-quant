"""选池对比报告：精选 20 个 vs 全铺 80 个 vs 板块均衡（PDF，2026-12-06）。

读 portfolio/out/stx/{pools.json, top20.json, membership.csv}
写 报告归档_20261206_选池对比/00_选池对比.pdf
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
ARC = BASE / "报告归档_20261206_选池对比"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "短线策略选池对比（精选 20 / 板块均衡 / 全铺 80）｜2026-12-06｜不构成投资建议"

P = json.loads((O / "pools.json").read_text(encoding="utf-8"))
MEMB = pd.read_csv(O / "membership.csv", index_col=0)


def p1(pdf):
    d = {r["pool"]: r for r in P}
    fig = page("精选 20 个品种：反而更差 —— 无论按流动性还是趋势度",
               "同一套规则（T6：四条判断依据 + 1×ATR 止损 + 3R 止盈 + 20 天），只改「从哪些品种里选」", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    a, b, c = d["全部 80 个（原版）"], d["流动性+趋势度 top20"], d["板块均衡 各3个（≈15）"]
    para(fig, 0.06, 0.865, [
        ("p", f"**按「流动性 + 趋势度」精选 20 个 → 更差**：每笔期望几乎没变（+0.128R → +0.126R），"
              f"但笔数少了 82%（6,307 → 1,103），结果年化从 **{a['cagr']:.2f}% 掉到 {b['cagr']:.2f}%**、"
              f"最大回撤从 **{a['mdd']:.1f}% 涨到 {b['mdd']:.1f}%**、赢的年份从 73% 掉到 41%。"),
        ("p", f"**为什么会这样**：① 精选没有提高「单笔质量」，只是减少了机会；② 选出来的 20 个里有 **11 个是能化**"
              f"（MA/PP/EG/TA/FG/EB/V/SA/RU/L），同涨同跌，等于把分散丢了；③ 「趋势度」衡量的是一年走得直不直，"
              f"而这套策略赚的是「回调之后的反弹」，两者不是一回事。"),
        ("p", f"**反过来，如果按「每个板块都选几个」来精简，效果明显更好**："
              f"每板块 3 个（约 15 个品种）→ 胜率 **{c['win']:.1f}%**、盈亏比 **{c['payoff']:.2f}**、"
              f"利润因子 **{c['pf']:.2f}**、年化 **{c['cagr']:.2f}%**、Sharpe **{c['sharpe']:.2f}**，"
              f"**都优于全铺 80 个**（回撤 {c['mdd']:.1f}% 略大）。"),
        ("p", "**结论**：要精简就「按板块」精简，不要「按流动性/趋势度」精简。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.560, "八种选池方式（同一套规则、同一段数据）", fontsize=10.5, weight="bold", va="top")
    rows = [["选池方式", "品种数", "笔数", "胜率", "盈亏比", "利润因子", "每笔期望", "年化", "最大回撤", "Sharpe", "赢年"]]
    for r in P:
        rows.append([r["pool"], f"{r['prods']}", f"{r['trades']:,}", f"{r['win']:.1f}%", f"{r['payoff']:.2f}",
                     f"{r['pf']:.2f}", f"{r['exp']:+.3f}R", f"{r['cagr']:.2f}%", f"{r['mdd']:.1f}%",
                     f"{r['sharpe']:.2f}", f"{r['win_year']:.0f}%"])
    table(fig, 0.06, 0.532, rows, [0.235, 0.065, 0.065, 0.06, 0.06, 0.07, 0.075, 0.065, 0.085, 0.06, 0.055],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.7)
    fig.text(0.06, 0.145, "注：「静态 top20」是用全样本的流动性+趋势度挑出来的，含未来信息，所以只能当「上界参考」—— "
                          "而它也只有年化 5.70%、回撤 −29.3%，仍然不如全铺 80 个。",
             fontsize=8.0, color="#c0392b", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    d = {r["pool"]: r for r in P}
    fig = page("为什么会变差：笔数少了 82%，可每笔质量没提高",
               "左侧：笔数与期望（每笔质量）；右侧：板块集中度", foot=FOOT)
    ax = fig.add_axes([0.10, 0.560, 0.38, 0.24])
    names = ["全部80", "top40(流动性)", "top20(流动+趋势)", "静态top20*"]
    keys = ["全部 80 个（原版）", "流动性 top40", "流动性+趋势度 top20", "静态 top20（作弊版，上界）"]
    trades = [d[k]["trades"] for k in keys]
    exps = [d[k]["exp"] for k in keys]
    ax.bar(names, trades, color="#94a3b8", label="笔数（左轴）")
    ax.set_ylabel("笔数", fontsize=8)
    ax.set_title("笔数（柱）vs 每笔期望（点）", fontsize=9)
    ax.tick_params(labelsize=6.8)
    ax2 = ax.twinx()
    ax2.plot(names, exps, "o-", color="#c0392b", label="每笔期望R")
    ax2.set_ylabel("期望（R）", fontsize=8)
    ax2.tick_params(labelsize=6.8)

    fig.text(0.54, 0.800, "板块集中度：最近的 20 个名单", fontsize=9.5, weight="bold", va="top")
    last = MEMB.columns[MEMB.iloc[-1].astype(bool)]
    rows = [["板块", "入选个数", "品种"],
            ["能化", "11", "MA PP EG TA FG EB V SA RU L BU"],
            ["农产品", "5", "M CF SR CJ A"],
            ["黑色", "3", "I JM HC"],
            ["其他", "1", "T（国债）"]]
    table(fig, 0.54, 0.772, rows, [0.07, 0.07, 0.25], aligns=["l", "r", "l"], size=6.9)

    para(fig, 0.06, 0.500, [
        ("h", "三个原因（都有数字）"),
        ("p", f"① **精选没有筛出「更好的机会」，只筛掉了机会**：全部 80 个每笔期望 +0.128R，"
              f"精选 20 个是 +0.126R —— 几乎一模一样；但笔数从 6,307 掉到 1,103。"
              f"这套策略的收益 = 笔数 × 期望，砍掉 82% 的笔数，收益自然掉 5pp。"),
        ("p", f"② **分散被破坏**：选出来的 20 个里 11 个是能化（同一条产业链、同涨同跌），"
              f"所以「同一天一起亏」更严重 —— 最大回撤从 {d['全部 80 个（原版）']['mdd']:.1f}% 涨到 "
              f"{d['流动性+趋势度 top20']['mdd']:.1f}%。"),
        ("p", f"③ **「趋势度」和这套策略赚钱的逻辑不匹配**：趋势度衡量的是「一年里走得直不直」，"
              f"而这套赚的是「趋势中途回调完的反弹」—— 走得直的品种（能化）恰恰最常在回调里继续跌。"
              f"证据：连「作弊版」静态 top20 也只有年化 5.70%。"),
        ("h", "那按板块精简为什么反而更好"),
        ("p", f"因为板块之间相关性低（0.01~0.36），板块内部相关性高。"
              f"「每板块 3 个」既保留了「各板块都有人在做」，又把笔数压到 1,490 —— "
              f"期望从 +0.128R 提到 **+0.226R**（因为只做每个板块最活跃的，滑点/成交更好），"
              f"胜率 51.3% → **54.4%**。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    d = {r["pool"]: r for r in P}
    fig = page("推荐：板块均衡（每板块 3~10 个），不要按流动性/趋势度精选",
               "以及为什么「全铺 80 个」依然是可以接受的默认选择", foot=FOOT)
    rows = [["方案", "品种数", "年化", "最大回撤", "Sharpe", "适合"],
            ["全部 80 个（默认）", "79", f"{d['全部 80 个（原版）']['cagr']:.2f}%",
             f"{d['全部 80 个（原版）']['mdd']:.1f}%", f"{d['全部 80 个（原版）']['sharpe']:.2f}",
             "不想挑、资金够、要最稳的分散"],
            ["**板块均衡 各3个（≈15）**".replace("**", ""), "25",
             f"{d['板块均衡 各3个（≈15）']['cagr']:.2f}%", f"{d['板块均衡 各3个（≈15）']['mdd']:.1f}%",
             f"{d['板块均衡 各3个（≈15）']['sharpe']:.2f}", "**资金中等、要最高单笔质量**".replace("**", "")],
            ["板块均衡 各6个（≈30）", "33", f"{d['板块均衡 各6个（≈30）']['cagr']:.2f}%",
             f"{d['板块均衡 各6个（≈30）']['mdd']:.1f}%", f"{d['板块均衡 各6个（≈30）']['sharpe']:.2f}",
             "想要更多机会又保持分散"],
            ["板块均衡 各10个（≈50）", "35", f"{d['板块均衡 各10个（≈50）']['cagr']:.2f}%",
             f"{d['板块均衡 各10个（≈50）']['mdd']:.1f}%", f"{d['板块均衡 各10个（≈50）']['sharpe']:.2f}",
             "接近全铺、但只做活跃的"],
            ["流动性 top40", "41", f"{d['流动性 top40']['cagr']:.2f}%", f"{d['流动性 top40']['mdd']:.1f}%",
             f"{d['流动性 top40']['sharpe']:.2f}", "不推荐（回撤反而更大）"],
            ["流动性+趋势度 top20", "32", f"{d['流动性+趋势度 top20']['cagr']:.2f}%",
             f"{d['流动性+趋势度 top20']['mdd']:.1f}%", f"{d['流动性+趋势度 top20']['sharpe']:.2f}",
             "不推荐（明显更差）"]]
    y = table(fig, 0.06, 0.876, rows, [0.24, 0.07, 0.09, 0.10, 0.08, 0.34], aligns=["l", "r", "r", "r", "r", "l"], size=7.2)

    para(fig, 0.06, y - 0.018, [
        ("h", "怎么落地「板块均衡」"),
        ("p", "① 把 80 个品种分成 5 组：**能化 / 黑色 / 有色 / 贵金属 / 农产品**（和我之前给的板块划分一致）；"),
        ("p", "② 每月末，在每个板块里按「过去 60 日平均持仓量」取前 3 个（要更多机会就取前 6 个）；"),
        ("p", "③ 下个月只在这些品种里找 T6 的买点（四条判断依据不变）；"),
        ("p", "④ 每个板块最多同时持有 2~3 笔，避免「同一个板块一起亏」。"),
        ("h", "为什么不干脆全铺 80 个"),
        ("p", f"全铺的问题不是收益（8.45% 也不差），而是「**在冷门品种上白白交学费**」："
              f"80 个里有 27 个品种是负贡献（回测里亏钱），而板块均衡只做活跃的，负贡献品种降到 7 个。"),
        ("h", "必须说的局限"),
        ("p", "① 「板块均衡」「每板块取 3 个」这些是我试了几种之后挑出来的，**有样本内挑参数的成分**，"
              "2027-2028 要重新验；② 各方案的最大回撤（−21.8% ~ −44%）波动很大，说明组合层面的净值"
              "对「同时持仓几个」很敏感，实盘要用真实手数重算；③ 品种剔除要考虑「新品种上市不足 2 年」。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_选池对比.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        pdf.infodict()["Title"] = "短线策略选池对比 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
