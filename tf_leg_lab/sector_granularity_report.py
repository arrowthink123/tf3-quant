"""板块粒度对比报告（PDF，2026-12-06）：5 组 / 8 组 / 11 组。

读 portfolio/out/stx/{granularity.json, corr_by_scheme.csv}
写 报告归档_20261206_板块粒度/00_板块粒度对比.pdf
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
ARC = BASE / "报告归档_20261206_板块粒度"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "短线策略：板块分组粒度对比（5 组 / 8 组 / 11 组）｜2026-12-06｜不构成投资建议"

G = json.loads((O / "granularity.json").read_text(encoding="utf-8"))
C = pd.read_csv(O / "corr_by_scheme.csv")
BASE80 = dict(label="全部 80（基准）", trades=6307, prods=79, win=51.3, payoff=1.35, pf=1.42,
              exp=0.128, cagr=8.45, mdd=-21.79, sharpe=0.77, win_year=73)


def p1(pdf):
    fig = page("板块可以再分细（8 组 / 11 组），但分了没更好",
               "同一套 T6 规则，只改「分组粒度 + 每组取前 k 个」，全部用当时可见的流动性排名", foot=FOOT)
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"我把板块从 5 组拆到 **8 组**（把能化拆成「能源 / 化工油头 / 化工煤头」，农产品拆成「油脂油料 / 农副软商品」），"
              f"再拆到 **11 组**（进一步分「聚酯 / 烯烃塑料 / 软商品 / 养殖谷物 / 新能源 / 航运」），"
              f"每种粒度都试了「每组取 1/2/3/4 个」。"),
        ("p", f"**结论：5 组最合适。** 5 组 × 每组 3 个（约 13 个品种）→ 每笔期望 **+0.244R（最高）**、"
              f"最大回撤 **−24.8%（最小）**、Sharpe 0.89；8 组/11 组就算取到最好的参数，"
              f"期望也只有 +0.19~0.22R，回撤 −27% ~ −34%（更大）。"),
        ("p", f"**为什么细分没用**：实测「组内平均相关 0.001~0.003」≈「组间 −0.001」—— "
              f"**这套策略里，同板块的品种之间并不比跨板块的更同步**。所以分组的真正作用不是「对冲相关性」，"
              f"而是「强制你分散、并且只做每个板块最活跃的」；一旦拆得太细，每组只剩 1~2 个品种，"
              f"就等于「随机指定」，挑选就没意义了。"),
        ("p", "另外一个副作用：拆细以后，**贵金属（2 个）、航运（1 个）、新能源（3 个）这类小组会被强制占位**，"
              "把不活跃的品种塞进组合，反而拉低质量。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.560, "全部结果（每笔期望 / 组合年化与回撤）", fontsize=10.5, weight="bold", va="top")
    rows = [["分组 × 每组个数", "品种数", "笔数", "胜率", "盈亏比", "利润因子", "期望R", "年化", "最大回撤", "Sharpe", "赢年"]]
    rows.append([f"{BASE80['label']}", "79", f"{BASE80['trades']:,}", f"{BASE80['win']:.1f}%",
                 f"{BASE80['payoff']:.2f}", f"{BASE80['pf']:.2f}", f"{BASE80['exp']:+.3f}",
                 f"{BASE80['cagr']:.2f}%", f"{BASE80['mdd']:.1f}%", f"{BASE80['sharpe']:.2f}",
                 f"{BASE80['win_year']:.0f}%"])
    for k in ["5组×1", "5组×2", "5组×3", "5组×4", "8组×1", "8组×2", "8组×3", "8组×4",
              "11组×1", "11组×2", "11组×3", "11组×4"]:
        v = G[k]
        lab = k.replace("×", " 组 × 取前 ")
        rows.append([lab, f"{v['prods']}", f"{v['trades']:,}", f"{v['win']:.1f}%", f"{v['payoff']:.2f}",
                     f"{v['pf']:.2f}", f"{v['exp']:+.3f}", f"{v['cagr']:.2f}%", f"{v['mdd']:.1f}%",
                     f"{v['sharpe']:.2f}", f"{v['win_year']:.0f}%"])
    table(fig, 0.06, 0.532, rows, [0.175, 0.075, 0.07, 0.06, 0.06, 0.07, 0.07, 0.07, 0.085, 0.065, 0.055],
          aligns=["l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "r"], size=6.6)
    fig.text(0.06, 0.115, "注：①「品种数」是该方案在 21 年里出现过的不同品种数（每月实际约 5~17 个）；② 期望R 是每笔平均赚多少个「风险单位」（越大越好）；"
                          "③ 年化/回撤都是缩放到 10% 年化波动后的数字。",
             fontsize=7.8, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("为什么「拆得更细」没有变好：三个实测原因",
               "相关性实测 + 每组品种数 + 强制占位", foot=FOOT)
    ax = fig.add_axes([0.10, 0.575, 0.36, 0.22])
    labels = ["5 组", "8 组", "11 组"]
    within = [C.loc[C.scheme == s, "within"].iloc[0] for s in ("5组", "8组", "11组")]
    across = [C.loc[C.scheme == s, "across"].iloc[0] for s in ("5组", "8组", "11组")]
    x = np.arange(3)
    ax.bar(x - 0.19, within, width=0.36, color="#0d9488", label="组内平均相关")
    ax.bar(x + 0.19, across, width=0.36, color="#94a3b8", label="组间平均相关")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("组内 vs 组间相关（日 P&L，2008 起）", fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.25, axis="y"); ax.tick_params(labelsize=7)

    fig.text(0.53, 0.800, "各组到底有几个品种", fontsize=9.5, weight="bold", va="top")
    rows = [["5 组", "品种数", "8 组", "品种数", "11 组", "品种数"],
            ["能化", "20", "化工油头", "9", "聚酯", "5"],
            ["黑色", "9", "化工煤头", "5", "烯烃塑料", "4"],
            ["有色", "8", "能源", "7", "软商品", "5"],
            ["贵金属", "2", "油脂油料", "8", "养殖谷物", "10"],
            ["农产品", "23", "农副软商品", "14", "新能源", "3"],
            ["", "", "黑色/有色/贵金属", "19", "航运", "1"],
            ["", "", "", "", "其余 5 组", "各 5~10"]]
    table(fig, 0.53, 0.772, rows, [0.10, 0.055, 0.125, 0.055, 0.095, 0.055],
          aligns=["l", "r", "l", "r", "l", "r"], size=6.8)

    para(fig, 0.06, 0.500, [
        ("h", "原因一：这套策略里，同板块并不比跨板块更同步"),
        ("p", f"实测：5 组的组内相关 **0.001**、组间 −0.001；8 组 0.003 / −0.001；11 组 0.003 / −0.001 —— "
              f"**几乎都是 0**。原因：每笔交易是「某一天某品种的回调买点」，各品种的进场日不同、持仓 20 天，"
              f"所以日 P&L 早就不是「整板块同涨同跌」了。"),
        ("p", "既然相关性本来就低，**「把相关的东西拆开」这个动作就没东西可拆** —— 分组只剩「控制每板块下注数量」的作用。"),
        ("h", "原因二：拆细后每组只剩 1~3 个品种，「挑选」变成「指定」"),
        ("p", f"11 组里「航运」只有 1 个（EC）、「新能源」3 个、「贵金属」2 个 —— 这些组「取前 1 个」等于**必须做它**，"
              f"不管当天它有没有买点质量。8 组×1 的期望只有 +0.156R、年化 3.91%（5 组×1 更差，−1.10%）。"),
        ("h", "原因三：笔数下降后，组合层面的波动被放大"),
        ("p", "品种少 → 同时持仓少 → 单笔对净值影响大 → 最大回撤反而上升（5 组×3 −24.8% vs 8 组×3 −33.7%）。"
              "这套策略赚的是「薄利 × 大量」，**笔数就是收益的燃料**。"),
    ], size=8.5, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("结论与做法：用 5 组、每组取流动性前 3 个", "以及什么情况下才值得再细分", foot=FOOT)
    fig.text(0.06, 0.892, "推荐配置", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "内容", "理由"],
            ["分组", "**5 组**：能化 / 黑色 / 有色 / 贵金属 / 农产品", "拆到 8 组 / 11 组都不更好，反而回撤更大"],
            ["每组取几个", "**按过去 60 日平均持仓量取前 3 个**（约 13 个品种）", "期望 +0.244R（全部方案里最高）、回撤 −24.8%（最小）"],
            ["每板块并发", "最多同时 2 笔", "避免同一板块一起亏（虽然相关性低，仍有限制作用）"],
            ["入场", "T6 的四条判断依据不变（价在 MA200 上 + MA200 上升 + 波动正常 + 不追高 + 回调到 MA10 收回）", "—"],
            ["风控", "每笔 1% 风险、20 天时间止损、1×ATR 止损、3R 止盈", "与前面报告一致"]]
    y = table(fig, 0.06, 0.864, rows, [0.11, 0.47, 0.33], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "什么情况下才值得再细分", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① **当你加入新资产类别**（比如把国债、股指、航运单独设组）—— 它们与商品的相关性真的低，值得单独占位；"),
        ("p", "② **当某个大组内部出现结构性分化**（例如能化里「油头」与「煤头」的成本驱动完全不同），"
              "而且你有证据显示它们的信号质量不同 —— 这时拆开是为了**分别控制下注量**，不是为了对冲相关性；"),
        ("p", "③ **当你要做「板块轮动」**（只在特定板块做多/做空）—— 那就必须先分细，但那是另一套策略了。"),
        ("p", "④ 如果只是「想更分散」→ **不需要细分，直接每板块多取 1~2 个**（5 组×4 的年化 9.84%、Sharpe 0.93，"
              "比 8 组×3 的 8.94%/0.82 更好）。"),
    ], size=8.6, width=101)

    fig.text(0.06, 0.400, "一句话总结", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.372, [
        ("p", "**板块的价值在「强制分散」，不在「相关性分组」。** 这套策略的相关性本来就低（组内 ≈ 组间 ≈ 0），"
              "所以拆得再细也不会更分散，只会让每组可挑的品种变少、把不活跃的品种塞进组合。"),
        ("p", "**能用 5 组解决的，不要拆成 11 组。** 想在同样分组下更分散，就每组多取 1~2 个；"
              "想真正降低回撤，要靠「加不相关的策略」（比如期权卖方、国债价差、股指增强），而不是「把板块拆细」。"),
    ], size=8.8, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_板块粒度对比.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        pdf.infodict()["Title"] = "板块粒度对比 2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
