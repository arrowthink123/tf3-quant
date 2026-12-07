"""终版组合报告（PDF，2026-12-05）：六条腿 + 资金层 + 运行手册。

读 portfolio/out/final/final_portfolio.json, portfolio_daily.csv, legs_final.parquet
写 报告归档_20261205j_终版组合/00_终版组合说明.pdf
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

F = BASE / "portfolio" / "out" / "final"
ARC = BASE / "报告归档_20261205j_终版组合"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "终版组合说明书（六腿 + 资金层）｜2026-12-05｜不构成投资建议"

J = json.loads((F / "final_portfolio.json").read_text(encoding="utf-8"))
D = pd.read_csv(F / "portfolio_daily.csv", index_col=0, parse_dates=True)
X = pd.read_parquet(F / "legs_final.parquet")
W = J["weights"]
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强", "trend": "商品趋势",
      "volL": "买跨式保险", "spread": "国债价差"}
ORDER = ["sv", "arb", "cs", "trend", "volL", "spread"]


def p1(pdf):
    p = J["portfolio"]
    fig = page("终版组合说明书：六条腿、一套资金规则", "2022-08-31 ~ 2026-11-18（1,020 个交易日）· 1,100 万本金", foot=FOOT)
    fig.text(0.06, 0.905, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.875, [
        ("p", f"这套组合由 **六条互不相关的腿**组成：期权卖方（现金流）、期权套利（压舱）、中证1000 增强（股票 alpha）、"
              f"商品趋势（危机 alpha）、买跨式（卖方保险）、国债价差（曲线动量）。"
              f"权重 55/10/10/10/10/5，资金层 k={J['k']:.2f}（受卖方 30% 资金上限约束）、占用 {J['occ']:.1f}%。"),
        ("p", f"2022-08~2026-11（4.2 年，真账本口径）：**资金年化 {p['cagr']:.2f}%、波动 {p['vol']:.2f}%、"
              f"最大回撤 {p['mdd']:.2f}%、Calmar {p['calmar']:.2f}、Sharpe {p['sharpe']:.2f}、月胜率 {p['win_month']:.0f}%**；"
              f"1,100 万 → {J['end_value'] / 1e4:.1f} 万。"),
        ("p", "这份说明书按「先看整体、再逐腿、最后看资金和运行」的顺序组织："
              "第 2~3 页是总览与风险预算；第 4~7 页逐腿说明「它在赚什么钱、什么情况下会亏」；"
              "第 8 页是资金层；第 9~11 页是业绩明细、运行手册和局限。"),
    ], size=9.0, width=101)

    fig.text(0.06, 0.640, "组合总览", fontsize=10.5, weight="bold", va="top")
    rows = [["项目", "数值", "说明"],
            ["权重（卖方/套利/选股/趋势/买跨/价差）", "55 / 10 / 10 / 10 / 10 / 5", "六条腿，各自独立记账"],
            ["资金层杠杆 k", f"{J['k']:.2f}", f"受限：{J['constraints']['binding']}（不是波动，也不是总占用）"],
            ["保证金占用", f"{J['occ']:.1f}%", f"1x 占用 {J['occ1']:.1f}% × k；硬顶 75%"],
            ["闲置现金收益", f"{J['cash_yield'] * 100:.1f}%/年", f"约 {(1 - J['occ'] / 100) * J['cash_yield'] * 100:.2f}pp 年化贡献"],
            ["资金年化 / 波动", f"{p['cagr']:.2f}% / {p['vol']:.2f}%", "已含 k=2.18 杠杆与现金收益"],
            ["最大回撤 / Calmar", f"{p['mdd']:.2f}% / {p['calmar']:.2f}", f"回撤区间 {J['dd']['peak']} → {J['dd']['date']}"],
            ["月胜率 / 日胜率", f"{p['win_month']:.0f}% / {p['win_day']:.0f}%", f"最好一天 {p['best_day']:+.2f}%，最差 {p['worst_day']:+.2f}%"],
            ["本金 → 期末", f"{J['capital'] / 1e4:.0f} 万 → {J['end_value'] / 1e4:.1f} 万", "含现金收益，不含申赎/税费"]]
    table(fig, 0.06, 0.612, rows, [0.26, 0.20, 0.50], aligns=["l", "l", "l"], size=7.6)
    fig.text(0.06, 0.300, "读音提示：Calmar = 年化 ÷ |最大回撤|，衡量「每承受 1% 回撤换来多少年化」；"
                          "本组合的 4.63 意味着「4.6 个年化单位 / 每个回撤单位」，属于低波动绝对收益型。",
             fontsize=8.4, color="#555", va="top", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("整体表现：净值、回撤、逐年", "资金口径（k=2.18），已含闲置现金收益", foot=FOOT)
    ax = fig.add_axes([0.09, 0.590, 0.83, 0.26])
    ax.plot(D.index, D["nav"].values, lw=1.8, color="#0d9488", label="组合净值")
    ax.set_title("净值（起点 1.00）", fontsize=10)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7.5)
    ax2 = fig.add_axes([0.09, 0.400, 0.83, 0.14])
    ax2.fill_between(D.index, D["dd"].values * 100, 0, color="#c0392b", alpha=0.35)
    ax2.set_title("回撤（%）", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=7.5)

    fig.text(0.06, 0.368, "逐年收益与风险", fontsize=10.5, weight="bold", va="top")
    yr = J["yearly"]
    rows = [["年份", "组合收益", "备注"]]
    note = {2022: "只有 4 个月（8-12 月）", 2023: "趋势腿顺风（新品种贡献大）",
            2024: "各腿均衡", 2025: "趋势+卖方双引擎", 2026: "截至 11-18"}
    for y, v in yr.items():
        rows.append([str(y), f"{v:+.2f}%", note.get(int(y), "")])
    rows.append(["合计（年化）", f"{J['portfolio']['cagr']:+.2f}%", f"4.2 年，波动 {J['portfolio']['vol']:.2f}%"])
    y = table(fig, 0.06, 0.340, rows, [0.10, 0.13, 0.55], aligns=["l", "r", "l"], size=7.4)

    fig.text(0.06, y - 0.012, "滚动 12 个月收益与极端值", fontsize=10.5, weight="bold", va="top")
    rows = [["指标", "数值"],
            ["滚动 12 月收益 最低 / 最高", f"{J['roll12_min']:.2f}% / {J['roll12_max']:.2f}%"],
            ["最近 12 月", f"{J['roll12_last']:.2f}%"],
            ["最大回撤区间", f"{J['dd']['peak']} → {J['dd']['date']}（{J['dd']['min']:.2f}%）"],
            ["单日最好 / 最差", f"{J['portfolio']['best_day']:+.2f}% / {J['portfolio']['worst_day']:+.2f}%"]]
    table(fig, 0.06, y - 0.040, rows, [0.24, 0.35], aligns=["l", "r"], size=7.2)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("六条腿的分工：谁赚什么钱、谁扛什么风险", "同样的资金，不同来源的收益；风险贡献比权重更能说明问题", foot=FOOT)
    rows = [["腿", "权重", "1x 保证金", "风险贡献", "单独 Calmar", "角色"]]
    role = {"sv": "现金流主体：卖波动率收权利金", "arb": "低相关压舱：跨式/日历套利",
            "cs": "股票 alpha：中证1000 增强 + IM 对冲", "trend": "危机 alpha：商品趋势（板块等风险）",
            "volL": "卖方的保险：IV 便宜时买跨式", "spread": "曲线动量：10年-2年国债价差"}
    for k in ORDER:
        st = J["legs"][k]
        rows.append([CN[k], f"{W[k] * 100:.0f}%", f"{J['margin_rate'][k] * 100:.0f}%",
                     f"{J['risk_contrib'][k]:.1f}%", f2(st["calmar"]),
                     role[k]])
    yt = table(fig, 0.06, 0.878, rows, [0.14, 0.06, 0.09, 0.09, 0.09, 0.45],
               aligns=["l", "r", "r", "r", "r", "l"], size=7.3)

    ax = fig.add_axes([0.10, yt - 0.245, 0.36, 0.20])
    rc = [J["risk_contrib"][k] for k in ORDER]
    cols = ["#f59e0b", "#94a3b8", "#1d4ed8", "#0d9488", "#c0392b", "#7c3aed"]
    ax.pie(rc, labels=[CN[k] for k in ORDER], autopct="%1.0f%%", colors=cols,
           textprops=dict(fontsize=7.5))
    ax.set_title("风险贡献（Euler 分解，1x 组合）", fontsize=9.5)

    ax2 = fig.add_axes([0.56, yt - 0.245, 0.36, 0.20])
    m = [J["margin_rate"][k] * W[k] * 100 for k in ORDER]
    ax2.barh([CN[k] for k in ORDER][::-1], m[::-1], color=cols[::-1])
    ax2.set_title("保证金占用（占资金 %，1x）", fontsize=9.5)
    ax2.tick_params(labelsize=7)
    ax2.grid(alpha=0.25, axis="x")

    fig.text(0.06, yt - 0.275, "怎么读", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, yt - 0.303, [
        ("p", f"① **卖方只占 14% 的风险，却提供 55% 的权重与大部分现金流** —— 因为它的波动极低（1x 年化 1.3%）；"
              f"这也解释了为什么资金层的瓶颈是「卖方 30% 资金上限」而不是波动。"),
        ("p", f"② **两条最大的风险来源是趋势（{J['risk_contrib']['trend']:.0f}%）和选股（{J['risk_contrib']['cs']:.0f}%）**，"
              f"各 10% 权重。它们的作用不是「多赚」，而是「在卖方难受的时候赚钱」（与卖方相关 −0.2 / 0.0）。"),
        ("p", f"③ **买跨式只占 {J['risk_contrib']['volL']:.0f}% 的风险**，但它是唯一在「波动率暴涨」时赚钱的腿；"
              f"国债价差 {J['risk_contrib']['spread']:.0f}%，与所有腿相关 ±0.1 以内。"),
        ("p", "④ 这套配比的思路不是「平均分散」，而是「**每种赚钱方式都要有一份，但风险预算按贡献分配**」——"
              "所以趋势和选股虽然各 10% 权重，实际扛了 2/3 的风险。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def leg_page(pdf, title, keys, extra=None):
    fig = page(title, "逐腿说明：赚什么钱、规则、历史表现、失效条件", foot=FOOT)
    y = 0.885
    for k in keys:
        st = J["legs"][k]
        fig.text(0.06, y, f"{CN[k]}（{k}）　权重 {W[k] * 100:.0f}%　风险贡献 {J['risk_contrib'][k]:.1f}%",
                 fontsize=10.5, weight="bold", va="top")
        rows = [["指标", "1x", "备注"],
                ["年化 / 波动", f"{st['cagr']:.2f}% / {st['vol']:.2f}%", f"单独看（未加杠杆）"],
                ["最大回撤 / Calmar", f"{st['mdd']:.2f}% / {f2(st['calmar'])}", "1x，2022-08~2026-11"],
                ["日胜率 / 月胜率", f"{st['win_day']:.0f}% / {st['win_month']:.0f}%", "—"],
                ["逐年", " / ".join(f"{y2} {v:+.1f}%" for y2, v in list(st["yearly"].items())[-4:]), "最近 4 年"]]
        y = table(fig, 0.06, y - 0.028, rows, [0.19, 0.26, 0.42], aligns=["l", "r", "l"], size=7.2)
        if extra and k in extra:
            y = para(fig, 0.06, y - 0.004, [("p", extra[k])], size=8.3, width=101)
        y -= 0.012
    # 每条腿一条净值曲线（放在本页下半部分）
    if len(keys) == 2:
        for i, k in enumerate(keys):
            ax = fig.add_axes([0.10 + i * 0.46, 0.075, 0.36, 0.20])
            ser = X[k]
            eq = (1 + ser).cumprod()
            ax.plot(eq.index, eq.values, lw=1.4, color=["#f59e0b", "#0d9488", "#1d4ed8",
                                                       "#0d9488", "#c0392b", "#7c3aed"][ORDER.index(k)])
            ax.set_title(f"{CN[k]} 净值（1x，起点 1.00）", fontsize=9)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=6.8)
    pdf.savefig(fig)
    plt.close(fig)


def p8(pdf):
    c = J["constraints"]
    fig = page("资金层：k 是算出来的，不是拍出来的", "四条约束同时生效，取最紧的那条", foot=FOOT)
    fig.text(0.06, 0.892, "8.1 杠杆公式", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, 0.864, [
        ("p", "k = min（① 6% ÷ 组合 1x 波动；② 70% ÷ 1x 占用；③ 30% ÷ (卖方权重×25%)；"
              "④ 65% ÷ (套利权重×29%)；⑤ 75% ÷ 1x 占用）—— 取最紧的那条。"),
    ], size=8.8, width=101)
    rows = [["约束", "阈值", "本次取值", "binding?"],
            ["① 波动红线", "6.00%", f"{J['vol1']:.2f}% → k = {c['vol_cap'] / (J['vol1'] / 100):.2f}", "否"],
            ["② 占用目标", "70%", f"{J['occ1']:.2f}% → k = {c['target'] / (J['occ1'] / 100):.2f}", "否"],
            ["③ 卖方资金上限", "30%", f"55%×25% = 13.75% → k = {c['sv_cap'] / 0.1375:.2f}", "是（最紧）"],
            ["④ 套利保证金上限", "65%", f"10%×29% = 2.90% → k = {c['arb_cap'] / 0.029:.1f}", "否"],
            ["⑤ 占用硬顶", "75%", f"{J['occ1']:.2f}% → k = {c['hard'] / (J['occ1'] / 100):.2f}", "否"],
            ["最终 k", "—", f"{J['k']:.2f}", f"占用 {J['occ']:.1f}%"]]
    y = table(fig, 0.06, 0.822, rows, [0.155, 0.075, 0.30, 0.13], aligns=["l", "r", "l", "l"], size=7.4)

    fig.text(0.06, y - 0.018, "8.2 保证金与现金明细（按资金比例）", fontsize=10.5, weight="bold", va="top")
    rows = [["腿", "权重", "保证金率", "1x 占用", "×k 之后"]]
    for k in ORDER:
        rows.append([CN[k], f"{W[k] * 100:.0f}%", f"{J['margin_rate'][k] * 100:.0f}%",
                     f"{J['margin_use'][k] * 100:.2f}%", f"{J['margin_use'][k] * J['k'] * 100:.2f}%"])
    rows.append(["合计", "100%", "—", f"{J['occ1']:.2f}%", f"{J['occ']:.2f}%"])
    rows.append(["闲置现金", "—", "—", f"{100 - J['occ1']:.2f}%", f"{100 - J['occ']:.2f}%（年化 {J['cash_yield'] * 100:.1f}%）"])
    y = table(fig, 0.06, y - 0.046, rows, [0.17, 0.08, 0.10, 0.11, 0.13], aligns=["l", "r", "r", "r", "r"], size=7.2)

    fig.text(0.06, y - 0.018, "8.3 压力测试（如果市场变了）", fontsize=10.5, weight="bold", va="top")
    rows = [["情景", "结果", "应对"],
            ["波动翻倍（3.6% → 7.2%）", f"k_vol 降到 {c['vol_cap'] / (J['vol1'] / 100 * 2):.2f}，年化腰斩、回撤翻倍", "自动降杠杆（月度重算 k）"],
            ["卖方保证金上调 20%", "k_sv 从 2.18 降到 1.82", "次日减仓到新 k（config: trim_if_margin_hike 0.20）"],
            ["某腿连续亏损 10 天", "风险贡献失衡，超 45% 上限", "按 max_single_leg_share 降权，腾出的按比例给其它腿"],
            ["趋势腿回撤 −8%", "触发趋势刹车：仓位 ×0.5、持续 21 天", "内置（trend_brake），历史上触发 2.5% 的交易日"],
            ["极端日（组合单日 −1.5%）", "已接近历史最差（−1.0%~−1.2%）", "dd_throttle：−3% 减仓、−5% 再减"]]
    table(fig, 0.06, y - 0.046, rows, [0.24, 0.36, 0.36], aligns=["l", "l", "l"], size=7.2)
    pdf.savefig(fig)
    plt.close(fig)


def p9(pdf):
    fig = page("业绩明细：逐月、滚动 12 月、回撤表", "资金口径（k=2.18）", foot=FOOT)
    mon = J["monthly"]
    years = sorted({int(k2.split("-")[0]) for k2 in mon})
    M = np.full((len(years), 12), np.nan)
    for k2, v in mon.items():
        y2, m2 = k2.split("-")
        M[years.index(int(y2)), int(m2) - 1] = v
    ax = fig.add_axes([0.10, 0.560, 0.80, 0.28])
    im = ax.imshow(M, cmap="RdYlGn", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"{i + 1}月" for i in range(12)], fontsize=7)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years], fontsize=7.5)
    for i in range(len(years)):
        for j in range(12):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("逐月收益（%，资金口径）", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.02)
    cb.ax.tick_params(labelsize=6)

    fig.text(0.06, 0.500, "统计摘要", fontsize=10.5, weight="bold", va="top")
    r = D["ret"]
    rows = [["指标", "数值", "指标", "数值"],
            ["交易日数", f"{len(r)}", "月胜率", f"{J['portfolio']['win_month']:.0f}%"],
            ["正收益月", f"{int((r.resample('ME').sum() > 0).sum())} / {r.resample('ME').sum().size}",
             "日胜率", f"{J['portfolio']['win_day']:.0f}%"],
            ["最好月", f"{max(mon.values()):+.2f}%", "最差月", f"{min(mon.values()):+.2f}%"],
            ["滚动 12 月最低", f"{J['roll12_min']:.2f}%", "滚动 12 月最高", f"{J['roll12_max']:.2f}%"],
            ["Sharpe", f"{J['portfolio']['sharpe']:.2f}", "Calmar", f"{J['portfolio']['calmar']:.2f}"]]
    y = table(fig, 0.06, 0.472, rows, [0.13, 0.13, 0.15, 0.13], aligns=["l", "r", "l", "r"], size=7.2)

    fig.text(0.06, y - 0.016, "回撤最大的 5 段（资金口径）", fontsize=10.5, weight="bold", va="top")
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    ddser = dd.copy()
    eps, cur_min, start = [], 0.0, None
    for d, v in ddser.items():
        if v < 0 and start is None:
            start = d
        if v == 0 and start is not None:
            eps.append((start, d, ddser.loc[start:d].min()))
            start, cur_min = None, 0.0
        cur_min = min(cur_min, v)
    if start is not None:
        eps.append((start, ddser.index[-1], ddser.loc[start:].min()))
    eps = sorted(eps, key=lambda x: x[2])[:5]
    rows = [["开始", "修复", "幅度", "持续天数"]]
    for a, b, v in eps:
        rows.append([str(a.date()), str(b.date()), f"{v * 100:.2f}%", str((b - a).days)])
    table(fig, 0.06, y - 0.044, rows, [0.13, 0.13, 0.11, 0.12], aligns=["l", "l", "r", "r"], size=7.2)
    pdf.savefig(fig)
    plt.close(fig)


def p10(pdf):
    fig = page("相关性：六条腿为什么能拼在一起", "日收益相关（2022-08~2026-11）；越低越说明「分散是真的」", foot=FOOT)
    C = pd.DataFrame(J["corr"]).reindex(ORDER)[ORDER]
    ax = fig.add_axes([0.22, 0.48, 0.46, 0.33])
    im = ax.imshow(C.values, cmap="RdYlGn_r", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([CN[k] for k in ORDER], fontsize=7, rotation=30, ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([CN[k] for k in ORDER], fontsize=7)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("相关系数矩阵", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.03).ax.tick_params(labelsize=6)

    para(fig, 0.06, 0.430, [
        ("h", "读法"),
        ("p", f"① **卖方 ↔ 趋势 −0.23**：这是最有用的一对负相关 —— 商品大趋势年份（趋势赚）通常伴随波动率上升，"
              f"卖方反而难受；反之亦然。组合的「平稳感」主要来自这一对。"),
        ("p", f"② **买方腿（买跨式、价差）与所有腿都在 ±0.1 以内**：它们是纯增量分散，但容量小（买跨 10% 权重只贡献 1.2% 风险）。"),
        ("p", "③ **选股与其它腿几乎零相关（0.00~0.19）**：A 股 alpha 与商品/期权无关，是独立的一条线。"),
        ("p", "④ 注意：相关性会漂移。2022-2024 的「卖方↔趋势 −0.23」在 2025 年一度变成 −0.05，"
              "所以不能把负相关当成恒等式，只能当成「多数时候成立」。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p11(pdf):
    fig = page("运行手册：每天/每周/每月做什么", "这套组合是「规则驱动」，不是「每天看盘」", foot=FOOT)
    rows = [["频率", "动作", "工具/文件"],
            ["每日（收盘后）", "跑影子账本、追加对账日志、看告警", "start/7_收盘后.bat；portfolio.shadow_rec"],
            ["每日（盘前）", "卖方：单品种 ≤20%、总卖方 ≤30%、DTE≤7 强平；价差：核对 T-TS z 值是否穿越 ±1.0σ",
             "tf3ctl 盘前检查；portfolio/spread_legs.py"],
            ["每周", "趋势腿：检查是否有品种触发 2N 止损；买跨：检查 IV/RV 是否进入 <0.9 区间",
             "portfolio/build_trend_leg_v2.py；vol_long_full.py"],
            ["每月", "再平衡：权重偏离 >5pp 拉回；k 重算（波动/占用/卖方额度）；风险贡献检查（单腿 ≤45%）",
             "tf_leg_lab/_k_now.py；portfolio/final_portfolio.py"],
            ["每季", "复演回测（多年度四腿）、复核相关性是否漂移", "tf_leg_lab/ft4long.py"],
            ["每年", "2027 真样本外复跑（清单已写）+ 幸存者偏差折算复核", "doc/待办_2027样本外复跑.md"]]
    y = table(fig, 0.06, 0.878, rows, [0.13, 0.50, 0.33], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "告警阈值（超了必须动手，不是看看）", fontsize=10.5, weight="bold", va="top")
    rows = [["告警", "阈值", "动作"],
            ["单腿风险贡献", "> 45%", "降该腿权重，腾出的按比例分给其它腿"],
            ["权重漂移", "> 5pp", "月度再平衡拉回目标"],
            ["组合回撤", "−3% / −5%", "dd_throttle：期货 0.7/0.5、期权 0.8/0.5"],
            ["卖方单品种", "> 20% 或 DTE ≤ 7", "强平/减仓（五条纪律）"],
            ["趋势腿回撤", "−8%", "刹车：仓位 ×0.5、持续 21 天"],
            ["买跨腿 12 个月", "收益为负且回撤 > 年化", "降回 5%"],
            ["价差腿 |z|", "> 3.0σ", "止损（策略内置），并检查曲线是否发生制度性变化"]]
    y = table(fig, 0.06, y - 0.046, rows, [0.22, 0.16, 0.55], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "影子账本与对账", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.046, [
        ("p", "现在挂着 4 本影子账（`portfolio/shadow_*.json`）：V4 规则推荐、R1 逆波动、P1 固定权重、"
              "**推荐档 60/15/10/15（每日追加 reconcile_log.csv）**。实盘接入后，每天比「影子 vs 实盘」的差异："
              "差异 > 0.3%/月 就要查执行（滑点、漏单、保证金占用）。"),
        ("p", "终版配置（六腿）目前**还没挂影子账**，建议第一步先挂：`portfolio/final_portfolio.py` 已经能一键算出日频净值，"
              "把它接到 `start/postclose.py` 即可（1 小时工作量）。"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p12(pdf):
    fig = page("局限、待办与复现", "说清楚哪些数字不能信、哪些还没做", foot=FOOT)
    fig.text(0.06, 0.892, "局限（按重要性）", fontsize=10.5, weight="bold", va="top")
    rows = [["#", "局限", "影响"],
            ["1", "样本 4.2 年，且商品趋势处在顺风期", "趋势腿 20 年 Calmar 只有 0.84（不是 1.83）；按 20 年口径，组合 Calmar 约 3~3.5"],
            ["2", "买跨腿是右偏分布（胜率 35%）", "连续 12 个月没大行情就会小亏；必须按「保险费」记账"],
            ["3", "价差腿只有 1 条（T-TS）、单一品种对", "容量小（保证金 0.25%）；国债曲线若进入震荡，动量会失效"],
            ["4", "选股腿（cs）超额依赖中证1000 时点成分", "2022-08 之前的成分无法重建（无 index_weight 权限）"],
            ["5", "全市场回测存在 0.33~0.82pp/年 幸存者偏差", "对 cs 腿无影响（rebal 里 0 只退市股）；对全市场类研究要折算"],
            ["6", "成本模型是固定 bps（12bp/4bp/3bp）", "没建模冲击成本、涨跌停不可成交、整手取整"],
            ["7", "没接实盘", "paper 与 live 的滑点/成交差异是最大未知"]]
    y = table(fig, 0.06, 0.864, rows, [0.03, 0.42, 0.48], aligns=["r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "待办（按优先级）", fontsize=10.5, weight="bold", va="top")
    rows = [["优先级", "事项", "预期"],
            ["P0", "把终版六腿接进影子账本，与实盘并行 1 个月", "发现执行层差异"],
            ["P0", "config 里的 k / 风险上限接进盘前检查（自动算、自动拦）", "避免手工算错"],
            ["P1", "实盘 CTP 通道（券商侧）", "决定这套系统能否真正落地"],
            ["P1", "价差腿扩到 2~3 对（需先有结构性理由）", "分散单一品种风险"],
            ["P2", "2027 真样本外复跑（清单已在 doc/）", "判断微调/趋势是否只是一年运气"],
            ["P2", "冲击成本建模（按盘口深度）", "让小资金之外也成立"]]
    y = table(fig, 0.06, y - 0.046, rows, [0.08, 0.45, 0.30], aligns=["l", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.018, "复现（一条命令一个文件）", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.046, [
        ("p", "组合与资金层：`python -X utf8 -m portfolio.final_portfolio` → `portfolio/out/final/`"),
        ("p", "各腿：`portfolio/vol_long_full.py`（买跨）、`portfolio/spread_legs.py`（价差）、"
              "`portfolio/sector_trend.py`（板块趋势）、`portfolio/build_trend_leg_v2.py`（趋势半仓变体）"),
        ("p", "本报告：`python -X utf8 tf_leg_lab/final_portfolio_report.py`"),
        ("p", "配置：`portfolio/config.yaml` 的 `p0p1_2026_12_05` 档（权重 + k + 各项上限）"),
        ("p", "历史报告索引：`工作进度.md` §11.204~§11.214（四天的工作全部可追溯）"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_终版组合说明.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        leg_page(pdf, "逐腿说明①：期权卖方 + 期权套利", ["sv", "arb"], extra={
            "sv": "**赚什么钱**：卖 MO/IO/HO 等品种的宽跨式，收时间价值（IV 长期高于 RV 的那部分）。"
                  "**规则**：单品种 ≤20%、总卖方 ≤30% 资金、DTE ≤7 强平、标的走 3% 或浮亏 ≥100% 权利金止损。"
                  "**失效条件**：波动率暴涨 + 跳空（2022-03、2024-02 这种），此时该腿会一次性吃掉 2~3 个月收益 —— "
                  "所以必须配买跨式做尾部保险。",
            "arb": "**赚什么钱**：跨式/日历/对角套利，赚不同合约之间的定价偏差与基差收敛。"
                   "**规则**：保证金上限 65%、只做有交割逻辑的组合、单组最大亏损预先算清。"
                   "**失效条件**：流动性枯竭时无法平仓（近月），以及极端行情下 IV 曲面同时抬升导致双边亏损。"})
        leg_page(pdf, "逐腿说明②：中证1000 增强 + 商品趋势", ["cs", "trend"], extra={
            "cs": "**赚什么钱**：在 1000 只时点成分里选前 35%（缓冲带 80%、官方 signals + rev5 打分），"
                  "按复刻指数权重配仓，空 IM 做到 beta≈0，赚选股 alpha。**规则**：月度调仓、单边 12bp 成本、β 用过去 80 日估计。"
                  "**失效条件**：alpha 衰减（近年小盘 alpha 明显压缩）、IM 贴水转升水（对冲成本上升）。",
            "trend": "**赚什么钱**：27 个商品的海龟趋势（15/15 突破 + 2N 止损），按**板块等风险**配权"
                     "（7 个板块各 1/7，板块内 1/σ），目标 10% 波动。**规则**：月度重配、新品种（上市<2年）半仓、"
                     "回撤 −8% 刹车（仓位 ×0.5）。**失效条件**：长期震荡市（2023 年就是），此时该腿会连续小亏。"})
        leg_page(pdf, "逐腿说明③：买跨式保险 + 国债价差", ["volL", "spread"], extra={
            "volL": "**赚什么钱**：只在 IV < 0.9×RV20 时买 ATM 跨式（DTE 20~45），DTE≤7 平仓、浮盈 1.5× 止盈、浮亏 0.5× 止损。"
                    "**样本**：1,270 笔（2019-03~2026-11，逐日盯市）。**失效条件**：连续 12 个月没有大行情 → 持续小亏，"
                    "此时要按「保险费」而不是「收益来源」看它。",
            "spread": "**赚什么钱**：10 年−2 年国债价差的 120 日动量（波动归一，1.0σ 触发），持有多空组合。"
                      "**样本**：Sharpe 1.00、9 组参数 8 组为正。**失效条件**：曲线进入区间震荡（动量反复打脸）、"
                      "或国债期货流动性骤降。"})
        p8(pdf)
        p9(pdf)
        p10(pdf)
        p11(pdf)
        p12(pdf)
        pdf.infodict()["Title"] = "终版组合说明书 2026-12-05"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
