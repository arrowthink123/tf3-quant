"""四腿组合重算（cs 换成沪深300 + dslope5）：PDF 报告（2026-12-06）。

读 portfolio/out/cs300_switch/{result.json, nav_four.csv, legs_window.csv},
   cs500/out/cs300_{M,T}_daily.csv, portfolio/out/legs5_all.parquet
写 报告归档_20261206_四腿换300/00_四腿换300.pdf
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

O = BASE / "portfolio" / "out" / "cs300_switch"
ARC = BASE / "报告归档_20261206_四腿换300"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "四腿组合重算：cs 腿换成「沪深300 + dslope5」｜2026-12-06｜不构成投资建议"

R = json.loads((O / "result.json").read_text(encoding="utf-8"))
NAV = pd.read_csv(O / "nav_four.csv", index_col=0, parse_dates=True)
CN = {"cs_old": "旧：中证1000 buf80", "新·300 dslope5（月度）": "新：沪深300 dslope5（月度）",
      "新·300 dslope5（触发）": "新：沪深300 dslope5（触发 −0.5%）"}


def p1(pdf):
    fig = page("四腿组合换 cs 腿：资金年化 +0.85pp、Calmar 4.52 → 4.75",
               "同权重、同资金规则，只把「股指对冲」从中证1000 换成沪深300 + dslope5", foot=FOOT)
    f = R["four"]
    a = f["四腿 60/15/10/15｜cs_old"]["cap"]
    b = f["四腿 60/15/10/15｜新·300 dslope5（月度）"]["cap"]
    c = f["四腿 60/15/10/15｜新·300 dslope5（触发）"]["cap"]
    a2 = f["四腿 45/20/10/25｜cs_old"]["cap"]
    b2 = f["四腿 45/20/10/25｜新·300 dslope5（月度）"]["cap"]
    s0 = R["six"]["cs_old"]["cap"]
    s1 = R["six"]["新·300 dslope5（月度）"]["cap"]
    fig.text(0.06, 0.895, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.865, [
        ("p", f"**四腿 60/15/10/15**：资金年化 **{a['cagr']:.2f}% → {b['cagr']:.2f}%**，回撤 "
              f"{a['mdd']:.2f}% → {b['mdd']:.2f}%，**Calmar {a['calmar']:.2f} → {b['calmar']:.2f}**。"
              f"触发式版本收益更高（{c['cagr']:.2f}%）但回撤也更大（{c['mdd']:.2f}%），Calmar {c['calmar']:.2f} 反而更低。"),
        ("p", f"**四腿 45/20/10/25**（趋势更重的那版）：{a2['cagr']:.2f}% → {b2['cagr']:.2f}%，"
              f"Calmar {a2['calmar']:.2f} → {b2['calmar']:.2f}。"),
        ("p", f"**六腿终版**（55/10/10/10/10/5 + 国债价差）：{s0['cagr']:.2f}% → **{s1['cagr']:.2f}%**、"
              f"回撤 {s0['mdd']:.2f}% → {s1['mdd']:.2f}%、**Calmar {s0['calmar']:.2f} → {s1['calmar']:.2f}** —— "
              f"换 cs 的收益是全组合层面最明显的一次改进。"),
        ("p", "原因很简单：新的 cs 腿本身更强（对冲后年化 10.23% vs 5.35%），而且它与旧 cs 腿的相关只有 **−0.08**，"
              "等于用「另一套完全不相关的小盘以外 alpha」替掉了一条弱的腿。"),
    ], size=8.7, width=101)

    fig.text(0.06, 0.590, "四腿组合对照（2024-07-29~2026-11-18，559 个交易日）", fontsize=10.5, weight="bold", va="top")
    rows = [["配比 / cs 版本", "k", "占用", "资金年化", "波动", "回撤", "Calmar", "最大风险腿"]]
    for wname in ("四腿 60/15/10/15", "四腿 45/20/10/25"):
        for cname in ("cs_old", "新·300 dslope5（月度）", "新·300 dslope5（触发）"):
            v = f[f"{wname}｜{cname}"]
            p = v["cap"]
            top = list(v["risk"].items())[0]
            rows.append([f"{wname.split('｜')[0]}｜{CN[cname]}", f"{p['k']:.2f}", f"{p['occ']:.0f}%",
                         f"{p['cagr']:.2f}%", f"{p['vol']:.2f}%", f"{p['mdd']:.2f}%",
                         f"{p['calmar']:.2f}", f"{top[0]} {top[1]:.0f}%"])
    table(fig, 0.06, 0.562, rows, [0.30, 0.045, 0.055, 0.075, 0.065, 0.065, 0.065, 0.12],
          aligns=["l", "r", "r", "r", "r", "r", "r", "l"], size=6.9)

    fig.text(0.06, 0.300, "六腿终版（参考）", fontsize=10.5, weight="bold", va="top")
    rows = [["cs 版本", "资金年化", "波动", "回撤", "Calmar", "最大风险腿"]]
    for cname in ("cs_old", "新·300 dslope5（月度）", "新·300 dslope5（触发）"):
        v = R["six"][cname]
        p = v["cap"]
        top = list(v["risk"].items())[0]
        rows.append([CN[cname], f"{p['cagr']:.2f}%", f"{p['vol']:.2f}%", f"{p['mdd']:.2f}%",
                     f"{p['calmar']:.2f}", f"{top[0]} {top[1]:.0f}%"])
    table(fig, 0.06, 0.272, rows, [0.28, 0.10, 0.09, 0.09, 0.09, 0.14],
          aligns=["l", "r", "r", "r", "r", "l"], size=7.0)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("cs 腿本身：新腿是旧腿的 2 倍收益、1.3 倍波动、相关 −0.08",
               "旧：中证1000 官方成分 + buf80 + IM 对冲；新：沪深300 代理池 + dslope5 + IF 对冲", foot=FOOT)
    d = {m: pd.read_csv(BASE / "cs500/out" / f"cs300_{m}_daily.csv", index_col=0, parse_dates=True)
         for m in ("M", "T")}
    L = pd.read_parquet(BASE / "portfolio/out/legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    old = L["cs"].loc["2024-07-29":"2026-11-18"]

    fig.text(0.06, 0.892, "2.1 规则对照", fontsize=10.5, weight="bold", va="top")
    rows = [["", "旧 cs 腿", "新 cs 腿（月度）", "新 cs 腿（触发）"],
            ["股票池", "中证1000 官方时点成分（2,449 只）", "沪深300 代理池（市值前 300，585 只）", "同左"],
            ["打分", "官方 signals + rev5（3:1），缓冲带 80%", "**dslope5**（预测斜率的 20 日变化）".replace("**", ""), "同左"],
            ["选股/权重", "前 35% / 复刻指数权重", "前 35% / 市值权重，缓冲带 80%", "同左"],
            ["调仓", "月度", "月度", "触发：单日跑输 ≥0.5%"],
            ["对冲", "空 IM（β 中性、整手）", "空 IF（β 中性、整手）", "同左"]]
    y = table(fig, 0.06, 0.864, rows, [0.10, 0.27, 0.29, 0.22], aligns=["l", "l", "l", "l"], size=6.9)

    fig.text(0.06, y - 0.018, "2.2 表现（2024-07-29~2026-11-18）", fontsize=10.5, weight="bold", va="top")
    def st(r):
        r = pd.Series(r).dropna()
        eq = (1 + r).cumprod()
        yrs = len(r) / 252
        c = eq.iloc[-1] ** (1 / yrs) - 1
        m = float((eq / eq.cummax() - 1).min())
        yr = (1 + r).groupby(r.index.year).prod() - 1
        return c * 100, r.std() * np.sqrt(252) * 100, m * 100, c / abs(m), \
            " / ".join(f"{int(k)} {v * 100:+.1f}%" for k, v in yr.items())
    rows = [["口径", "年化", "波动", "MDD", "Calmar", "逐年"]]
    for lb, r in (("旧 cs（对冲后）", old),
                  ("新 cs 月度（多头）", d["M"]["long"]), ("新 cs 月度（对冲后）", d["M"]["total"]),
                  ("新 cs 触发（多头）", d["T"]["long"]), ("新 cs 触发（对冲后）", d["T"]["total"])):
        c, v, m, k, ys = st(r)
        rows.append([lb, f"{c:.2f}%", f"{v:.2f}%", f"{m:.2f}%", f"{k:.2f}", ys])
    y2 = table(fig, 0.06, y - 0.046, rows, [0.22, 0.085, 0.085, 0.085, 0.075, 0.28],
               aligns=["l", "r", "r", "r", "r", "l"], size=6.9)

    ax = fig.add_axes([0.10, y2 - 0.215, 0.42, 0.17])
    for r, col, lb in ((old, "#94a3b8", "旧 cs（1000 buf80）"),
                       (d["M"]["total"], "#0d9488", "新 cs（300 dslope5 月度）"),
                       (d["T"]["total"], "#1d4ed8", "新 cs（300 dslope5 触发）")):
        eq = (1 + r.dropna()).cumprod()
        ax.plot(eq.index, eq.values, lw=1.5, color=col, label=lb)
    ax.axhline(1, color="#333", lw=0.7, ls="--")
    ax.set_title("cs 腿净值（对冲后，1x）", fontsize=9.5)
    ax.legend(fontsize=6.8)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=6.8)

    para(fig, 0.56, y2 - 0.055, [
        ("h", "2.3 关键读法"),
        ("p", f"① **相关性 −0.08**：两条腿几乎不相关 —— 一个是 1000 的选股 + IM 对冲，"
              f"一个是 300 的选股 + IF 对冲。所以「换掉」比「叠加」更干净（叠加会稀释 10% 的额度）。"),
        ("p", "② **2026 年新腿回撤**：月度版 2026 年 −3.9%（触发版 +4.4%），说明 dslope5 在 2026 也有难受的时候，"
              "不是一直顺风。"),
        ("p", "③ 新腿波动 12.3%（旧 9.6%），所以在四腿里同样 10% 权重会贡献更多风险 —— 这也是 60/15/10/15 的 "
              "Calmar 只从 4.52 提到 4.75 的原因（收益涨了，风险也涨了）。"),
    ], size=8.2, width=44)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("四腿净值曲线：换 cs 之后，收益更高、回撤略深",
               "资金口径（各方案的 k 分别为 2.00 / 2.00 / 2.00），2024-07-29 起点 = 1.00", foot=FOOT)
    ax = fig.add_axes([0.09, 0.560, 0.84, 0.29])
    cols = {"四腿 60/15/10/15｜cs_old": ("#94a3b8", "60/15/10/15 · 旧 cs（1000）"),
            "四腿 60/15/10/15｜新·300 dslope5（月度）": ("#0d9488", "60/15/10/15 · 新 cs（300 月度）"),
            "四腿 60/15/10/15｜新·300 dslope5（触发）": ("#1d4ed8", "60/15/10/15 · 新 cs（300 触发）")}
    for k, (c, lb) in cols.items():
        if k in NAV.columns:
            ax.plot(NAV.index, NAV[k].values / NAV[k].iloc[0], lw=1.7, color=c, label=lb)
    ax.set_title("四腿净值（起点 1.00，资金口径）", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)

    ax2 = fig.add_axes([0.09, 0.330, 0.84, 0.17])
    for k, (c, lb) in cols.items():
        if k in NAV.columns:
            v = NAV[k] / NAV[k].cummax() - 1
            ax2.plot(NAV.index, v.values * 100, lw=1.2, color=c)
    ax2.set_title("回撤（%）", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=7)

    f = R["four"]
    fig.text(0.06, 0.300, "指标对照（资金口径）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "年化", "波动", "MDD", "Calmar", "Sharpe", "逐年"]]
    for k, (c, lb) in cols.items():
        v = f[k]["cap"]
        rows.append([lb, f"{v['cagr']:.2f}%", f"{v['vol']:.2f}%", f"{v['mdd']:.2f}%",
                     f"{v['calmar']:.2f}", f"{v['sharpe']:.2f}",
                     " / ".join(f"{y} {x:+.1f}%" for y, x in v["yearly"].items())])
    y = table(fig, 0.06, 0.272, rows, [0.26, 0.08, 0.08, 0.08, 0.075, 0.07, 0.28],
              aligns=["l", "r", "r", "r", "r", "r", "l"], size=7.0)
    para(fig, 0.06, y - 0.014, [
        ("p", "读法：三年里两条曲线在 2024-2025 几乎重叠（新 cs 略强），差距主要出现在 2026 年 —— "
              "新 cs 月度在 2026 是 −3.9%，但旧 cs 是 +5.9%（含 IM 基差），所以 2026 年反而是旧腿更稳。"
              "**这提醒一件事：换腿的增益不是「每年都更好」，而是「长期更强 + 不相关」。**"),
    ], size=8.4, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    _f = R["four"]
    _o = _f["四腿 60/15/10/15｜cs_old"]["risk"].get("cs", 0)
    _m = _f["四腿 60/15/10/15｜新·300 dslope5（月度）"]["risk"].get("cs", 0)
    _t = _f["四腿 60/15/10/15｜新·300 dslope5（触发）"]["risk"].get("cs", 0)
    fig = page(f"风险预算变化：cs 从 {_o:.0f}% 升到 {_m:.0f}%（触发版 {_t:.0f}%，已破 45% 上限）",
               "换腿后组合的风险结构改变，需要重算权重上限", foot=FOOT)
    f = R["four"]
    keys = [("四腿 60/15/10/15｜cs_old", "旧 cs"), ("四腿 60/15/10/15｜新·300 dslope5（月度）", "新 cs（月度）"),
            ("四腿 60/15/10/15｜新·300 dslope5（触发）", "新 cs（触发）")]
    fig.text(0.06, 0.892, "4.1 风险贡献（Euler 分解，1x）", fontsize=10.5, weight="bold", va="top")
    rows = [["方案", "卖方", "套利", "选股", "趋势", "最大腿"]]
    for k, lb in keys:
        v = f[k]["risk"]
        rows.append([lb, f"{v.get('sv', 0):.0f}%", f"{v.get('arb', 0):.0f}%",
                     f"{v.get('cs', 0):.0f}%", f"{v.get('trend', 0):.0f}%",
                     f"{max(v, key=v.get)} {max(v.values()):.0f}%"])
    y = table(fig, 0.06, 0.864, rows, [0.20, 0.09, 0.09, 0.09, 0.09, 0.16],
              aligns=["l", "r", "r", "r", "r", "l"], size=7.2)

    ax = fig.add_axes([0.10, 0.520, 0.40, 0.22])
    labels = ["旧 cs", "新 cs 月度", "新 cs 触发"]
    csr = [f[keys[0][0]]["risk"].get("cs", 0), f[keys[1][0]]["risk"].get("cs", 0), f[keys[2][0]]["risk"].get("cs", 0)]
    tr = [f[keys[0][0]]["risk"].get("trend", 0), f[keys[1][0]]["risk"].get("trend", 0), f[keys[2][0]]["risk"].get("trend", 0)]
    x = np.arange(3)
    ax.bar(x - 0.19, csr, width=0.36, color="#1d4ed8", label="选股 cs")
    ax.bar(x + 0.19, tr, width=0.36, color="#0d9488", label="趋势 trend")
    ax.axhline(45, color="#c0392b", ls="--", lw=1, label="45% 上限")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("两条大风险腿的占比（%）", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25, axis="y")
    ax.tick_params(labelsize=7)

    para(fig, 0.55, 0.735, [
        ("h", "4.2 结论与调整"),
        ("p", f"① cs 腿换成 300 版后，风险贡献从 **{csr[0]:.0f}% 升到 {csr[1]:.0f}%**（触发版 {csr[2]:.0f}%）—— "
              f"因为它波动更高（12.3% vs 9.6%）。按「单腿 ≤45%」的硬约束，**还没破线，但离得很近**。"),
        ("p", "② 若后续把 cs 权重从 10% 提到 15%，触发版会直接破 45% → 所以**权重先不动，观察 3 个月**。"),
        ("p", "③ 换腿后「趋势 + 选股」两者合计仍占 ~75% 风险，说明这套组合的主要风险来源没变，"
              "变的只是「选股这条腿更有效率」。"),
    ], size=8.2, width=46)
    fig.text(0.06, 0.372, "4.3 落地清单", fontsize=10.5, weight="bold", va="top")
    rows = [["动作", "建议", "理由"],
            ["四腿的 cs 腿换成 300 + dslope5（月度）", "做（先挂影子）", "Calmar 4.52→4.75、年化 +0.85pp；与旧腿相关 −0.08"],
            ["用触发式调仓", "暂不做", "收益更高（12.14%）但回撤更深（−2.93%），Calmar 反而低（4.14）"],
            ["cs 权重从 10% 提高", "暂不做", "风险贡献已到 40%，再加会破 45% 上限"],
            ["六腿终版同步替换", "做", "Calmar 5.26→6.82、年化 +0.94pp、回撤更浅"],
            ["旧 cs 腿是否保留", "保留（研究口径）", "它与新腿相关 −0.08，未来可做「两条各 5%」的分散版本"]]
    table(fig, 0.06, 0.344, rows, [0.26, 0.13, 0.47], aligns=["l", "l", "l"], size=7.0)
    pdf.savefig(fig)
    plt.close(fig)


def p5(pdf):
    fig = page("局限与复现", "这份结论有多可信、还差什么", foot=FOOT)
    fig.text(0.06, 0.892, "局限", fontsize=10.5, weight="bold", va="top")
    rows = [["#", "局限", "影响"],
            ["1", "样本只有 2.4 年（2024-07~2026-11），且 2026 年是最强的一段", "换腿的增益有相当部分来自 2026；2027 年要复跑"],
            ["2", "沪深300 用「市值前 300」代理池，不是官方成分", "若用官方成分，结果可能更好也可能更差（代理池含次新股/风格偏差）"],
            ["3", "dslope5 是搜索 100+ 组合后挑出来的", "存在过拟合风险；本文用「三年全正」筛过一遍，但仍是样本内"],
            ["4", "对冲用 IF 主力连续（后复权）", "真实换月/基差会让对冲腿收益偏离 1~2pp/年"],
            ["5", "组合权重 60/15/10/15 未因换腿重新优化", "换腿后最优权重可能不同（本文只做「同权重替换」的对照）"],
            ["6", "回测成本按单边 12bp + 触发式 44~66 次调仓", "实盘冲击成本若更高，增益会被吃掉一部分"]]
    y = table(fig, 0.06, 0.864, rows, [0.03, 0.45, 0.45], aligns=["r", "l", "l"], size=7.2)

    fig.text(0.06, y - 0.020, "复现", fontsize=10.5, weight="bold", va="top")
    para(fig, 0.06, y - 0.048, [
        ("p", "① `python -X utf8 -m cs500.leg300` —— 造新 cs 腿（沪深300 + dslope5 + IF 对冲，月度/触发两版）"),
        ("p", "② `python -X utf8 -m portfolio.cs300_switch` —— 四腿/六腿两种组合的替换对照"),
        ("p", "③ `python -X utf8 tf_leg_lab/four_leg300_report.py` —— 出这份 PDF"),
        ("h", "一句话总结"),
        ("p", f"把四腿里的股指对冲从「中证1000 + buf80」换成「沪深300 + dslope5」，"
              f"资金年化 {R['four']['四腿 60/15/10/15｜cs_old']['cap']['cagr']:.2f}% → "
              f"{R['four']['四腿 60/15/10/15｜新·300 dslope5（月度）']['cap']['cagr']:.2f}%、"
              f"Calmar {R['four']['四腿 60/15/10/15｜cs_old']['cap']['calmar']:.2f} → "
              f"{R['four']['四腿 60/15/10/15｜新·300 dslope5（月度）']['cap']['calmar']:.2f}；"
              f"六腿终版更明显（Calmar {R['six']['cs_old']['cap']['calmar']:.2f} → "
              f"{R['six']['新·300 dslope5（月度）']['cap']['calmar']:.2f}）。"
              f"**值得做，但先挂影子账、cs 权重先不动。**"),
    ], size=8.6, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_四腿换300.pdf"
    with PdfPages(out) as pdf:
        p1(pdf)
        p2(pdf)
        p3(pdf)
        p4(pdf)
        p5(pdf)
        pdf.infodict()["Title"] = "四腿组合换 cs 腿（沪深300 + dslope5）2026-12-06"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
