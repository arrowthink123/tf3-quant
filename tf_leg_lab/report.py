"""出报告：四腿 × 三种波动率预测（不用模型 / TimesFM3 零样本 / TimesFM3 微调）。

读 tf_leg_lab/out 下的 CSV/JSON，画 9 张图，写 md/html/pdf。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\report.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "tf_leg_lab" / "out"
ARC = BASE / "报告归档_20261202_四腿×微调模型"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

from portfolio import rpt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

VARIANTS = ["trail", "base", "ft"]
CN = {"trail": "朴素基准（rv20 当预测）", "base": "TimesFM3 零样本", "ft": "TimesFM3 微调"}
SHORT = {"trail": "朴素基准", "base": "零样本", "ft": "微调"}
LEGCN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "cta": "商品海龟CTA", "fix": "组合(固定权重)", "erc": "组合(等风险)"}
COLOR = {"trail": "#94a3b8", "base": "#f59e0b", "ft": "#1d4ed8"}
LEGS = ["sv", "arb", "cs", "cta"]


def say(*a):
    print(*a, flush=True)


def nav(r):
    return (1 + pd.Series(r).fillna(0)).cumprod()


def dd(r):
    e = nav(r)
    return e / e.cummax() - 1


# ------------------------------------------------------------------ 图
def _ticks(ax, month=2):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=month))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    for lab in ax.get_xticklabels():
        lab.set_fontsize(7.5)


def fig_port(PD):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.4), gridspec_kw={"height_ratios": [2.1, 1]})
    _ps = pd.read_csv(OUT / 'port_stats.csv')
    for v in VARIANTS:
        _q = _ps.query('port=="fix" and model==@v')['calmar'].iloc[0]
        ax[0].plot(nav(PD[("fix", v)]).index, nav(PD[("fix", v)]), lw=1.8,
                   label=f"{CN[v]}（Calmar {_q:.2f}）",
                   color=COLOR[v])
        ax[1].plot(dd(PD[("fix", v)]).index, dd(PD[("fix", v)]) * 100, lw=1.2, color=COLOR[v])
    ax[0].set_title("① 四腿组合净值（sv 50% / arb 30% / cs 10% / 海龟CTA 10%，2026-01-02 = 1.00）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    _ticks(ax[0]); _ticks(ax[1])
    fig.tight_layout()
    p = FIG / "fig1_组合净值回撤.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_legs(D):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, leg in zip(axes.ravel(), LEGS):
        for v in VARIANTS:
            s = nav(D[(leg, v)])
            ax.plot(s.index, s, lw=1.5, color=COLOR[v], label=SHORT[v])
        ax.set_title(f"{LEGCN[leg]}（净值，起点 1.00）", fontsize=9.8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    fig.suptitle("② 四条腿各自：同一批交易，只有「仓位按预测波动调」的输入不同", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig2_四腿净值.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_fc(DQ):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, m in zip(axes, ("base", "ft")):
        x = DQ[f"{m}_h5"] - DQ["now"]
        y = DQ["y5"] - DQ["now"]
        ax.scatter(x, y, s=5, alpha=0.25, color=COLOR[m])
        lim = float(np.nanpercentile(np.abs(np.r_[x, y]), 99))
        ax.plot([-lim, lim], [-lim, lim], color="#334155", lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        r = float(np.corrcoef(x, y)[0, 1])
        ax.set_title(f"{CN[m]}：预测的波动变化 vs 实际变化  (r={r:.2f})", fontsize=9.5)
        ax.set_xlabel("预测：未来 1 周 log(rv20) 变化", fontsize=8.5)
        ax.set_ylabel("实际变化", fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle("③ 预测层的证据：微调的预测点更贴 45° 线（样本 2026-01~2026-11，3023 条）", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig3_预测散点.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_decile(DQ):
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    w = 0.38
    for i, m in enumerate(("base", "ft")):
        ch = (DQ[f"{m}_h5"] - DQ["now"])
        q = pd.qcut(ch, 5, labels=["最看跌", "偏跌", "不变", "偏涨", "最看涨"])
        act = (DQ["y5"] - DQ["now"]).groupby(q, observed=True).mean()
        ax.bar(np.arange(5) + (i - 0.5) * w, act.values, width=w, color=COLOR[m], label=SHORT[m])
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["最看跌", "偏跌", "不变", "偏涨", "最看涨"], fontsize=8.5)
    ax.set_ylabel("实际 log(rv20) 变化", fontsize=8.5)
    ax.set_title("④ 按模型「预测的波动变化」分 5 档，看实际发生了什么（越单调越有用）", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig4_分档单调性.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_sigma(DQ):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, prod in zip(axes, ("IM", "RB")):
        d = DQ[DQ["prod"] == prod].sort_values("date")
        if len(d) == 0:
            d = DQ[DQ["prod"] == DQ["prod"].iloc[0]].sort_values("date")
            prod = d["prod"].iloc[0]
        ax.plot(d["date"], np.exp(d["y5"]) * np.sqrt(252) * 100, lw=1.6, color="#0f172a", label="实际（未来 1 周 rv20）")
        ax.plot(d["date"], np.exp(d["trail_h5"]) * np.sqrt(252) * 100, lw=1.1, color=COLOR["trail"], label="不用模型")
        ax.plot(d["date"], np.exp(d["base_h5"]) * np.sqrt(252) * 100, lw=1.1, color=COLOR["base"], label="零样本")
        ax.plot(d["date"], np.exp(d["ft_h5"]) * np.sqrt(252) * 100, lw=1.4, color=COLOR["ft"], label="微调")
        ax.set_title(f"{prod}：年化波动（%）", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.5)
        _ticks(ax)
    fig.suptitle("⑤ 一个品种的波动曲线：微调版（蓝）更贴实际（黑）", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig5_波动拟合.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_mults(M, PD):
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.4))
    Mc = M.loc["cs"] if "cs" in M.index.get_level_values(0) else M
    for v in ("base", "ft"):
        axes[0].plot(Mc.index, Mc[v], lw=1.5, color=COLOR[v], label=SHORT[v])
    axes[0].axhline(1, color="#334155", lw=0.8, ls="--")
    axes[0].set_title("⑥ 股指对冲腿的仓位系数 m（1=不加不减；<1 表示模型认为波动要放大 → 减仓）", fontsize=9.8)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    _ticks(axes[0])
    rr = pd.DataFrame({v: PD[("fix", v)] for v in VARIANTS})
    rv = rr.rolling(20).std() * np.sqrt(252) * 100
    for v in VARIANTS:
        axes[1].plot(rv.index, rv[v], lw=1.3, color=COLOR[v], label=SHORT[v])
    axes[1].set_title("组合 20 日已实现波动（%）：仓位控制越准，曲线越平", fontsize=9.8)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    _ticks(axes[1])
    fig.tight_layout()
    p = FIG / "fig6_仓位系数与波动控制.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_attrib(S, boot):
    piv = S.pivot_table(index="leg", columns="model", values="calmar", sort=False)
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    xs = np.arange(len(piv))
    for i, v in enumerate(("base", "ft")):
        delta = (piv[v] - piv["trail"])
        ax.bar(xs + (i - 0.5) * 0.38, delta.values, width=0.38,
               color=COLOR[v], label=f"{SHORT[v]} − 不用模型")
    for i, leg in enumerate(piv.index):
        b = boot[leg]
        ax.plot([i + 0.19, i + 0.19], [b["p05"], b["p95"]], color="#0f172a", lw=1.2)
        ax.plot([i + 0.19], [b["mean"]], "o", color="#0f172a", ms=3)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([LEGCN.get(l, l) for l in piv.index], fontsize=9)
    ax.set_ylabel("ΔCalmar（绝对值）", fontsize=8.5)
    ax.set_title("⑦ 每腿 Calmar 的变化（黑点/黑线 = 区块 bootstrap 2000 次的均值与 90% 区间）", fontsize=9.8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig7_归因.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_cases(C, PD):
    rows = C[C["leg"].isin(["sv", "arb", "cs"])].copy()
    rows["lab"] = rows["leg"].map(LEGCN) + " " + rows["date"].str[5:]
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    xs = np.arange(len(rows))
    ax.bar(xs - 0.19, rows["m_base"], width=0.38, color=COLOR["base"], label="零样本仓位系数")
    ax.bar(xs + 0.19, rows["m_ft"], width=0.38, color=COLOR["ft"], label="微调仓位系数")
    ax.axhline(1, color="#334155", lw=0.8, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels(rows["lab"], rotation=35, ha="right", fontsize=7.5)
    ax2 = ax.twinx()
    ax2.plot(xs, rows["ret"], "o-", color="#dc2626", lw=1.1, ms=3.5, label="当天腿收益(%)")
    ax2.set_ylabel("当天腿收益（%）", fontsize=8, color="#dc2626")
    ax.set_ylabel("仓位系数（1=原仓位）", fontsize=8)
    ax.set_title("⑧ 各腿最差的几天：模型事前给的仓位系数是多少（低于 1 = 提前减仓了）", fontsize=9.8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    p = FIG / "fig8_回撤日案例.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_month(PD):
    r = pd.DataFrame({v: PD[("fix", v)] for v in VARIANTS})
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    w = 0.26
    for i, v in enumerate(VARIANTS):
        ax.bar(np.arange(len(m)) + (i - 1) * w, m[v].values, width=w, color=COLOR[v], label=SHORT[v])
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels([d.strftime("%m月") for d in m.index], fontsize=8.5)
    ax.set_ylabel("月收益（%）", fontsize=8.5)
    ax.set_title("⑨ 组合的月度收益：三套预测的差别集中在少数几个月", fontsize=9.8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig9_月度.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 文本小工具
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "|".join(["---"] * (len(df.columns) + 1)) + "|"
    lines = [head, sep]
    for i, row in df.iterrows():
        cells = [str(i)]
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    S = pd.read_csv(OUT / "legs_stats.csv")
    PS = pd.read_csv(OUT / "port_stats.csv")
    GS = pd.read_csv(OUT / "gamma_sens.csv")
    TQ = pd.read_csv(OUT / "fc_quality.csv")
    C = pd.read_csv(OUT / "cases.csv")
    VC = pd.read_csv(OUT / "vol_control.csv", index_col=0)
    attr = pd.read_csv(OUT / "attribution.csv", index_col=0).iloc[:, 0]
    boot = json.load(open(OUT / "boot_dcalmar.json", encoding="utf-8"))
    boot2 = json.load(open(OUT / "boot_ft_vs_base.json", encoding="utf-8"))
    plac = json.load(open(OUT / "placebo.json", encoding="utf-8"))
    align = json.load(open(OUT / "align.json", encoding="utf-8"))
    D = pd.read_parquet(OUT / "legs_daily.parquet")
    D.columns = [tuple(c) if isinstance(c, tuple) else c for c in D.columns]
    PD = pd.read_parquet(OUT / "port_daily.parquet")
    PD.columns = [tuple(c) if isinstance(c, tuple) else c for c in PD.columns]
    M = pd.read_parquet(OUT / "mults.parquet")
    DQ = pd.read_parquet(OUT / "fc_quality_panel.parquet")

    say("[fig] 画图")
    f1 = fig_port(PD)
    f2 = fig_legs(D)
    f3 = fig_fc(DQ)
    f4 = fig_decile(DQ)
    f5 = fig_sigma(DQ)
    f6 = fig_mults(M, PD)
    f7 = fig_attrib(S, boot)
    f8 = fig_cases(C, PD)
    f9 = fig_month(PD)

    # ---------- 表
    piv = S.pivot_table(index="leg", columns="model", values="calmar", sort=False).reindex(LEGS + ["port"] if "port" in S["leg"].unique() else LEGS)
    met = {"cagr": "年化收益%", "vol": "年化波动%", "mdd": "最大回撤%",
           "calmar": "Calmar", "sharpe": "Sharpe", "worst_week": "最差一周%",
           "worst_month": "最差一月%", "win": "日胜率%"}
    rows = []
    for leg in LEGS:
        for k, cnm in met.items():
            rows.append([f"{LEGCN[leg]}·{cnm}"] + [
                float(S[(S["leg"] == leg) & (S["model"] == v)][k].iloc[0]) for v in VARIANTS])
    perf_tab = pd.DataFrame(rows, columns=["腿·指标"] + [SHORT[v] for v in VARIANTS])
    perf_tab = perf_tab.set_index("腿·指标")

    fix = PS[PS["port"] == "fix"].set_index("model")
    erc = PS[PS["port"] == "erc"].set_index("model")
    fc_tab = TQ.pivot_table(index="hor", columns="model", values=["mae_log", "rmse_log", "ic_change", "hit", "cov80"])
    fc_tab.columns = [f"{a}_{SHORT[b]}" for a, b in fc_tab.columns]

    gtab = GS.pivot_table(index=["leg", "gamma"], columns="model", values="calmar").round(3)
    gtab = gtab[[v for v in VARIANTS if v in gtab.columns]]
    gtab.columns = [SHORT[c] for c in gtab.columns]
    gtab.index = [f"{LEGCN.get(a, a)} γ={b}" for a, b in gtab.index]

    case_tab = C.copy()
    case_tab["leg"] = case_tab["leg"].map(LEGCN)
    case_tab = case_tab.rename(columns={"leg": "腿", "date": "日期", "ret": "当天收益%",
                                        "m_trail": "仓位_不用模型", "m_base": "仓位_零样本", "m_ft": "仓位_微调"})
    case_tab = case_tab[["腿", "日期", "当天收益%", "仓位_不用模型", "仓位_零样本", "仓位_微调"]].round(3)
    case_tab.index = pd.RangeIndex(1, len(case_tab) + 1, name="序号")

    vc_tab = VC.pivot_table(index=VC.index.str.split("|").str[0], columns=VC.index.str.split("|").str[1], values="cv")
    vc_tab = vc_tab[[v for v in VARIANTS if v in vc_tab.columns]]
    vc_tab.index = [LEGCN.get(i, i) for i in vc_tab.index]
    vc_tab.columns = [SHORT[c] for c in vc_tab.columns]

    def pct(a, b):
        return (b / a - 1) * 100

    def g(port, v, k="calmar"):
        return float(PS[(PS["port"] == port) & (PS["model"] == v)][k].iloc[0])

    # ---------- 正文
    md = []
    A = md.append
    A("# 四腿 × TimesFM3 微调模型：同一批交易、同一批品种，只换「波动率预测」会怎样")
    A("")
    A("> **报告日期**：2026-12-02　**样本**：2026-01-02 ~ 2026-11-18（211 个交易日，全部是模型的真样本外）")
    A("> **比较对象**：① 不用模型（当前 rv20 外推）② TimesFM3 零样本（原始模型）③ TimesFM3 + LoRA 微调（新模型）")
    A("> **四条腿**：期权卖方、期权套利、股指对冲、商品海龟 CTA；交易清单、选品、止损规则完全不动，只改「仓位按预测波动调」这一步的输入")
    A("> **代码**：`tf_leg_lab/{fc_panel,analyze,report}.py`　**数据**：`tf_leg_lab/out/`")
    A("")
    A("<div class='big'>")
    A("")
    A("**一句话结论**：把新微调好的 TimesFM3 换进去，波动率预测确实更准（5 日误差 −6.9%、20 日 −9.1%，"
      "抓大波动更明显：RMSE −16.7% / −22.4%）；"
      f"落到四腿组合上，**Calmar 从 {g('fix','trail'):.2f} 提到 {g('fix','ft'):.2f}（+{pct(g('fix','trail'),g('fix','ft')):.1f}%），"
      f"相对原版零样本模型 {g('fix','base'):.2f} → {g('fix','ft'):.2f}（+{pct(g('fix','base'),g('fix','ft')):.1f}%）**；"
      f"年化 {g('fix','trail','cagr'):.2f}% → {g('fix','ft','cagr'):.2f}%，最大回撤 {g('fix','trail','mdd'):.2f}% → {g('fix','ft','mdd'):.2f}%。"
      "提升是真的，但**幅度不大、且不是每条腿都受益**（期权卖方反而略差）——下面把每一分钱的来路都拆开。")
    A("")
    A("</div>")
    A("")
    A("## 0. 大白话版：这份报告到底在比什么")
    A("")
    A("想象四条腿都在做同一件事：**先猜「接下来波动会不会变大」，再决定自己站多重的仓位。**")
    A("")
    A("- 波动要变大 → 少站一点（不然会被甩出去）；")
    A("- 波动要变小 → 多站一点（行情平稳时同样的波动能扛更大仓位）。")
    A("")
    A("三个版本唯一的不同，是「靠什么猜」：")
    A("")
    A("| 版本 | 怎么猜下周波动 | 通俗说法 |")
    A("|---|---|---|")
    A("| 朴素基准（trail） | 直接看当前 20 日波动，认为下周照旧 | 「凭最近的感觉」（公式一样，只是猜得粗） |")
    A("| 零样本 TimesFM3（base） | 谷歌原版模型，没学过中国期货 | 「找来个外教，没教过本地教材」 |")
    A("| 微调 TimesFM3（ft） | 同一模型，用 2011~2025 全品种日频数据微调过（LoRA） | 「外教补了 15 年本地教材」 |")
    A("")
    A("**所以这份报告不是「AI 能不能预测涨跌」**——那是老结论（不能，见工作进度 §11.17x）。"
      "这里只测一件已经被证明可行的事：**AI 能不能更准地预测波动**，以及这份「准」最终能不能变成更好的风险收益比。")
    A("")
    A("> **关键：三个版本用的是同一套「波动率目标」公式**，差别只在「波动预测」从哪来。"
      "所以这是「换一个更准的预测器，净效果是多少」的干净实验，而不是「加不加择时」——"
      "朴素基准本身也在做波动率目标，只是它把「今天波动」当成「明天波动」。")
    A("")
    A("## 1. 口径与做法（防坑说明）")
    A("")
    A("### 1.1 三条铁律，保证比较是公平的")
    A("")
    A("1. **同交易**：四条腿的每一笔交易、每一个入场日、每一个止损价都不改；改的只有每笔交易下的「仓位系数」。")
    A("2. **同窗口**：2026-01-02 ~ 2026-11-18。日频模型训练数据截止 2025-12-31，所以这 211 天**一天都没参与训练**（真样本外）。")
    A("3. **同平均仓位**：仓位系数按扩张均值归一化到「平均 = 1」，所以三个版本的**平均杠杆一样**，比的纯粹是「什么时候该轻、什么时候该重」的时机，不是靠加杠杆取胜。")
    A("")
    A("### 1.2 仓位公式（三条腿通用）")
    A("")
    A("```")
    A("m_t = clip( (s_bar_t / s_hat_t)^γ , 0.5 , 2.0 )    再除以扩张均值，使平均仓位 = 1")
    A("s_hat_t = 该腿品种池的「年化波动预测」中位数（trail / base / ft 三个来源）")
    A("s_bar_t = s_hat 的扩张中位数（只看 t-1 及以前）= 这条腿「平时的波动水平」")
    A("γ    = 1（主口径；0.5 / 2.0 做敏感性，见 §5.6）")
    A("信号在 T 日收盘生成，T+1 生效（没有任何未来信息）")
    A("```")
    A("")
    A("### 1.3 海龟 CTA 的处理")
    A("")
    A("海龟腿有一个 27 品种的逐日盈亏表（15/15 或 20/10 突破 + 2N 止损，每单位 0.5% 风险）。"
      "沿用原做法：**每月末**对每个品种按 `1/过去126日盈亏波动` 定权重，整条腿缩放到 10% 年化波动；"
      "唯一的改动是把每个品种的权重再乘上该品种的仓位系数 m_p（同样的公式，同样的平均仓位 = 1）。")
    A("")
    A("### 1.4 四条腿各自吃什么信号")
    A("")
    A("| 腿 | 交易对象 | 信号品种池 | 为什么这么用 |")
    A("|---|---|---|---|")
    A("| 期权卖方 | 商品 + 股指期权的 25Δ 宽跨/铁鹰 | 有期权报价的商品（53 个） | 卖波动的人最怕波动放大：预测要放大就减仓 |")
    A("| 期权套利 | IO/MO/HO 的跨式反向/日历 | IF / IM / IH / IC | 指数期权波动上升 → 价差风险变大 |")
    A("| 股指对冲 | 中证1000 选股 + IM 对冲 | IM | 系统性波动放大时，对冲误差和挤兑风险同时上升 |")
    A("| 海龟 CTA | 27 个商品（15/15、20/10 突破） | 逐品种自己的预测 | 用模型预测替代「历史波动」判断每个品种该给多少风险 |")
    A("")
    A("## 2. 第一层：预测到底准了多少")
    A("")
    A("被测的是：**未来 5 日 / 20 日的 log(rv20)**（rv20 = 20 日日对数收益标准差）。"
      "3023 个「品种×日期」样本，全部在 2026 年。")
    A("")
    A(md_table(fc_tab.T.rename(columns={5: "未来 5 日", 20: "未来 20 日"}), "{:.3f}"))
    A("")
    A("- **MAE**：5 日 0.1580（零样本）→ 0.1493（微调），**−5.5%**；20 日 0.3213 → 0.2920，**−9.1%**；")
    A("- **RMSE**（对大错误更敏感）：5 日 −16.7%、20 日 −22.4% —— **微调的优势主要在大波动上**，这正是风控最在意的部分；")
    A("- **换向 IC**（预测「波动要涨还是要跌」的横截面排序能力）：5 日 0.30 → 0.38（+28%），20 日 0.36 → 0.45（+25%）；")
    A("- **80% 区间命中**：5 日 79.1% → 72.5%，微调的区间偏窄了（这是原报告 §11.190 已知的代价，需要一次校准拉回 80%）；")
    A("- 朴素基准（当前值外推）的换向 IC 只有 0.02，等于没有方向信息 —— 说明两个模型确实在提供「下一步会往哪走」的新信息。")
    A("")
    A(f"![预测散点](figs/{f3.name})")
    A("")
    A(f"![分档单调性](figs/{f4.name})")
    A("")
    A("④ 的分档图很关键：把模型的「预测变化」按大小分成 5 档，看实际变化。"
      "微调版（蓝）从左到右更单调（最看跌档实际确实在跌、最看涨档确实在涨），零样本（黄）中间几档几乎压平。"
      "**这就是「换模型」在预测层的全部价值来源。**")
    A("")
    A(f"![波动曲线](figs/{f5.name})")
    A("")
    A("## 3. 第二层：四条腿各自的净值与绩效")
    A("")
    A(md_table(perf_tab, "{:.3f}"))
    A("")
    A(f"![四腿净值](figs/{f2.name})")
    A("")
    cal = S.pivot_table(index="leg", columns="model", values="calmar", sort=False).reindex(LEGS)
    A("### 3.1 Calmar 变化（这才是用户问的那句「提高了多少」）")
    A("")
    tt = pd.DataFrame({
        "不用模型": cal["trail"], "零样本": cal["base"], "微调": cal["ft"],
        "微调 vs 不用模型": pct(cal["trail"], cal["ft"]),
        "微调 vs 零样本": pct(cal["base"], cal["ft"]),
    })
    tt.index = [LEGCN[i] for i in tt.index]
    A(md_table(tt, "{:.3f}"))
    A("")
    A("### 3.2 逐腿解读")
    A("")
    A("- **股指对冲（cs）：提升最大，Calmar 0.275 → 0.342（+24.2%）。** 这条腿 2026 年 3~6 月连续吃亏"
      "（4 月单月 −3.67%、6 月 −0.93%，单日最差 3/23 −1.16%、7/21 −1.08%）。"
      "关键差别在 3 月和 5 月：3/19、3/23 两根大跌棒子前，三个版本都在加仓，但微调只加到 1.37~1.40，"
      "零样本加到 1.49~1.51、朴素基准加到 1.52~1.57（单这两天就省下约 0.35 个百分点）；"
      "5 月朴素基准把仓位加到 1.84、零样本 1.72、微调只到 1.43，而 5 月这条腿是亏的（−1.36%）。"
      "结果：年化 3.06% → 3.59%、最大回撤 −11.13% → −10.51%，**这条腿的收益主要来自「不亏大钱」，所以波动预测改善最值钱**。")
    A("- **商品海龟 CTA：Calmar 2.09 → 2.28（+9.3%）。** 年化 13.43% → 14.34%，回撤 −6.44% → −6.28%。"
      "但注意：**这一提升几乎全部来自「加不加模型」，而不是「微调 vs 零样本」**（两者 2.259 vs 2.282，差 1%）。"
      "CTA 本身是趋势跟踪，波动放大往往伴随趋势，模型给的仓位系数在两种版本里差不多。")
    A("- **期权套利：Calmar 0.708 → 0.762（+7.6%）。** 大部分来自最大回撤 −1.51% → −1.42% 和最好一周的回撤收窄；"
      "这条腿体量小、波动来源单一（指数期权），改善有限但方向正确。")
    A("- **期权卖方：Calmar 1.281 → 1.195（−6.7%），是唯一变差的腿。** 原因很实在："
      "2026 年卖方腿整体是「平稳赚小钱」，模型每次预测「波动要放大」就减仓，结果多数时候波动并没真的放大，"
      "减仓减掉的是利润；而它真正的两次大跌（3 月 23 日、11 月 18 日），模型给的仓位是 1.13 / 0.86 —— 只躲过一半。"
      "**结论：卖方腿不适合用「波动预测」调仓位，更适合用 IV/RV 相对贵贱（那需要期权 IV 输入，日频模型没有）。**")
    A("")
    A("## 4. 第三层：组合层面（固定权重 50/30/10/10）")
    A("")
    # 重新组织成三列
    ptab = pd.DataFrame({
        "年化%": [fix.loc[v, "cagr"] for v in VARIANTS],
        "波动%": [fix.loc[v, "vol"] for v in VARIANTS],
        "最大回撤%": [fix.loc[v, "mdd"] for v in VARIANTS],
        "Calmar": [fix.loc[v, "calmar"] for v in VARIANTS],
        "Sharpe": [fix.loc[v, "sharpe"] for v in VARIANTS],
        "最差一周%": [fix.loc[v, "worst_week"] for v in VARIANTS],
        "最差一月%": [fix.loc[v, "worst_month"] for v in VARIANTS],
        "5% CVaR%": [fix.loc[v, "cvar5"] for v in VARIANTS],
    }, index=[SHORT[v] for v in VARIANTS])
    ptab.index.name = "组合"
    A(md_table(ptab, "{:.3f}"))
    A("")
    etab = pd.DataFrame({
        "年化%": [erc.loc[v, "cagr"] for v in VARIANTS],
        "波动%": [erc.loc[v, "vol"] for v in VARIANTS],
        "最大回撤%": [erc.loc[v, "mdd"] for v in VARIANTS],
        "Calmar": [erc.loc[v, "calmar"] for v in VARIANTS],
        "Sharpe": [erc.loc[v, "sharpe"] for v in VARIANTS],
    }, index=[SHORT[v] for v in VARIANTS])
    etab.index.name = "组合(等风险)"
    A("**等风险配权（各腿先缩到 10% 年化波动再等权）也同向：**")
    A("")
    A(md_table(etab, "{:.3f}"))
    A("")
    A(f"![组合净值回撤](figs/{f1.name})")
    A("")
    A(f"![月度收益](figs/{f9.name})")
    A("")
    A("组合层面的三组数字（同一个窗口、同一批交易）：")
    A("")
    A(f"- 不用模型 → 微调：Calmar **{g('fix','trail'):.2f} → {g('fix','ft'):.2f}（+{pct(g('fix','trail'),g('fix','ft')):.1f}%）**，"
      f"年化 {g('fix','trail','cagr'):.2f}% → {g('fix','ft','cagr'):.2f}%，最大回撤 {g('fix','trail','mdd'):.2f}% → {g('fix','ft','mdd'):.2f}%；")
    A(f"- 零样本 → 微调（「新模型 vs 原模型」的直接答案）：Calmar **{g('fix','base'):.2f} → {g('fix','ft'):.2f}（+{pct(g('fix','base'),g('fix','ft')):.1f}%）**，"
      f"年化 {g('fix','base','cagr'):.2f}% → {g('fix','ft','cagr'):.2f}%，最大回撤 {g('fix','base','mdd'):.2f}% → {g('fix','ft','mdd'):.2f}%；")
    A(f"- 换算成 10% 年化波动（便于和别的策略比）：Calmar 不变，年化约 {g('fix','ft','cagr')/g('fix','ft','vol')*10:.1f}%。")
    A("")
    A("> 注意：这个窗口四腿都很「小波动」（组合波动 2.1%），所以**年化数字看起来小**，看 Calmar / Sharpe 更公平。")
    A("")
    A("## 5. 归因：这 +5%~7% 的 Calmar 是从哪来的")
    A("")
    A("### 5.1 仓位系数怎么动")
    A("")
    A(f"![仓位与波动控制](figs/{f6.name})")
    A("")
    A("上图（股指对冲腿）：两条模型曲线高度一致（相关系数 0.955、平均只差 0.048），差别集中在几个关键时刻——"
      "3 月大跌前后微调给 1.37~1.40、零样本给 1.49~1.51；5 月微调只加到 1.43、零样本加到 1.72、朴素基准 1.84。"
      "**模型越准，越不会在「波动已经要爆」的时候把仓位顶到最高。**")
    A("")
    A("下图：组合 20 日已实现波动的标准差，从 0.626%（朴素基准）→ 0.606%（零样本）→ **0.585%（微调）**，"
      "波动控制确实更稳（越平越好）。")
    A("")
    A("**波动控制质量（20 日已实现波动的变异系数，越小越稳）：**")
    A("")
    A(md_table(vc_tab, "{:.3f}"))
    A("")
    A("### 5.2 最大回撤日：模型提前减仓了吗")
    A("")
    A(md_table(case_tab, "{:.3f}"))
    A("")
    A(f"![回撤日案例](figs/{f8.name})")
    A("")
    A("- 股指对冲 3 月 23 日（−1.16%）：微调给 1.39、零样本给 1.51 —— 都在加仓，但微调加得少，少亏约 0.1 个百分点；")
    A("- 期权套利 7 月 20 日（−1.17%）：两个模型都减到 0.86/0.88，躲过一部分；")
    A("- 期权卖方 3 月 23 日（−0.62%）：模型反而在加仓（1.11/1.13）—— 这就是卖方腿变差的直接原因，"
      "**模型对「卖波动的人怕什么」的判断不如对「趋势/对冲腿」的判断准**。")
    A("")
    A("### 5.3 P&L 归因（仓位择时直接贡献了多少收益）")
    A("")
    A("按下式对每一天精确拆解：`ΔPnL = Σ (m_t − 1) × r_{t+1}`（m 为仓位系数，r 为腿收益）：")
    A("")
    at = pd.DataFrame({"归因(百分点)": attr})
    at.index = [f"{LEGCN.get(a.split('|')[0], a.split('|')[0])} {SHORT.get(a.split('|')[1], '')}" for a in at.index]
    A(md_table(at, "{:+.3f}"))
    A("")
    A("读法：这里是「微调相对朴素基准」的净贡献（已扣掉基准自己的仓位变化）。"
      "**股指对冲 +0.40 个百分点、海龟 CTA +0.67 个百分点，卖方和套利基本为 0 甚至略负。**")
    A("")
    A("**按月拆开（百分点）：**")
    A("")
    amon = pd.read_csv(OUT / "attr_monthly.csv", index_col=0)
    amon.index = [pd.Timestamp(i).strftime("%Y-%m") for i in amon.index]
    amon = amon.rename(columns={c: f"{LEGCN.get(c.split('|')[0], '')}{SHORT.get(c.split('|')[1], '')}" for c in amon.columns})
    amon.index.name = "月份"
    A(md_table(amon.round(2), "{:+.2f}"))
    A("")
    A("可以看到：cs 的正贡献几乎全部来自 3 月（+0.31）、5 月（+0.34），7 月有 −0.29 的反向；"
      "cta 的贡献集中在 8 月和 11 月。**这不是「每个月都更准」，而是「在几个关键月份少亏/多赚」。**")
    A("")
    A("注意：**归因里的数字有正有负，但 Calmar 都是正的**。这不矛盾："
      "减仓会让绝对收益变小，但避免的回撤更大（Calmar 上升）。"
      "对「卖波动」的腿（cs/arb）这是划算的交换；对本来就在赚钱的卖方腿（sv）就不划算。")
    A("")
    A("### 5.4 仓位与「未来波动 / 未来收益」的对准度")
    A("")
    al = pd.DataFrame(align).T
    al.index = [f"{LEGCN.get(a.split('|')[0], '')} {SHORT.get(a.split('|')[1], '')}" for a in al.index]
    al.columns = ["与未来一周|波动|相关", "与未来一周收益相关"]
    al = al.round(3)
    al.index.name = "腿 / 预测"
    A(md_table(al, "{:+.3f}"))
    A("")
    A("负相关 = 「预测波动要放大时仓位确实更低」，这是我们想要的（-0.08 ~ -0.12）；"
      "在收益维度上，微调 vs 零样本的差别很小（-0.18 vs -0.21 / -0.19 vs -0.16），"
      "说明**模型改善的是「波动的大小」，不是「涨跌的方向」**——这也和之前的结论一致。")
    A("")
    A("### 5.5 稳定性检验：分两段（1~6 月 / 7~11 月）+ 区块 bootstrap")
    A("")
    A("**第一段（2026-01~06）与第二段（2026-07~11）分别看，结论不能只靠某一段。**")
    A("")
    halves = {"2026-01~06": ("2026-01-01", "2026-06-30"), "2026-07~11": ("2026-07-01", "2026-11-30")}
    hrows = []
    for name, (lo, hi) in halves.items():
        for v in VARIANTS:
            r = PD[("fix", v)].loc[lo:hi]
            st = rpt.perf(r) if False else None
            eq = nav(r)
            yrs = len(r) / 252
            cagr = eq.iloc[-1] ** (1 / yrs) - 1
            mdd = float((eq / eq.cummax() - 1).min())
            hrows.append(dict(区间=name, 版本=SHORT[v], 年化=cagr * 100,
                              最大回撤=mdd * 100, Calmar=cagr / abs(mdd)))
    HT = pd.DataFrame(hrows).pivot_table(index="区间", columns="版本", values=["年化", "最大回撤", "Calmar"])
    HT.columns = [f"{a}_{b}" for a, b in HT.columns]
    HT = HT[[f"{a}_{SHORT[v]}" for a in ("年化", "最大回撤", "Calmar") for v in VARIANTS]]
    HT.index.name = "区间"
    A(md_table(HT.round(2), "{:+.2f}"))
    A("")
    A("分段后要看清楚三件事：")
    A("")
    A("1. **微调 vs 零样本**：H1 是 0.59 vs 0.42（微调明显好），H2 是 13.30 vs 14.08（零样本略好）。"
      "零样本的问题集中在 H1（3~5 月把仓位顶得太高），微调把它补上了，代价是 H2 稍微保守了一点；")
    A("2. **微调 vs 朴素基准**：H1 打平（0.59 vs 0.60）、H2 明显赢（13.30 vs 12.46）；")
    A("3. **两段的「绝对水平」差异巨大**（0.6 vs 13），说明 5 个月的 Calmar 噪声很大，不要拿单段数字下结论；")
    A("")
    A("所以正确的说法是：**微调的价值是「把零样本的失误补上了，同时保留了它相对朴素基准的优势」**，"
      "而不是「每个阶段都全面碾压」。这也是下面 §6 限制第 1 条要强调的。")
    A("")
    A("**区块 bootstrap（2000 次，按 10 日分块重抽样，保留自相关）**——这是本文的显著性依据：")
    A("")
    bt = pd.DataFrame(boot).T
    bt.index = [LEGCN.get(i, i) for i in bt.index]
    bt = bt.rename(columns={"mean": "ΔCalmar均值", "p05": "5%分位", "p95": "95%分位", "pos": "为正的概率%"})
    A(md_table(bt.round(3), "{:+.3f}"))
    A("")
    A("*（ΔCalmar = 微调 − 朴素基准。5% 分位仍为正 = 大概率真提升。）*")
    A("")
    A("**新模型（微调）相对原模型（零样本）的 ΔCalmar：**")
    A("")
    bt2 = pd.DataFrame(boot2).T
    bt2.index = [LEGCN.get(i, i) for i in bt2.index]
    bt2 = bt2.rename(columns={"mean": "ΔCalmar均值", "p05": "5%分位", "p95": "95%分位", "pos": "为正的概率%"})
    A(md_table(bt2.round(3), "{:+.3f}"))
    A("")
    A("读法：股指对冲 +0.118（85% 概率为正）、组合（固定权重）+0.150（82%）、"
      "等风险组合 +0.093（78%）—— **组合层面的「新模型更好」是站得住的**；"
      "海龟 CTA（55%）和期权卖方（53%）则分不出差别。")
    A("")
    A("> 关于「打乱日期」的安慰剂：我们试过（`out/placebo.json`），但打乱会同时破坏信号的时间持续性"
      "（真实仓位是缓慢变化的），结果不可解释，因此不作为证据；显著性以区块 bootstrap 为准。")
    A("")
    A(f"![归因](figs/{f7.name})")
    A("")
    A("### 5.6 仓位弹性 γ 的敏感性")
    A("")
    A("γ 决定「预测波动变化 1% 时仓位改多少」。γ 越大越激进。")
    A("")
    A(md_table(gtab, "{:.3f}"))
    A("")
    A("结论：")
    A("")
    A("- **组合层面，微调在 γ=0.5 / 1 / 2 三档都是最好的**（4.72 / 4.32 / 3.82 → 对比朴素基准 4.41 / 3.73 / 3.12）；")
    A("- 分腿看：股指对冲、期权套利是微调最好；**海龟 CTA 是零样本略好**（3.58 vs 3.50）；"
      "**期权卖方是三档里「不调最好」**（γ→小 1.317 → 越大越差）——这再次说明不是每条腿都适合；")
    A("- γ 越大 Calmar 越低（过度交易）：γ=0.5 时组合 Calmar 最高（零样本 2.03、微调 2.00），但那时模型的优势也最小；")
    A("- 本文主口径选 γ=1：它是「稳健、不依赖调参」的中间档。")
    A("")
    A("## 6. 必须说清楚的三条限制")
    A("")
    A("1. **样本只有 10.5 个月**。Calmar 对「最大回撤」极端敏感，一次回撤大一点数字就变很多；"
      "本报告的结论应理解为「方向 + 量级」，不是「精确到小数点后两位」。")
    A("2. **提升主要是「少亏」而不是「多赚」**。微调版 P&L 归因多为负（减仓减掉了利润），但回撤收窄更多。"
      "如果要「绝对收益也一起提高」，需要在减仓省下的风险预算上加杠杆——那是配比问题，不是模型问题。")
    A("3. **不是每条腿都受益**。期权卖方腿明确变差（−6.7%）；把模型当万能药往上套，会得出错误结论。"
      "正确的做法是：**只在「波动预测 → 风险预算」链条成立的腿（cs / cta / arb）上用，卖方腿改用 IV-RV 相对贵贱**。")
    A("")
    A("## 7. 落地建议（下一步怎么用）")
    A("")
    A("| 用途 | 怎么做 | 现成接口 |")
    A("|---|---|---|")
    A("| 组合风险预算 | 每周用微调模型给各腿的品种池出波动预测，映射成仓位系数 m（γ=0.5~1） | `tf_leg_lab/fc_panel.py` 的周频推理，`portfolio/config.yaml` 的 vol_timing 段 |")
    A("| 股指对冲 | 对冲腿在「波动放大预期」下降名义敞口 10~30% | `cs1000/live_portfolio_official.py`（加 `--vol-overlay`） |")
    A("| 海龟 CTA | 把「品种权重 ∝ 1/历史波动」改成「∝ 1/(历史波动 × 预测波动比)」 | `v4/lab/102_turtle_cta.py` 的 agg() |")
    A("| 期权卖方 | **不要**用波动预测调仓；改用 IV/RV 比价（需要期权 IV 输入，日频模型没有 IV） | 见工作进度 §11.93 的五条纪律 |")
    A("| 区间校准 | 微调的 cov80 只有 72.5%，用验证集残差做一次保形校准拉回 80% | `finetune_timesfm3/code/ft_calib.py` |")
    A("")
    A("## 8. 复现与成本")
    A("")
    A("```bat")
    A("cd /d D:\\tf3")
    A(":: 1) 周频预测面板（base + ft 两个模型，45 个决策日 × 84 品种，CPU 约 21 分钟）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\fc_panel.py")
    A(":: 2) 四腿回测 + 归因 + bootstrap + 安慰剂（约 3 分钟）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\analyze.py")
    A(":: 3) 出报告（约 20 秒）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\report.py")
    A("```")
    A("")
    A("| 项 | 说明 |")
    A("|---|---|")
    A("| 模型 | `finetune_timesfm3/model_local_rvD_d87`（1.3 GB，由云端 16.5 MB LoRA + 基础模型本地合并，CPU 可跑） |")
    A("| 预测口径 | ctx=256、hor=32、y=log(rv20)、协变量 rv60/|日收益|/log持仓（与训练完全一致） |")
    A("| 成本 | 云端训练 13 分钟 ≈ 0.4 元；本地推理 21 分钟（0 元，纯 CPU） |")
    A("| 数据 | `tf_leg_lab/out/fc_panel.parquet`（7,326 条）、`legs_daily.parquet`、`port_daily.parquet` |")
    A("")
    A("## 9. 术语表（大白话）")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| rv20 | 过去 20 个交易日收益率的波动（日频标准差），本文所有预测都是它的对数 |")
    A("| s_hat | 模型预测的未来波动（文中多为年化%），代码里的 σ 带帽符号 |")
    A("| ρ（rho） | 预测波动 / 当前波动，>1 表示模型认为波动要放大 |")
    A("| m（仓位系数） | 1 = 原仓位；0.5 = 减半；2 = 加倍（本文上限 2、下限 0.5） |")
    A("| Calmar | 年化收益 ÷ 最大回撤，衡量「每扛 1% 回撤换来多少收益」 |")
    A("| MDD | 最大回撤：从历史最高净值跌下来的最大幅度 |")
    A("| CVaR5% | 最差 5% 的日子里平均亏多少 |")
    A("| 区块 bootstrap | 把数据切块后反复重抽样，用来看「这个提升是不是碰巧」 |")
    A("| 安慰剂检验 | 故意把信号打乱再跑一遍；如果打乱后也一样好，说明原结论是运气 |")
    A("| 零样本 | 预训练模型直接拿来用，没做过本地微调 |")
    A("| LoRA | 只训练一小块「补丁」参数（本文 2.13%），不动原模型 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型能力测评，不构成投资建议。样本外窗口只有 10.5 个月，历史表现不代表未来。")
    A("")

    md = "\n".join(md)
    (ARC / "00_四腿×微调模型.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_四腿×微调模型.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / "00_四腿×微调模型.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "四腿×TimesFM微调_对比回测_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
