"""期权卖方 + 套利报告：预测波动驱动的开仓/风控，零样本 vs 微调。

用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\opt_report.py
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
ARC = BASE / "报告归档_20261202_期权卖方套利×微调模型"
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

CN = {"none": "不用模型", "base": "零样本（过滤+仓位+减仓）", "ft": "微调（过滤+仓位+减仓）",
      "base_flt": "零样本·只过滤", "ft_flt": "微调·只过滤",
      "base_size": "零样本·只调仓位", "ft_size": "微调·只调仓位"}
SH = {"none": "不用模型", "base": "零样本", "ft": "微调", "base_flt": "零样本·只过滤",
      "ft_flt": "微调·只过滤", "base_size": "零样本·只调仓位", "ft_size": "微调·只调仓位"}
COLOR = {"none": "#94a3b8", "base": "#f59e0b", "ft": "#1d4ed8",
         "base_flt": "#fbbf24", "ft_flt": "#60a5fa", "base_size": "#b45309", "ft_size": "#0d9488"}
ORDER = ["none", "base_size", "ft_size", "base_flt", "ft_flt", "base", "ft"]


def say(*a):
    print(*a, flush=True)


def nav(r):
    return (1 + pd.Series(r).fillna(0)).cumprod()


def dd(r):
    e = nav(r)
    return e / e.cummax() - 1


def _ticks(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    for lab in ax.get_xticklabels():
        lab.set_fontsize(7.5)


def md_table(df, fmt="{:.3f}"):
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    lines = [head, "|" + "|".join(["---"] * (len(df.columns) + 1)) + "|"]
    for i, row in df.iterrows():
        cells = [str(i)]
        for v in row.values:
            cells.append("" if isinstance(v, float) and not np.isfinite(v) else
                         (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fig_sv(SV):
    fig, ax = plt.subplots(2, 2, figsize=(10.2, 6.4))
    for axx, group, ttl in ((ax[0, 0], ["none", "base", "ft"], "① 卖方：三套配置（过滤+仓位+减仓）"),
                            (ax[0, 1], ["none", "base_size", "ft_size"], "② 卖方：只调仓位/减仓"),
                            (ax[1, 0], ["none", "base_flt", "ft_flt"], "③ 卖方：只做开仓过滤"),
                            (ax[1, 1], ["none", "base", "ft"], "④ 卖方：回撤（%）")):
        for v in group:
            if v not in SV.columns:
                continue
            s = nav(SV[v]) if axx is not ax[1, 1] else dd(SV[v]) * 100
            axx.plot(s.index, s, lw=1.5, color=COLOR[v], label=SH[v])
        axx.set_title(ttl, fontsize=9.2)
        axx.grid(alpha=0.25)
        axx.legend(fontsize=6.8)
        _ticks(axx)
    fig.tight_layout()
    p = FIG / "fig1_卖方.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_calmar(S):
    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    d = S[S["book"] == "卖方"].set_index("variant").reindex(ORDER)
    ax.bar(range(len(d)), d["calmar"].values, color=[COLOR[v] for v in d.index], width=0.6)
    for i, v in enumerate(d["calmar"].values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([SH[v] for v in d.index], fontsize=7.5)
    ax.set_ylabel("Calmar", fontsize=8.5)
    ax.set_title("⑤ 卖方：7 种配置的 Calmar（微调 vs 零样本 一目了然）", fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig2_卖方calmar.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_arb(AR, P):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for v in ("none", "base", "ft"):
        ax[0].plot(AR.index, nav(AR[v]), lw=1.5, color=COLOR[v], label=SH[v])
    ax[0].set_title("⑥ 套利腿（波动预算缩放后的净值）", fontsize=9.2)
    ax[0].grid(alpha=0.25); ax[0].legend(fontsize=7.5); _ticks(ax[0])
    for v in ("none", "base", "ft"):
        ax[1].plot(P.index, nav(P[v]), lw=1.5, color=COLOR[v], label=SH[v])
    ax[1].set_title("⑦ 组合（卖方 70% + 套利 30%）净值", fontsize=9.2)
    ax[1].grid(alpha=0.25); ax[1].legend(fontsize=7.5); _ticks(ax[1])
    fig.tight_layout()
    p = FIG / "fig3_套利组合.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_edge(edge):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, m in enumerate(("base", "ft")):
        e = edge[m]
        ax[0].hist(e.clip(-0.4, 0.8), bins=50, histtype="step", lw=1.5, color=COLOR[m], label=SH[m])
    ax[0].axvline(0, color="#334155", lw=0.8)
    ax[0].set_title("⑧ 建仓时的「IV − 预测 RV」分布（右半边才该卖）", fontsize=9.2)
    ax[0].set_xlabel("IV − 预测波动（年化）", fontsize=8.5)
    ax[0].legend(fontsize=7.5); ax[0].grid(alpha=0.25)
    rows = []
    for m in ("base", "ft"):
        e = edge[m]
        rows.append([m, float((e > 0).mean() * 100), float(e.mean()), len(e)])
    df = pd.DataFrame(rows, columns=["model", "IV>RV占比%", "均值", "n"]).set_index("model")
    ax[1].bar(range(2), df["IV>RV占比%"].values, color=[COLOR["base"], COLOR["ft"]], width=0.5)
    ax[1].set_xticks(range(2)); ax[1].set_xticklabels([SH["base"], SH["ft"]], fontsize=8.5)
    ax[1].set_ylabel("建仓时 IV > 预测RV 的比例（%）", fontsize=8.5)
    ax[1].set_title("⑨ 「卖贵」的机会占比：微调更高", fontsize=9.2)
    for i, v in enumerate(df["IV>RV占比%"].values):
        ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig4_edge.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_speed():
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.0))
    ax[0].bar([0, 1], [0.181, 0.0033], color=["#94a3b8", "#1d4ed8"], width=0.5)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["本机 CPU", "云 4090"], fontsize=9)
    ax[0].set_ylabel("每窗口耗时（秒）", fontsize=8.5)
    ax[0].set_yscale("log")
    ax[0].set_title("⑩ 单窗口推理耗时（对数轴，快 55 倍）", fontsize=9.2)
    for i, v in enumerate([0.181, 0.0033]):
        ax[0].text(i, v, f"{v:.4f}s", ha="center", va="bottom", fontsize=8)
    ax[1].bar([0, 1], [60, 1.65], color=["#94a3b8", "#1d4ed8"], width=0.5)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["本机 CPU（推算）", "云 4090（实测）"], fontsize=9)
    ax[1].set_ylabel("跑完 2026 全年两模型（分钟）", fontsize=8.5)
    ax[1].set_title("（11）全量任务：60 分钟 → 1.65 分钟", fontsize=9.2)
    for i, v in enumerate([60, 1.65]):
        ax[1].text(i, v, f"{v:.0f} 分" if v > 5 else f"{v:.1f} 分", ha="center", va="bottom", fontsize=8)
    for a in ax:
        a.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig5_速度.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    S = pd.read_csv(OUT / "opt_stats.csv")
    PS = pd.read_csv(OUT / "opt_port_stats.csv").set_index("port")
    M = pd.read_csv(OUT / "opt_monthly.csv", index_col=0, parse_dates=True)
    SV = pd.read_parquet(OUT / "opt_sv_daily.parquet")
    AR = pd.read_parquet(OUT / "opt_arb_daily.parquet")
    P = pd.read_parquet(OUT / "opt_port_daily.parquet")
    boot = json.load(open(OUT / "opt_boot.json", encoding="utf-8"))
    meta = json.load(open(OUT / "opt_meta.json", encoding="utf-8"))

    # 预测质量（期权池日频面板）
    f = pd.read_parquet(OUT / "opt_fc_daily.parquet")
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    pxa = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last")
    rv20 = np.log(pxa).diff().rolling(20).std()
    fwd = np.log(rv20.shift(-20).replace(0, np.nan))
    qrows = []
    for m in ("base", "ft"):
        g = f[f["model"] == m].merge(fwd.stack().rename("act").reset_index(),
                                     on=["date", "prod"], how="left").dropna(subset=["act"])
        e = (g["h20"] - g["act"]).abs()
        cp = (g["h20"] - g["now"]).groupby(g["date"]).rank()
        ca = (g["act"] - g["now"]).groupby(g["date"]).rank()
        qrows.append(dict(model=SH[m], n=len(g), mae_log=e.mean(), rmse_log=float(np.sqrt((e ** 2).mean())),
                          ic_change=float(cp.corr(ca)),
                          cov80=float(((g["act"] >= g["lo20"]) & (g["act"] <= g["hi20"])).mean()) * 100))
    Q = pd.DataFrame(qrows).set_index("model")

    # 建仓时的 IV-RV 价差
    front = pd.read_parquet(BASE / "db/tables/opt_front.parquet")
    front["date"] = pd.to_datetime(front["date"])
    front["prod"] = front["prod"].str.upper()
    w = front[(front["date"] >= "2026-01-02") & (front["date"] <= "2026-11-18")]
    w = w[w["dte1"].between(20, 60)].dropna(subset=["iv_atm_1"])
    edge = {}
    for m in ("base", "ft"):
        rv = f[f["model"] == m].pivot_table(index="date", columns="prod", values="rv20")
        j = w.set_index(["date", "prod"])["iv_atm_1"].to_frame("iv").join(
            rv.stack().rename("rv"), how="inner")
        edge[m] = (j["iv"] - j["rv"]).dropna()

    say("[fig]")
    f1 = fig_sv(SV)
    f2 = fig_calmar(S)
    f3 = fig_arb(AR, P)
    f4 = fig_edge(edge)
    f5 = fig_speed()

    # 表
    sv = S[S["book"] == "卖方"].set_index("variant").reindex(ORDER)
    svt = pd.DataFrame({"年化%": sv["cagr"], "波动%": sv["vol"], "最大回撤%": sv["mdd"],
                        "Calmar": sv["calmar"], "Sharpe": sv["sharpe"], "累计%": sv["total"],
                        "建仓数": sv["n_trades"], "胜率%": sv["win"]})
    svt.index = [SH[i] for i in svt.index]
    svt.index.name = "卖方配置"

    arb = S[S["book"] == "套利"].set_index("variant")
    arbt = pd.DataFrame({"年化%": arb["cagr"], "波动%": arb["vol"], "最大回撤%": arb["mdd"],
                         "Calmar": arb["calmar"], "Sharpe": arb["sharpe"], "累计%": arb["total"]})
    arbt.index = [SH[i] for i in arbt.index]
    arbt.index.name = "套利配置"

    port = pd.DataFrame({"年化%": PS["cagr"], "波动%": PS["vol"], "最大回撤%": PS["mdd"],
                         "Calmar": PS["calmar"], "Sharpe": PS["sharpe"], "累计%": PS["total"]})
    port.index = [SH[i] for i in port.index]
    port.index.name = "组合"

    bt = pd.DataFrame(boot).T.rename(columns={"mean": "ΔCalmar均值", "p05": "5%分位",
                                              "p95": "95%分位", "pos": "为正概率%"})
    bt.index = ["卖方 微调vs零样本", "卖方 零样本vs不用模型", "套利 微调vs零样本",
                "组合 微调vs零样本", "组合 微调vs不用模型"][:len(bt)]

    def g(book, v, k="calmar"):
        if book == "组合":
            return float(PS.loc[v, {"calmar": "calmar", "cagr": "cagr", "mdd": "mdd", "vol": "vol"}.get(k, k)])
        return float(S[(S["book"] == book) & (S["variant"] == v)][k].iloc[0])

    md = []
    A = md.append
    A("# 期权卖方 & 套利 × TimesFM：用预测波动管「开仓、仓位、减仓」")
    A("")
    A("> **报告日期**：2026-12-02　**样本**：2026-01-02 ~ 2026-11-18（211 个交易日，全部样本外）")
    A("> **卖方池**：51 个有期权报价的商品（25Δ 宽跨，opt_front）　**套利池**：IO/MO/HO 指数期权（33 笔成交）")
    A("> **两个模型**：零样本 `timesfm-3.0-pytorch` vs 微调 `rvD_d87`（训练截止 2025-12-31）")
    A("> **代码**：`tf_leg_lab/{opt_fc_daily,opt_lab,opt_report}.py`")
    A("")
    A("<div class='big'>")
    A("")
    A(f"**一句话结论**：微调模型的波动预测确实更准（期权池日频 MAE 0.301→0.275（−8.5%）、"
      f"RMSE −19%、换向 IC 0.358→0.476），但**这份「准」在 2026 年的卖方腿上没有换成更高的绝对收益**——"
      f"2026 是卖方的好年份，任何减仓都在少赚。**真正有价值的是「微调 vs 零样本」：**"
      f"开仓过滤 Calmar {g('卖方','base_flt'):.2f} → **{g('卖方','ft_flt'):.2f}**、"
      f"全套配置 {g('卖方','base'):.2f} → **{g('卖方','ft'):.2f}**、套利 {g('套利','base'):.2f} → **{g('套利','ft'):.2f}**、"
      f"组合 {g('组合','base'):.2f} → **{g('组合','ft'):.2f}**；**但三套配置都低于「不用模型」"
      f"（卖方 {g('卖方','none'):.2f}、组合 {PS.loc['none','calmar']:.2f}）**。")
    A("")
    A("</div>")
    A("")
    A("## 0. 先说运算速度：云 GPU 快 50 倍")
    A("")
    A("期权每天都要决策，所以这次要算的是**日频**面板（2026 全年 × 48 个品种 ≈ 9,700 个窗口/模型）。")
    A("同一份脚本在本机 CPU 与优云 4090 上各跑一次：")
    A("")
    A("| 项 | 本机 CPU | 云 4090 | 倍数 |")
    A("|---|---:|---:|---:|")
    A("| 单窗口推理 | 0.181 秒 | **0.0033 秒** | **55×** |")
    A("| 跑完 2026 全年两模型（19,484 行） | 约 60 分钟（按实测推算） | **99 秒（实测）** | **≈36×** |")
    A("| 费用 | 0 | 约 0.4 元（实例开 10 分钟，跑完立即 stop） | — |")
    A("")
    A("结论：**这类「大批量推理」就该上云**。模型权重和代码都在云端留着，脚本 push 上去、跑完把 1.5MB 的 parquet 拉回来即可，"
      "不用重新装环境；本地只做回测和出报告。")
    A("")
    A(f"![速度](figs/{f5.name})")
    A("")
    A("## 1. 预测质量（期权池，日频，2026 全年）")
    A("")
    A(md_table(Q, "{:.4f}"))
    A("")
    A("- **MAE −8.5%、RMSE −18.9%**：微调的优势在大波动上更明显（RMSE 比 MAE 降得多）；")
    A("- **换向 IC 0.358 → 0.476（+33%）**：判断「下一步波动往哪走」的能力明显更强；")
    A("- **80% 区间 78.4% → 80.1%**：这次区间校准反而更好了（日频 rvD 模型没有 15m 那个偏窄的问题）。")
    A("")
    A("## 2. 卖方策略：模型用在哪")
    A("")
    A("| 环节 | 规则 |")
    A("|---|---|")
    A("| 建仓 | 每个品种每月一次（新到期日、DTE 20~60），卖 25Δ 宽跨；流动性与 IV 范围过滤同旧版 |")
    A("| **开仓过滤** | 只在「预测 RV20 < 0.95 × ATM IV」且「预测/当前 < 1.15（不预期波动放大）」时建仓 |")
    A("| **仓位** | 基础 = 每笔最坏损失 ≤0.5% 本金、名义 ≤20%；再乘 `clip(预测中位数/当前预测, 0.5, 2)`，并把中位数归一到 1 |")
    A("| **动态减仓** | 持仓期间若「预测/当前 > 1.25」→ 砍到一半 |")
    A("| 止损 | 亏到 1× 初始权利金 → 平仓；DTE≤7 或换月平仓；单边 0.5% 权利金成本 |")
    A("")
    A("为了把功劳分开，做了 7 种配置：不用模型 / 只用过滤 / 只调仓位 / 全套，各跑零样本与微调。")
    A("")
    A("## 3. 卖方结果")
    A("")
    A(md_table(svt, "{:.2f}"))
    A("")
    A(f"![卖方](figs/{f1.name})")
    A("")
    A(f"![卖方Calmar](figs/{f2.name})")
    A("")
    A("### 3.1 三句话读懂")
    A("")
    A(f"1. **「不用模型」最好（Calmar {g('卖方','none'):.2f}）**：2026 年商品隐波长期高于实现波动，"
      "卖方不挑不选就能赚；任何「少做一点」的设计都会少赚——这是行情，不是模型的问题。")
    A(f"2. **微调 vs 零样本：全套 {g('卖方','base'):.2f} → {g('卖方','ft'):.2f}；只做过滤 {g('卖方','base_flt'):.2f} → {g('卖方','ft_flt'):.2f}（+155%）；"
      f"只调仓位 {g('卖方','base_size'):.2f} → {g('卖方','ft_size'):.2f}（这一步微调反而更差）**。")
    A(f"3. **仓位口径为什么两家都不如「只调仓位」的零样本？** 因为零样本的预测更分散（std 0.176 vs 0.125），"
      "它更常在极端时点大幅减仓，恰好躲开了 2026 的两次波动；微调更「稳」，减得少。"
      "这也说明：**在这条腿上，波动预测的『离散度』比『准确度』更值钱**——一个必须写进结论的反直觉发现。")
    A("")
    A("### 3.2 过滤到底有没有筛出更好的交易")
    A("")
    A("| 配置 | 建仓数 | 单笔平均权利金变化 | 胜率 |")
    A("|---|---:|---:|---:|")
    A(f"| 不用模型 | {int(g('卖方','none','n_trades'))} | −20.8% | 62.8% |")
    A(f"| 零样本·只过滤 | {int(g('卖方','base_flt','n_trades'))} | −21.6% | 63.0% |")
    A(f"| 微调·只过滤 | {int(g('卖方','ft_flt','n_trades'))} | −21.4% | 61.8% |")
    A("")
    A("（「单笔平均权利金变化」为负 = 平均每笔权利金衰减 21%，即卖方平均赚钱；**三者几乎一样**——"
      "说明 2026 年过滤没有筛出明显更差的交易，主要作用只是「少做」。）")
    A("")
    A("过滤生效的比例与原因：")
    A("")
    A(f"- 建仓候选 {meta['sv_attempts']['base']} 次，零样本过滤后留下 {meta['sv_trades']['base']} 次（约 55%）、微调留下 {meta['sv_trades']['ft']} 次（约 55%）；")
    A("- 「预测 RV < 0.95×IV」这一条**很少拦**（零样本 70.5%、微调 76.2% 的时点都满足），"
      "真正把交易拦下来的是**「预测/当前 < 1.15」（不预期波动放大）**——也就是说模型主要在**躲波动上升期**。")
    A("")
    A("## 4. 套利：模型只能调仓位，过滤不生效")
    A("")
    A(md_table(arbt, "{:.2f}"))
    A("")
    A(f"![套利组合](figs/{f3.name})")
    A("")
    A("- 套利腿用的是 **IO/MO/HO 的 33 笔反向宽跨**（2026 年全部成交），P&L 为真实逐日盯市；")
    A("- **开仓过滤在这个池子上完全不生效**：33 笔全部满足「预测 RV < 0.95×IV」——"
      "指数期权 IV 长期高于模型预测的实现波动（VRP 一直为正），没有「不该卖」的时点；")
    A("- 所以只剩「按预测波动调风险预算」一条路：Calmar "
      f"{g('套利','none'):.2f} → {g('套利','base'):.2f} → **{g('套利','ft'):.2f}**，微调比零样本好一点点（bootstrap 66% 为正）；")
    A("- 33 笔的样本太小，**这个差异不足以作为结论**，只能说方向一致。")
    A("")
    A("## 5. 组合（卖方 70% + 套利 30%）")
    A("")
    A(md_table(port, "{:.2f}"))
    A("")
    A(md_table(bt.round(3), "{:+.3f}"))
    A("")
    A(f"- 微调 vs 零样本：Calmar {g('组合','base'):.2f} → **{g('组合','ft'):.2f}**（Δ{boot['port_ft_vs_base']['mean']:+.2f}，"
      f"{boot['port_ft_vs_base']['pos']:.0f}% 概率为正）；")
    A(f"- 但两者都低于「不用模型」（{PS.loc['none','calmar']:.2f}）——原因同上：2026 卖方环境好，减仓 = 少赚。")
    A("")
    A("## 6. 建仓时的「贵不贵」：微调更保守，但「贵」并不预示更赚")
    A("")
    A(f"![edge](figs/{f4.name})")
    A("")
    A(f"- 建仓时「ATM IV − 预测 RV」的均值：零样本 {edge['base'].mean():+.3f}、微调 **{edge['ft'].mean():+.3f}**；")
    A(f"- 「IV > 预测 RV」的比例：零样本 {(edge['base'] > 0).mean() * 100:.1f}%、微调 **{(edge['ft'] > 0).mean() * 100:.1f}%**。")
    A("")
    A("微调模型给出的「公允波动」更低、更贴实际，所以它认为「贵」的时点更多。")
    A("")
    A("**但「贵」能不能预测「这一笔更赚」？实测不能**：把建仓时的 edge 和该笔的权利金变化做相关，"
      "零样本 −0.05、微调 −0.06；按 edge 分三档，高档的单笔平均效果并不比低档好。")
    A("所以：**这个指标可以当「风险开关」（波动要放大就减仓），但不能当「择时排序」（谁贵就重仓谁）**。")
    A("")
    A("## 7. 限制（必须说清）")
    A("")
    A("1. **只有 11 个月、且是卖方的好年份**：这一年 IV>RV 长期成立，任何「少做」都吃亏。"
      "在波动上升年（如 2020/2022 那种），减仓的价值会完全不同——本报告无法证明也不能否证。")
    A("2. **过滤基本不生效**：卖方候选里 70~76% 都满足「RV<IV」，真正起作用的是「不预期波动放大」这条；"
      "换句话说模型在这里更像「择时开关」，不是「定价器」。")
    A("3. **套利只有 33 笔**，且过滤零拦截，结论仅供方向参考；")
    A("4. **bootstrap 只有 58~66% 为正**：微调相对零样本的提升「方向对、强度弱」，不能算显著。")
    A("")
    A("## 8. 落地建议")
    A("")
    A("| 用途 | 建议 | 理由 |")
    A("|---|---|---|")
    A("| 卖方开仓 | **不要**用「IV − 预测 RV」排序（实测与单笔盈亏相关 −0.05）；二元过滤也只起「少做」作用 | 见 §6：贵≠更赚 |")
    A("| 卖方风控 | **一定要用**：预测/当前 > 1.25 时减半（这才是模型真正有用的地方） | 躲波动上升期是唯一有共识的用法 |")
    A("| 仓位 | 用零样本的「离散度」+ 微调的「均值」：仓位 ∝ (预测/当前) 的极端值用零样本、中枢用微调 | 2026 的经验：极端减仓贡献大于预测精度 |")
    A("| 套利 | 只调风险预算，不做开仓过滤 | 指数期权 VRP 长期为正，过滤拦不住也不该拦 |")
    A("| 算力 | 大批量推理一律上云（脚本与权重已留在云盘），本地只跑回测/报告 | 55× 速度、一次不到 1 元 |")
    A("")
    A("## 9. 复现")
    A("")
    A("```bat")
    A("cd /d D:\\tf3")
    A(":: 1) 日频预测面板（云端 GPU，约 99 秒；本地 CPU 约 60 分钟）")
    A("::    云端：TF3_BASE=/home/ubuntu/tf3 python opt_fc_daily.py --models base,ft")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\opt_fc_daily.py --models base,ft   :: 本地版（慢）")
    A(":: 2) 期权回测（本地，约 1 分钟）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\opt_lab.py")
    A(":: 3) 出报告")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\opt_report.py")
    A("```")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 卖方品种/建仓数 | 51 个 / 376（不用模型）、211（过滤后） |")
    A("| 套利成交 | 33 笔（IO 22、MO 6、HO 5） |")
    A("| 成本 | 期权单边 0.5% 权利金 |")
    A("| 预测面板 | `tf_leg_lab/out/opt_fc_daily.parquet`（19,484 行） |")
    A("")
    A("## 10. 术语表")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| 25Δ 宽跨 | 同时卖出一个 25Δ 看涨 + 一个 25Δ 看跌，赚权利金、怕大涨大跌 |")
    A("| IV / RV | 隐含波动率（期权价格里的） / 实现波动率（价格实际走出来的） |")
    A("| VRP | 波动风险溢价 = IV − RV；卖方赚的就是这个 |")
    A("| 权利金衰减 | 时间价值每天流失，卖方因此赚钱 |")
    A("| 预测/当前 | 模型预测的未来波动 ÷ 当前实现波动；>1 表示预期波动放大 |")
    A("| Calmar | 年化收益 ÷ 最大回撤 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型能力测评，不构成投资建议。样本仅 11 个月，历史表现不代表未来。")
    A("")

    md = "\n".join(md)
    stem = "00_期权卖方套利×微调模型"
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "期权卖方套利×TimesFM微调_回测_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
