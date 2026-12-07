"""中证1000 预测层报告：什么是 IC + 零样本 vs 微调 的实测 IC + 归因。

用法 .venv\\Scripts\\python.exe -X utf8 cs1000\\as_ic_report.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "cs1000" / "out"
ARC = BASE / "报告归档_20261202_中证1000IC检验"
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

COLOR = {"base": "#f59e0b", "ftas": "#1d4ed8"}
SH = {"base": "零样本（原模型）", "ftas": "微调（中证1000 数据 LoRA）"}


def say(*a):
    print(*a, flush=True)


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


def fig_sim():
    """IC 长什么样：三个世界（IC≈0 / 0.05 / 0.15）。"""
    rng = np.random.default_rng(7)
    n = 1000
    x = rng.normal(size=n)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4), sharey=True)
    for ax, rho, ttl in zip(axes, (0.0, 0.05, 0.15),
                            ("IC ≈ 0（没用）", "IC = 0.05（好因子）", "IC = 0.15（很强/可能漏了未来信息）")):
        y = rho * x + np.sqrt(max(1 - rho ** 2, 1e-6)) * rng.normal(size=n)
        ax.scatter(x, y, s=4, alpha=0.35, color="#1d4ed8")
        ax.set_title(ttl, fontsize=9.2)
        ax.set_xlabel("预测分数（标准化）", fontsize=8.5)
        ax.grid(alpha=0.2)
        q = pd.qcut(pd.Series(x).rank(method="first"), 10, labels=False)
        mm = pd.Series(y).groupby(q).mean()
        ax.plot(np.linspace(x.min(), x.max(), 10), mm.values, color="#dc2626", lw=1.6, label="十分位均值")
        ax.legend(fontsize=6.5)
    axes[0].set_ylabel("实际收益", fontsize=8.5)
    fig.suptitle("① 什么叫 IC：预测分数的排序 与 实际收益的排序 有多一致（秩相关）", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig0_IC示意.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_ic_series(D):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 5.6), gridspec_kw={"height_ratios": [1.6, 1]})
    for m in D["model"].unique():
        g = D[D["model"] == m].sort_values("date")
        ax[0].plot(g["date"], g["ic"], lw=0.9, alpha=0.55, color=COLOR[m])
        ax[0].plot(g["date"], g["ic"].rolling(10).mean(), lw=1.8, color=COLOR[m], label=f"{SH[m]}（10 期均值）")
        ax[1].plot(g["date"], g["ic"].cumsum() / np.arange(1, len(g) + 1), lw=1.6, color=COLOR[m], label=SH[m])
    ax[0].axhline(0, color="#334155", lw=0.8)
    ax[0].set_title("② 每个决策日的 IC（细线）与 10 期滚动均值（粗线）", fontsize=10)
    ax[0].legend(fontsize=7.5); ax[0].grid(alpha=0.25)
    ax[1].set_title("③ 累计平均 IC（到这一天为止的均值）", fontsize=9.5)
    ax[1].axhline(0, color="#334155", lw=0.8)
    ax[1].legend(fontsize=7.5); ax[1].grid(alpha=0.25)
    for a in ax:
        a.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        for lab in a.get_xticklabels():
            lab.set_fontsize(7.5)
    fig.tight_layout()
    p = FIG / "fig1_IC时间序列.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_decile(dec):
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    w = 0.38
    for i, m in enumerate(dec.columns):
        ax.bar(np.arange(10) + (i - 0.5) * w, dec[m].values, width=w, color=COLOR[m], label=SH.get(m, m))
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"{i+1}" for i in range(10)], fontsize=8.5)
    ax.set_xlabel("按预测分数从低到高分十档", fontsize=8.5)
    ax.set_ylabel("未来 5 日平均收益（%）", fontsize=8.5)
    ax.set_title("④ 十分位检验：分数高的那一档，未来 5 日是不是真的涨得多", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig2_十分位.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_ic_to_ir():
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ics = np.linspace(0, 0.1, 101)
    for br, lab in ((20, "BR=20（低频/集中）"), (50, "BR=50（周频 300 只）"), (100, "BR=100（更分散）")):
        ax.plot(ics, ics * np.sqrt(br), lw=1.6, label=lab)
    ax.set_xlabel("IC", fontsize=8.5)
    ax.set_ylabel("年化信息比率 IR ≈ IC × √BR", fontsize=8.5)
    ax.set_title("⑤ IC 怎么变成钱：主动管理基本定律 IR ≈ IC × √(下注次数)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_IC到IR.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_attrib(att, orth):
    """⑥ IC 归因：这点排序能力是谁挣的。"""
    lab = ["零样本\n斜率原值", "零样本\n去σ残差", "零样本\nscore",
           "微调\n斜率原值", "微调\n去σ残差", "微调\nscore", "纯低波动\n(−σ20)"]
    col = ["#f59e0b", "#f59e0b", "#f59e0b", "#1d4ed8", "#1d4ed8", "#1d4ed8", "#059669"]
    alpha_ = [0.45, 0.75, 1.0, 0.45, 0.75, 1.0, 0.9]

    def s(x):
        icir = x.mean() / x.std(ddof=1)
        return x.mean(), icir * np.sqrt(len(x))

    vals = [s(orth["ic_bs"]), s(orth["ic_bres"]), s(att["ic_b"]),
            s(orth["ic_fs"]), s(orth["ic_fres"]), s(att["ic_f"]), s(att["ic_negsig"])]
    icv = [v[0] for v in vals]
    tv = [v[1] for v in vals]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.32})
    ax = axes[0]
    bars = ax.bar(range(len(icv)), icv, color=col, alpha=0.9, edgecolor="none", width=0.62)
    for i, b in enumerate(bars):
        b.set_alpha(alpha_[i])
    ax.axhline(0, color="#334155", lw=0.9)
    ax.axhline(0.03, color="#dc2626", lw=1.0, ls="--")
    ax.text(-0.45, 0.0335, "周频可用门槛 0.03", color="#dc2626", fontsize=7.2, ha="left")
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, fontsize=7.4)
    ax.set_ylim(min(icv) * 1.35, max(icv) * 1.22)
    ax.set_ylabel("IC 均值（未来 5 日）", fontsize=8.5)
    ax.set_title("⑥ 归因：把分数拆开看，谁在贡献排序能力", fontsize=10)
    for i, v in enumerate(icv):
        ax.annotate(f"{v:+.4f}", (i, v), textcoords="offset points", xytext=(0, 3 if v >= 0 else -9),
                    ha="center", fontsize=7.0, color="#111827")
    ax.grid(alpha=0.2, axis="y")

    ax2 = axes[1]
    ax2.barh(range(len(tv)), tv, color=col, alpha=0.85, edgecolor="none")
    for i, b in enumerate(ax2.patches):
        b.set_alpha(alpha_[i])
    ax2.axvline(0, color="#334155", lw=0.9)
    ax2.axvline(2, color="#dc2626", lw=1.0, ls="--")
    ax2.axvline(-2, color="#dc2626", lw=1.0, ls="--")
    ax2.set_yticks(range(len(lab)))
    ax2.set_yticklabels([x.replace("\n", " ") for x in lab], fontsize=7.0)
    ax2.set_xlim(min(tv) - 1.2, max(tv) + 1.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("t 值（|t|>2 才算不是碰巧）", fontsize=8.5)
    ax2.set_title("显著性", fontsize=9.5)
    ax2.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    p = FIG / "fig4_归因.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_train(meta, log):
    """⑦ 微调到底学进去了什么：训练损失一路降，验证 MAE 也确实改善。"""
    v = log.dropna(subset=["val_mae"])
    v = v[v["step"] >= 1000]           # 前 500 步曾发散（MAE 2.46），单独在正文里说明
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    ax = axes[0]
    ax.plot(v["step"], v["val_mae"], "o-", ms=3, lw=1.4, color="#1d4ed8", label="验证集 MAE（log 价格）")
    ax.axhline(meta["val_before"]["mae"], color="#dc2626", lw=1.1, ls="--", label="微调前")
    ax.set_xlabel("训练步", fontsize=8.5)
    ax.set_ylabel("MAE", fontsize=8.5)
    ax.set_title("⑦ 微调在「验证集损失」上确实变好了（纵轴已放大）", fontsize=9.8)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    before = [meta["val_before"]["loss"], meta["val_before"]["mae"]]
    after = [meta["val_best"]["loss"], meta["val_best"]["mae"]]
    x = np.arange(2)
    ax2.bar(x - 0.19, before, width=0.36, color="#f59e0b", label="微调前")
    ax2.bar(x + 0.19, after, width=0.36, color="#1d4ed8", label="微调后（最优）")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["pinball 损失", "MAE"], fontsize=8.5)
    ax2.set_ylim(0, max(before + after) * 1.28)
    ax2.set_title("损失降了，但这是「序列形状」的功劳", fontsize=9.2)
    for i, (b, a) in enumerate(zip(before, after)):
        ax2.annotate(f"{b:.4f}", (i - 0.19, b), textcoords="offset points", xytext=(0, 2),
                     ha="center", fontsize=7, rotation=90)
        ax2.annotate(f"{a:.4f}", (i + 0.19, a), textcoords="offset points", xytext=(0, 2),
                     ha="center", fontsize=7, rotation=90, color="#1d4ed8", fontweight="bold")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig5_训练.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    S = pd.read_csv(OUT / "as_ic_summary.csv")
    D = pd.read_parquet(OUT / "as_ic_daily.parquet")
    dec = pd.read_csv(OUT / "as_decile_mean.csv", index_col=0)
    att = pd.read_parquet(OUT / "as_ic_attrib.parquet")
    orth = pd.read_parquet(OUT / "as_ic_orth.parquet")
    meta = json.load(open(OUT / "as_meta.json", encoding="utf-8")) if (OUT / "as_meta.json").exists() else {}
    fmeta = json.load(open(BASE / "finetune_timesfm3/remote_gpu_20261202/as/finetune_meta.json",
                           encoding="utf-8"))
    log = pd.read_csv(BASE / "finetune_timesfm3/remote_gpu_20261202/as/lora_as_A_train_log.csv")

    say("[fig]")
    f0 = fig_sim()
    f1 = fig_ic_series(D)
    f2 = fig_decile(dec)
    f3 = fig_ic_to_ir()
    f4 = fig_attrib(att, orth)
    f5 = fig_train(fmeta, log)

    st = S.set_index("model")
    st.index = [{"base": "零样本", "ftas": "微调"}.get(i, i) for i in st.index]
    tab = st[["ic_mean", "icir", "t", "win_rate", "ic_raw", "ls", "ls_t"]].rename(
        columns={"ic_mean": "IC均值", "icir": "ICIR", "t": "t值", "win_rate": "IC>0占比%",
                 "ic_raw": "斜率原值IC", "ls": "多空差%", "ls_t": "多空t值"})
    tab.index.name = "模型"

    def g(m, k):
        return float(S[S["model"] == m][k].iloc[0])

    def st2(series):
        icir = series.mean() / series.std(ddof=1)
        return series.mean(), icir, icir * np.sqrt(len(series))

    ic_b, ic_f = g("base", "ic_mean"), g("ftas", "ic_mean")
    t_b, t_f = g("base", "t"), g("ftas", "t")
    b_slope, _, t_bs = st2(orth["ic_bs"])
    f_slope, _, t_fs = st2(orth["ic_fs"])
    b_res, _, t_bres = st2(orth["ic_bres"])
    f_res, _, t_fres = st2(orth["ic_fres"])
    vol_ic, _, t_vol = st2(att["ic_negsig"])
    bias_b = att["b_slope_mean"].mean()
    bias_f = att["f_slope_mean"].mean()
    corr_bf = att["corr_bf"].mean()
    n_tr = fmeta["n_train"]
    n_va = fmeta["n_val"]
    tmin = fmeta["train_minutes"]

    a_tab = pd.DataFrame(
        [["零样本 · 斜率原值（预测5日涨幅）", b_slope, t_bs],
         ["零样本 · 斜率去掉波动成分（残差）", b_res, t_bres],
         ["零样本 · score = 斜率 ÷ (σ20×√5)", ic_b, t_b],
         ["微调 · 斜率原值（预测5日涨幅）", f_slope, t_fs],
         ["微调 · 斜率去掉波动成分（残差）", f_res, t_fres],
         ["微调 · score = 斜率 ÷ (σ20×√5)", ic_f, t_f],
         ["参照：纯低波动因子（−σ20，不含任何模型）", vol_ic, t_vol]],
        columns=["分数版本", "IC均值", "t值"]).set_index("分数版本")

    md = []
    A = md.append
    A("# 中证1000：用微调模型做逐股预测，IC 到底是多少？")
    A("")
    A("> **报告日期**：2026-12-02　**检验窗口**：2024-07-01 ~ 2026-11-18（2.4 年、120 个周频截面、每次 1,000 只）")
    A("> **训练/验证**：微调只用 **≤2023-12-31** 的数据，2024 上半年做早停验证，**2024 下半年以后完全没参与训练**")
    A("> **分数定义**：`score = 预测的未来 5 日对数涨幅 ÷ (σ20 × √5)`（风险调整后的斜率）")
    A("> **代码/数据**：`cs1000/{as_panel,as_ic}.py`、`finetune_timesfm3/code/ft_data5.py`、`tf_leg_lab/as_fc.py`；"
      "云端 4090 训练 50 分钟，推理 11.6 万窗 × 2 模型 8 分钟")
    A("")
    A("<div class='big'>")
    A("")
    A(f"**一句话结论**：零样本模型 IC = **{ic_b:+.4f}**（t={t_b:+.2f}），微调后 IC = **{ic_f:+.4f}**（t={t_f:+.2f}）"
      f"——**微调没有提高，反而低了 {abs(ic_f - ic_b):.4f}。**"
      f"再往下拆一层更难看：把「低波动」这一个老掉牙的因子单独拿去测，IC 就有 **{vol_ic:+.4f}**，"
      f"**比两个模型的分数都高**。也就是说，模型分数里那点排序能力，大头来自「除以波动」这一步，"
      "而不是来自「预测方向」。**结论：拿 TimesFM 微调去猜 A 股个股涨跌，这条路走不通——它会预测波动，不会预测谁比谁强。**")
    A("")
    A("</div>")
    A("")
    A("## 0. 先讲清楚：IC 是什么")
    A("")
    A("### 0.1 一句话")
    A("")
    A("**IC（Information Coefficient，信息系数）= 你给的「预测排序」和「实际收益排序」有多像。**")
    A("")
    A("每一天，我们对 1,000 只股票各给一个分数（这次是「模型预测的未来 5 日涨跌幅」除以波动），"
      "把它们从高到低排队；五天后再看这 1,000 只股票真实涨跌，也排一次队。"
      "**这两个队列的相关系数，就是当天的 IC。**")
    A("")
    A(f"![IC 示意](figs/{f0.name})")
    A("")
    A("左图是「IC≈0」：分数高的一档和分数低的一档，未来收益看不出区别——白干；"
      "中图是「IC=0.05」：分数越高，未来的平均收益越高（红线往上走），这就是一个**能用的因子**；"
      "右图是「IC=0.15」：非常陡，但在真实 A 股里这么高通常意味着**用了未来信息**。")
    A("")
    A("### 0.2 为什么用「秩相关」而不是普通相关系数")
    A("")
    A("股票收益有极端值（一个涨停 20%、一个暴雷 −50%），普通相关系数会被几根极端值带偏。"
      "秩相关（Spearman）只看「谁排在前面」，不看幅度，**更稳、更接近我们真正关心的「选股排序能力」**。"
      "所以业界说 IC，默认就是 Spearman IC。")
    A("")
    A("### 0.3 数字怎么读（重要）")
    A("")
    A("| IC | 通俗解释 | 现实里的含义 |")
    A("|---|---|---|")
    A("| 0 | 完全没用 | 等于掷骰子 |")
    A("| 0.01 ~ 0.02 | 极弱 | 统计上常常和 0 分不开；扣完成本基本为负 |")
    A("| **0.03 ~ 0.05** | **能用的因子**（周频选股） | 可以做成 IR 0.3~0.7 的策略 |")
    A("| 0.05 ~ 0.10 | 很强 | 需要非常好的数据/执行，或者很短周期 |")
    A("| > 0.2 | 强得可疑 | **先怀疑数据泄漏（未来信息）** |")
    A("")
    A("**关键认知：IC 不是「准确率」。** IC=0.05 时，你在 100 只票里挑前 30 只，"
      "大概只有 52~55 只会比中位数好——听起来很少，但配上 1,000 只的宽度和频繁下注，就能变成钱（见 0.5）。"
      "IC 也**不是每天都为正**：IC 0.05 的好因子，通常有 40%~45% 的交易日 IC 是负的。")
    A("")
    A("### 0.4 ICIR 与 t 值：这个 IC 是不是碰巧")
    A("")
    A("只有「平均 IC」不够，还要看它稳不稳：")
    A("")
    A("```")
    A("ICIR = 平均 IC ÷ IC 的标准差           （越大越稳）")
    A("t 值 = ICIR × √(截面数)                （|t| > 2 才算「大概率不是碰巧」）")
    A("```")
    A("")
    A("举例：120 个截面、平均 IC 0.02、IC 标准差 0.08 → ICIR = 0.25、t = 2.7，"
      "**统计上显著**；但如果平均 IC 0.005、标准差 0.09 → t = 0.6，就是噪声。")
    A("")
    A("### 0.5 IC 怎么变成钱（这条一定要懂）")
    A("")
    A("主动管理基本定律：**年化信息比率 IR ≈ IC × √BR**，BR 是「一年里独立下注的次数」。")
    A("")
    A(f"![IC 到 IR](figs/{f3.name})")
    A("")
    A("| 场景 | IC | BR | 年化 IR | 大约值不值得做 |")
    A("|---|---:|---:|---:|---|")
    A("| 周频、300 只、集中持仓 | 0.02 | 50 | 0.14 | 扣成本后基本白干 |")
    A("| 周频、300 只 | 0.03 | 50 | 0.21 | 勉强，看成本 |")
    A("| 周频、300 只 | 0.05 | 50 | 0.35 | 可以做 |")
    A("| 日频、1,000 只 | 0.03 | 100 | 0.30 | 但日频成本高得多 |")
    A("")
    A("**换算成本**：周频换手 100%、双边成本 0.3%，一年 52 周 → 成本约 **15.6%/年**；"
      "如果超额只有 IR 0.2（对应超额 ~2~3%/年），**扣完成本是负的**。"
      "这就是为什么 0.02 的 IC 在 A 股几乎没有商业价值。")
    A("")
    A("### 0.6 四个常见的坑（我们这次专门避开了）")
    A("")
    A("1. **未来信息**：用「现在」的中证1000 成分和权重去回测历史，会把「后来涨上去才被纳入」的股票提前买入。"
      "历史实测这种口径能虚增 **~9 个百分点/年**。本次用**流通市值时点复刻**（`rebal.parquet`，52 期），"
      "每个决策日只用当期成分打分。")
    A("2. **幸存者偏差**：只用现在还在上市的股票，会漏掉退市的烂票。本次训练用「曾进过成分的 2,449 只」，"
      "测试期（2024-07 之后）影响较小，但仍需在结论里打折。")
    A("3. **多重检验**：反复换参数挑最好的 IC，等于偷看答案。本次**两组模型用完全相同的分数定义、同一批股票、同一批日期**，"
      "而且微调的早停只用 2024 上半年，测试期一次没碰。")
    A("4. **IC 不等于 PnL**：IC 高但涨停买不进、成交额太小、成本太高，一样赚不到钱。所以本报告只下「预测层」的结论，"
      "**不宣称策略收益**。")
    A("")
    A("## 1. 这次怎么做的（保证公平）")
    A("")
    A("| 项 | 设置 |")
    A("|---|---|")
    A("| 股票池 | 中证1000 时点成分（每月按流通市值 801~1800 名复刻，52 期，每期 1,000 只） |")
    A(f"| 训练数据 | 2,449 只曾入选股票的日线，**2020-01 ~ 2023-12-31**（{n_tr:,} 个训练窗，ctx=256、hor=32） |")
    A(f"| 早停验证 | 2024-01-01 ~ 2024-06-30（{n_va:,} 窗，只用于挑 LoRA 权重） |")
    A(f"| 测试 | **2024-07-01 ~ 2026-11-18**，每 5 个交易日一个截面，共 {len(D[D['model']=='base'])} 期、"
      f"{len(D[D['model']=='base']) * 1000:,} 个「股票×日期」样本 |")
    A("| 输入 | log 后复权价 + 4 个协变量（20 日波动、日收益绝对值、log 成交额、换手率），协变量按训练期标准化 |")
    A("| 微调方式 | LoRA（r=8, α=16，注入 200 个 Linear，可训练 7.13M / 334.8M = 2.13%），12,000 步 |")
    A("| 分数 | 预测未来 5 日对数收益 ÷ (σ20×√5) |")
    A("| 结果变量 | 未来 5 个交易日收盘→收盘对数收益 |")
    A("")
    A("## 2. 实测结果")
    A("")
    A(md_table(tab, "{:+.4f}"))
    A("")
    A(f"（共 {len(D[D['model']=='base'])} 个周频截面、每次 1,000 只；"
      f"零样本 IC 标准差 {g('base','ic_std'):.4f}、微调 {g('ftas','ic_std'):.4f}）")
    A("")
    A(f"![IC 时间序列](figs/{f1.name})")
    A("")
    A(f"![十分位](figs/{f2.name})")
    A("")
    A("### 2.1 怎么读")
    A("")
    A(f"- **IC 均值**：零样本 **{ic_b:+.4f}**、微调 **{ic_f:+.4f}**。按 §0.3 的量表，零样本勉强摸到「能用的下限」，"
      "微调掉到「极弱」区间。**方向反了。**")
    A(f"- **t 值**：{t_b:+.2f} / {t_f:+.2f}。两个都 >2，说明「不是纯噪声」；但 >2 只代表「有点东西」，不代表「够用」。")
    A(f"- **IC>0 的截面占比**：{g('base','win_rate'):.1f}% / {g('ftas','win_rate'):.1f}%——"
      f"微调版反而更「稳定地正」，但每期正得更少（IC 更小），这是典型的「变得更保守、更没信息」。")
    A(f"- **多空差（前30% − 后30%，5 日）**：{g('base','ls'):+.2f}% / {g('ftas','ls'):+.2f}%（t={g('base','ls_t'):+.2f} / "
      f"{g('ftas','ls_t'):+.2f}）——5 天差 0.2% 左右，**1,000 只股票做多做空各 300 只，只赚 0.2%，还不够两边的手续费**。")
    A("- **十分位图**：理想因子应第 1 档到第 10 档单调上升。零样本前半段是单调的（第 1 档 −0.18% → 第 7 档 +0.22%），"
      "但最上面三档塌了；微调版则完全不单调（第 3、4 档甚至是负的，第 10 档又突然最高）。"
      "**这种形状基本等于「没有可靠的排序」。**")
    A("")
    A("## 3. 归因：这点 IC 到底是谁挣的（本节是重点）")
    A("")
    A("IC 里混了两样东西：**分子（预测涨多少）**和**分母（除以波动）**。"
      "为了弄清楚功劳归谁，我们把分数拆成 5 个版本，再加一个「完全不用模型」的对照：")
    A("")
    A(md_table(a_tab, "{:+.4f}"))
    A("")
    A(f"![归因](figs/{f4.name})")
    A("")
    A("读这张表，一共三件事：")
    A("")
    A(f"**(1) 零样本模型「确实有一点点方向能力」。** 直接用斜率原值（不除波动），IC = {b_slope:+.4f}（t={t_bs:+.2f}）；"
      f"把波动成分用横截面回归剔掉之后，还剩 IC = {b_res:+.4f}（t={t_bres:+.2f}）。"
      "这两个数是**真的在做横截面选股**，虽然很弱（0.02~0.04 之间，勉强算「能用」的下沿）。")
    A("")
    A(f"**(2) 除以波动反而稀释了信号。** 零样本 score 的 IC（{ic_b:+.4f}）低于斜率原值（{b_slope:+.4f}），"
      "说明「σ20」这个分母本身在引入噪声——它把一个弱信号和一个强因子（低波动）混在一起，互相打架。")
    A("")
    A(f"**(3) 微调把方向能力打没了。** 微调后的斜率原值 IC = **{f_slope:+.4f}**（t={t_fs:+.2f}，**负的**），"
      f"剔掉波动后只剩 **{f_res:+.4f}**（t={t_fres:+.2f}，等于 0）。"
      f"而「纯低波动因子（−σ20）」的 IC 有 **{vol_ic:+.4f}**（t={t_vol:+.2f}）——**比两个模型的任何分数都高**。")
    A("")
    A("> **一句话**：模型分数看起来有 IC，一大半是「低波动股票更容易涨」这个众所周知的 A 股现象在撑场面，"
      "**不是 TimesFM 猜对了方向**。把这一层剥掉以后，微调版的贡献是 **0**（t=0.19）。")
    A("")
    A("## 4. 微调到底改了什么？（为什么「损失变好」却「IC 变差」）")
    A("")
    A(f"![训练](figs/{f5.name})")
    A("")
    A(f"先说训练本身是成功的：4090 上 {tmin:.0f} 分钟、{fmeta['steps']:,} 步，"
      f"验证集 pinball {fmeta['val_before']['loss']:.5f} → **{fmeta['val_best']['loss']:.5f}**，"
      f"MAE {fmeta['val_before']['mae']:.5f} → **{fmeta['val_best']['mae']:.5f}**"
      f"（**−{100*(1-fmeta['val_best']['mae']/fmeta['val_before']['mae']):.1f}%**）。"
      "但注意曲线起点前面有一次发散：**第 500 步验证 MAE 一度冲到 2.46**（学习率 3e-3 偏大），1000 步后收敛到 0.077，之后才缓慢下探。"
      "模型确实「学进去了」——但学进去的是什么？")
    A("")
    A(f"1. **它学的是「平均值」，不是「排序」。** 微调版的预测斜率，横截面平均是 **{bias_f:+.4f}**（≈ 5 天涨 2.4%），"
      f"零样本是 {bias_b:+.4f}。训练期（2021~2023）A 股整体上行，而训练目标是**原始 log 价格、没做横截面去均值**，"
      "于是模型学成了「预测大家都会涨」。**这对损失函数是好事（少犯大错），对排序是灾难（人人都涨等于没排序）。**")
    A(f"2. **排序被彻底改写。** 两个模型 score 的每日横截面秩相关只有 **{corr_bf:.2f}**——"
      "同一个基础模型、同一批输入，微调后几乎换了一套排序。而新排序的 IC 更低。")
    A("3. **和另外几条线的结论拼起来看，完全一致**：")
    A("")
    A("| 检验（都是本机同一套流程） | 微调带来的变化 |")
    A("|---|---|")
    A("| 波动率预测·商品日频 87 品种（MAE） | 0.1580 → **0.1493（−5.5%）** ✅ |")
    A("| 波动率预测·期权池 20 日（MAE） | 0.3007 → **0.2751（−8.5%）** ✅ |")
    A("| 波动率预测·换向 IC（横截面） | 0.358 → **0.476（+33%）** ✅ |")
    A("| 价格路径·商品时序 IC（同品种择时） | 0.184 → **0.238（t 5.95→8.89）** ✅ |")
    A("| 价格路径·商品横截面 IC（选品种） | −0.018 → +0.026（**都不显著**） ⚠️ |")
    A(f"| **价格路径·中证1000 横截面 IC（选股票）** | **{ic_b:+.4f} → {ic_f:+.4f}** ❌ |")
    A("")
    A("**规律非常清楚：TimesFM 微调擅长「这个东西自己接下来波动多大、往哪走」（时序），"
      "不擅长「这批东西里谁比谁强」（横截面）。** 而选股恰恰是纯粹的横截面问题。")
    A("")
    A("## 5. 结论")
    A("")
    A(f"1. **微调在 A 股个股上「有损失、没信息」**：IC 从 {ic_b:+.4f} 掉到 {ic_f:+.4f}，"
      f"去掉波动成分后残差 {f_res:+.4f}（t={t_fres:+.2f}），统计上等于 0；")
    A(f"2. **零样本那点 IC 也基本是「低波动因子」借来的**：纯 −σ20 的 IC（{vol_ic:+.4f}）比模型分数（{ic_b:+.4f}）还高，"
      "说明模型没提供低波动之外的增量信息；")
    A(f"3. **按基本定律折算**：即使拿零样本的残差 IC（{b_res:+.4f}）去做周频 300 只选股，"
      f"年化 IR 也只有 {b_res * np.sqrt(50):.2f}，扣掉周频 ≈15%/年的成本后**不赚钱**；")
    A("4. **所以「每日全股预测 → 按斜率选前 30% → 配一手股指期货做增强」这个方案，不建议继续做。** "
      "继续做下去最好的结果，是重造一个「低波动因子」——而这个因子不用模型、直接用 σ 排序就能得到，成本为零；")
    A("5. **如果非要在这条线上再试一次**，唯一有意义的口径是：**把斜率对 σ 做横截面正交化**，"
      f"只用残差排序（零样本残差 IC {b_res:+.4f}，t={t_bres:+.2f}），并把持有期从 5 日拉到 20 日、"
      "下注次数从 116 次降到 30 次——但这条路的上限（IR≈0.16）也仍然在成本线以下。")
    A("")
    A("## 6. 本次花了多少（云 GPU）")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 训练 | {fmeta['steps']:,} 步 LoRA（{n_tr:,} 训练窗），4090 约 {tmin:.0f} 分钟 |")
    A("| 推理 | 2 模型 × 116 个截面 × 约 1,000 只 ≈ 23.2 万个窗口，云端 **474 秒** |")
    A("| 数据上行 | 152 MB（26 秒） |")
    A("| 费用 | 约 3 元（实例用过即停） |")
    A("| 本机等价 | 推理约 13 小时，训练在 CPU 上无法完成 |")
    A("")
    A("## 7. 术语表")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| IC | 信息系数：预测排序与实际收益排序的秩相关 |")
    A("| Spearman | 秩相关，只看顺序不看幅度，抗极端值 |")
    A("| 截面 | 同一个交易日上所有股票的横截面 |")
    A("| ICIR | 平均 IC ÷ IC 标准差，衡量信号的稳定性 |")
    A("| t 值 | ICIR × √截面数；\\|t\\|>2 才算统计显著 |")
    A("| BR（breadth） | 一年里独立下注的次数 |")
    A("| IR | 信息比率 = 超额收益 ÷ 跟踪误差 |")
    A("| 多空差 | 分数最高 30% 的收益 − 最低 30% 的收益 |")
    A("| 十分位 | 按分数分 10 档，看每档未来收益是否单调 |")
    A("| 正交化 | 把斜率里「和波动相关」的那部分减掉，只看波动解释不了的部分 |")
    A("| LoRA | 冻结主干、只训练两个小矩阵的微调法（这次只训 2.13% 参数） |")
    A("| 前视/幸存者偏差 | 用了未来信息 / 只留活下来的股票，都会让回测虚高 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型能力测评，不构成投资建议。样本 2.4 年、只用代理成分与权重，历史表现不代表未来。")
    A("")

    md = "\n".join(md)
    stem = "00_中证1000_IC检验"
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "中证1000_IC检验_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
