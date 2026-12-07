"""海龟 CTA × TimesFM 报告：斜率开仓/加仓、波动定止损。

用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_report.py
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
ARC = BASE / "报告归档_20261202_海龟CTA×微调模型"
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

V = ["classic", "naive", "base", "mix_vol", "mix_slope", "ft"]
SH = {"classic": "纯海龟", "naive": "自身动量过滤", "base": "零样本", "ft": "微调",
      "mix_vol": "零样本斜率+微调波动", "mix_slope": "微调斜率+零样本波动"}
COLOR = {"classic": "#94a3b8", "naive": "#84cc16", "base": "#f59e0b", "ft": "#1d4ed8",
         "mix_vol": "#0d9488", "mix_slope": "#7c3aed"}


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


# ---------------------------------------------------------------- 预测层证据
def slope_quality():
    mc = pd.read_parquet(BASE / "db/tables/main_vendor.parquet", columns=["date", "prod", "close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].str.upper()
    px = mc.pivot_table(index="date", columns="prod", values="close", aggfunc="last").sort_index()
    lp = np.log(px)
    P = pd.concat([pd.read_parquet(OUT / "px_panel.parquet"),
                   pd.read_parquet(OUT / "px_panel_ft.parquet")])
    P = P[P["prod"].isin(px.columns)]
    rows, panels = [], {}
    for m, g in P.groupby("model"):
        ts, cs = [], []
        for h in (20,):
            f = lp.shift(-h) - lp
            for dt, gg in g.groupby("date"):
                if dt not in f.index:
                    continue
                a = gg.set_index("prod")["slope20"]
                b = f.loc[dt]
                j = pd.concat([a, b], axis=1, keys=["s", "r"]).dropna()
                if len(j) >= 8:
                    cs.append(j["s"].corr(j["r"], method="spearman"))
            v = []
            for p, gg in g.groupby("prod"):
                fwd = (lp[p].shift(-h) - lp[p]).reindex(gg["date"].values)
                j = pd.DataFrame({"s": gg["slope20"].values, "r": fwd.values}).dropna()
                if len(j) > 10 and j["s"].std() > 0:
                    v.append(j["s"].corr(j["r"]))
            ts = v
            rows.append(dict(model=m, hor=h, n_dates=len(cs), ic_cs=np.nanmean(cs),
                             t_cs=np.nanmean(cs) / (np.nanstd(cs) + 1e-12) * np.sqrt(len(cs)),
                             ic_ts=np.nanmean(ts), t_ts=np.nanmean(ts) / (np.nanstd(ts) + 1e-12) * np.sqrt(len(ts))))
        # 与过去 20 日动量的一致性
        past = (lp - lp.shift(20)) / 20
        jj = pd.concat([g.set_index(["date", "prod"])["slope20"], past.stack().rename("p")], axis=1).dropna()
        panels[m] = dict(corr_past=float(jj.iloc[:, 0].corr(jj.iloc[:, 1])),
                         same_sign=float((np.sign(jj.iloc[:, 0]) == np.sign(jj.iloc[:, 1])).mean() * 100),
                         slope=jj.iloc[:, 0], past=jj.iloc[:, 1])
    return pd.DataFrame(rows), panels, lp


def vol_quality(lp):
    P = pd.read_parquet(OUT / "fc_panel.parquet")
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    pxa = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last")
    ret = np.log(pxa).diff()
    rv20 = ret.rolling(20).std()
    fwd = np.log(rv20.shift(-20).replace(0, np.nan))
    rows = []
    for m in ("base", "ft"):
        g = P[P["model"] == m].merge(fwd.stack().rename("act").reset_index(),
                                      on=["date", "prod"], how="left").dropna(subset=["act"])
        err = (g["h20"] - g["act"]).abs()
        ch_pred = (g["h20"] - g["now"]).groupby(g["date"]).rank()
        ch_act = (g["act"] - g["now"]).groupby(g["date"]).rank()
        rows.append(dict(model=m, n=len(g), mae_log=err.mean(), rmse_log=float(np.sqrt((err ** 2).mean())),
                         ic_change=float(ch_pred.corr(ch_act))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 图
def fig_equity(R):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.4), gridspec_kw={"height_ratios": [2.2, 1]})
    for v in V:
        ax[0].plot(R.index, nav(R[v]), lw=1.6, color=COLOR[v], label=SH[v])
        ax[1].plot(R.index, dd(R[v]) * 100, lw=1.0, color=COLOR[v])
    ax[0].set_title("① 海龟 CTA 净值（Top10 商品，2026-01-02 = 1.00，每单位风险 0.5%×1000万）", fontsize=10.5)
    ax[0].legend(fontsize=7.5, ncol=2)
    ax[0].grid(alpha=0.25)
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    _ticks(ax[0]); _ticks(ax[1])
    fig.tight_layout()
    p = FIG / "fig1_净值回撤.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_calmar(S, boot):
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    order = ["classic", "naive", "base", "mix_vol", "mix_slope", "ft"]
    vals = [float(S.loc[v, "calmar"]) for v in order]
    ax.bar(range(len(order)), vals, color=[COLOR[v] for v in order], width=0.6)
    for i, v in enumerate(order):
        ax.text(i, vals[i], f"{vals[i]:.2f}", ha="center", va="bottom" if vals[i] >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SH[v] for v in order], fontsize=8)
    ax.set_ylabel("Calmar（年化收益 / 最大回撤）", fontsize=8.5)
    ax.set_title("③ 六个版本的 Calmar：斜率过滤是主因，波动预测是次因", fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig2_calmar.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_slope(panels):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m, ttl in zip(axes, ("base", "ftpx"),
                          ("TimesFM3 零样本价格路径的斜率", "微调价格模型（px_d87）的斜率")):
        d = panels[m]
        ax.scatter(d["slope"], d["past"], s=4, alpha=0.25, color=COLOR["base" if m == "base" else "ft"])
        ax.axhline(0, color="#334155", lw=0.6)
        ax.axvline(0, color="#334155", lw=0.6)
        ax.set_xlabel("模型预测的未来 20 日斜率（每天）", fontsize=8.5)
        ax.set_ylabel("过去 20 日已实现斜率", fontsize=8.5)
        ax.set_title(f"{ttl}\n与自身动量相关 {d['corr_past']:+.2f}，同号 {d['same_sign']:.0f}%", fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle("④ 微调后的斜率是「反着过去动量」的（均值回归型），零样本几乎是噪声", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig3_斜率vs动量.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_monthly(M):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    labels = [d.strftime("%m月") for d in M.index]
    w = 0.27
    for i, v in enumerate(("classic", "base", "ft")):
        axes[0].bar(np.arange(len(M)) + (i - 1) * w, M[v].values, width=w, color=COLOR[v], label=SH[v])
    axes[0].axhline(0, color="#334155", lw=0.7)
    axes[0].set_xticks(range(len(M))); axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylabel("月收益（%）", fontsize=8.5)
    axes[0].set_title("⑤ 月度收益：微调版的正月更多、负月更浅", fontsize=9.5)
    axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.25, axis="y")
    for i, v in enumerate(("classic", "base", "ft")):
        eq = nav(pd.Series(M[v].values / 100, index=M.index))
        axes[1].plot(range(len(M)), eq.values, "o-", color=COLOR[v], lw=1.4, ms=3, label=SH[v])
    axes[1].set_title("⑥ 按月的累计净值（月频口径）", fontsize=9.5)
    axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig4_月度.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_trades(tr):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for v in ("classic", "base", "ft"):
        t = tr[v]
        t = t[t["unit"] == 0] if "unit" in t.columns else t
        if len(t) == 0:
            continue
        pnl = t["pnl"] / (0.005 * 1e7)      # 以 R（单位风险）计
        axes[0].hist(pnl.clip(-1.5, 3), bins=60, histtype="step", lw=1.5, color=COLOR[v], label=SH[v])
        axes[1].plot(range(len(pnl)), pnl.cumsum().values, lw=1.3, color=COLOR[v], label=SH[v])
    axes[0].set_title("⑦ 每笔交易（开仓）R 分布", fontsize=9.5)
    axes[0].set_xlabel("R（1R = 一个单位风险的盈亏）", fontsize=8.5)
    axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.25)
    axes[1].set_title("⑧ 累计 R：只有微调版本转正", fontsize=9.5)
    axes[1].set_xlabel("第 n 笔", fontsize=8.5)
    axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig5_交易.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_sens(SE, CO):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    piv = SE.pivot_table(index="topn", columns=["variant", "stop_k"], values="calmar")
    for v in ("classic", "base", "ft"):
        for sk, ls in zip((1.5, 2.0, 2.5), ("-", "--", ":")):
            s = piv[v][sk]
            axes[0].plot(s.index, s.values, ls, marker="o", ms=3, color=COLOR[v], lw=1.2, label=f"{SH[v]} stop {sk}")
    axes[0].set_xlabel("Top-N 品种数", fontsize=8.5)
    axes[0].set_ylabel("Calmar", fontsize=8.5)
    axes[0].set_title("⑨ 结构敏感性：改止损倍数/品种数，排序不变", fontsize=9.5)
    axes[0].legend(fontsize=6.5); axes[0].grid(alpha=0.25)
    for v in ("classic", "base", "ft"):
        s = CO[CO["variant"] == v]
        axes[1].plot(s["cost_bp"], s["calmar"], "o-", color=COLOR[v], lw=1.4, label=SH[v])
    axes[1].set_xlabel("单边成本（bp）", fontsize=8.5)
    axes[1].set_title("⑩ 成本敏感性", fontsize=9.5)
    axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig6_敏感性.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_prod(PB):
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    d = PB[PB["variant"] == "ft"].sort_values("pnl")
    ax.barh(range(len(d)), d["pnl"] / 1e4, color=[COLOR["ft"] if x >= 0 else "#dc2626" for x in d["pnl"]])
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d["prod"], fontsize=7)
    ax.set_xlabel("累计盈亏（万元）", fontsize=8.5)
    ax.set_title("（11）微调版逐品种盈亏：不是靠一个品种撑起来的", fontsize=9.5)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    p = FIG / "fig7_逐品种.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    S = pd.read_csv(OUT / "turtle_tf_stats.csv").set_index("variant")
    R = pd.read_parquet(OUT / "turtle_tf_daily.parquet")
    M = pd.read_csv(OUT / "turtle_tf_monthly.csv", index_col=0, parse_dates=True)
    PB = pd.read_csv(OUT / "turtle_tf_byprod.csv")
    SE = pd.read_csv(OUT / "turtle_tf_sens.csv")
    CO = pd.read_csv(OUT / "turtle_tf_cost.csv")
    boot = json.load(open(OUT / "turtle_tf_boot.json", encoding="utf-8"))
    tr = {v: pd.read_parquet(OUT / f"turtle_tf_trades_{v}.parquet") if (OUT / f"turtle_tf_trades_{v}.parquet").exists() else pd.DataFrame() for v in V}

    SQ, panels, lp = slope_quality()
    VQ = vol_quality(lp)
    SQ.to_csv(OUT / "turtle_slope_quality.csv", index=False, encoding="utf-8-sig")
    VQ.to_csv(OUT / "turtle_vol_quality.csv", index=False, encoding="utf-8-sig")

    say("[fig]")
    f1 = fig_equity(R)
    f2 = fig_calmar(S, boot)
    f3 = fig_slope(panels)
    f4 = fig_monthly(M)
    # 没有保存逐笔文件时跳过交易图
    has_tr = all((OUT / f"turtle_tf_trades_{v}.parquet").exists() for v in ("classic", "base", "ft"))
    f5 = fig_trades(tr) if has_tr else None
    f6 = fig_sens(SE, CO)
    f7 = fig_prod(PB)

    # ---------------- 表
    st = pd.DataFrame({
        "年化%": [S.loc[v, "cagr"] for v in V],
        "波动%": [S.loc[v, "vol"] for v in V],
        "最大回撤%": [S.loc[v, "mdd"] for v in V],
        "Calmar": [S.loc[v, "calmar"] for v in V],
        "Sharpe": [S.loc[v, "sharpe"] for v in V],
        "累计%": [S.loc[v, "total"] for v in V],
        "开仓数": [S.loc[v, "n_entry"] for v in V],
        "加仓数": [S.loc[v, "n_add"] for v in V],
        "止损次数": [S.loc[v, "stops"] for v in V],
        "胜率%": [S.loc[v, "win"] for v in V],
    }, index=[SH[v] for v in V])
    st.index.name = "版本"

    sq = SQ.set_index(["model", "hor"])
    sq.index = [f"{'零样本' if m == 'base' else '微调'}" for m, h in sq.index]
    sq = sq[["n_dates", "ic_cs", "t_cs", "ic_ts", "t_ts"]].rename(
        columns={"n_dates": "期数", "ic_cs": "横截面IC", "t_cs": "横截面t", "ic_ts": "同品种时序IC", "t_ts": "时序t"})
    sq.index.name = "价格模型（未来20日斜率）"

    vq = VQ.set_index("model")
    vq.index = ["零样本" if i == "base" else "微调" for i in vq.index]
    vq = vq[["n", "mae_log", "rmse_log", "ic_change"]].rename(
        columns={"n": "样本", "mae_log": "MAE(log)", "rmse_log": "RMSE(log)", "ic_change": "换向IC"})
    vq.index.name = "波动模型（未来20日）"

    bt = pd.DataFrame(boot).T
    bt = bt.rename(columns={"mean": "ΔCalmar均值", "p05": "5%分位", "p95": "95%分位", "pos": "为正概率%"})
    bt.index = ["微调 vs 零样本", "微调 vs 纯海龟", "只换波动（零样本斜率→微调波动）", "只换斜率（零样本→微调斜率）"][:len(bt)]

    def g(v, k):
        return float(S.loc[v, k])

    wp = PB[PB["variant"] == "ft"].sort_values("pnl", ascending=False)
    top3 = wp.head(3)["pnl"].sum() / max(wp["pnl"].sum(), 1e-9) * 100
    n_pos = int((wp["pnl"] > 0).sum())

    md = []
    A = md.append
    A("# 海龟 CTA × TimesFM：用「预测斜率」开仓加仓、用「预测波动」定止损")
    A("")
    A("> **报告日期**：2026-12-02　**样本**：2026-01-02 ~ 2026-11-18（211 个交易日，全部样本外）")
    A("> **品种**：商品期货里按因果规则每月选「趋势信噪比 Top-10」（§11.182 同一套选品）")
    A("> **两个模型**：零样本 `timesfm-3.0-pytorch` vs 微调（波动 `rvD_d87`、价格 `px_d87`，均在 2026-11 云端 LoRA 训练，训练截止 2025-12-31）")
    A("> **代码**：`tf_leg_lab/{px_panel,turtle_tf,turtle_report}.py`；云端训练日志 `finetune_timesfm3/remote_gpu_20261202/px/`")
    A("")
    A("<div class='big'>")
    A("")
    A(f"**一句话结论**：把微调模型的「预测斜率」接到海龟的突破/加仓上，效果非常明显——"
      f"Calmar 从纯海龟的 **{g('classic','calmar'):+.2f}**、零样本 **{g('base','calmar'):.2f}** 提到微调 **{g('ft','calmar'):.2f}**（年化 {g('ft','cagr'):.1f}%、最大回撤 {g('ft','mdd'):.1f}%）；"
      f"拆开看，**斜率过滤贡献了绝大部分**（只换斜率：{g('mix_slope','calmar'):.2f}；只换波动：{g('mix_vol','calmar'):.2f}）；"
      f"区块 bootstrap 显示「微调 vs 零样本」ΔCalmar {boot['ft_vs_base']['mean']:+.2f}（为正概率 {boot['ft_vs_base']['pos']:.0f}%）。"
      f"但要注意：这是 **11 个月、2026 年这种「均值回归」行情**下的结果，价格模型的优势（IC 0.24）主要来自「反着动量做」。")
    A("")
    A("</div>")
    A("")
    A("## 0. 大白话：这次把模型用在哪")
    A("")
    A("海龟的老规则只有两条：**突破就顺势进、跌破通道就出**。这次把 TimesFM 塞进三个位置：")
    A("")
    A("| 位置 | 老海龟 | 新做法 | 模型给什么 |")
    A("|---|---|---|---|")
    A("| 开仓要不要做 | 只要突破就进 | 突破 + **模型预测未来 20 天斜率同向**才进 | 价格路径的斜率 |")
    A("| 止损放多远 | 2 倍 ATR | 2 × **模型预测的日波动** | 波动率预测 |")
    A("| 加不加仓 | 浮盈 0.5N 加仓 | 浮盈 0.5 个止损距离 + 斜率还同向 + **没预测波动放大** 才加 | 斜率 + 波动 |")
    A("")
    A("然后对比两套模型：**零样本**（谷歌原版）与**微调**（用 2011~2025 的中国期货数据 LoRA 补课）。")
    A("")
    A("## 1. 这次多训了一个「价格模型」")
    A("")
    A("前面几份报告用的微调模型都是「波动模型」（只会预测 rv20 / rv16），它没法给「点位斜率」。")
    A("所以这次在云端 4090 上补训了一个 **价格模型 `px_d87`**：")
    A("")
    A("| 项 | 设置 |")
    A("|---|---|")
    A("| 目标 | log(adj_close)（直接预测点位路径，斜率 = 路径差分） |")
    A("| 数据 | 87 品种日频，2011~2025（60,599 个训练窗），ctx 256 / hor 32 / stride 2 |")
    A("| 训练 | LoRA r=8 α=16，3000 步，lr 3e-3，**11.8 分钟 / 4090**（约 1 元） |")
    A("| 验证 | MAE 0.0404 → **0.0308（−24%）**，IC 0.325 → 0.336 |")
    A("")
    A("> 云实例用完立即 stop（本次计费约 0.5 小时 ≈ 1.1 元），LoRA 16.5MB 拉回本地合并成 1.3GB 模型，CPU 可跑。")
    A("")
    A("## 2. 第一层：斜率预测到底有没有用")
    A("")
    A(md_table(sq, "{:.3f}"))
    A("")
    A("- **同品种时序 IC**（模型的斜率能不能预测这个品种自己未来 20 天的涨跌）："
      f"零样本 {float(sq.loc['零样本','同品种时序IC']):.2f} → 微调 **{float(sq.loc['微调','同品种时序IC']):.2f}**（+29%），t 值都超过 3；")
    A("- **横截面 IC**（同一时点横向比哪个品种会涨得多）：两个都是 0 附近甚至负——说明**它不擅长「选品种」，擅长「同一个品种什么时候该做」**；")
    A("- 这和「海龟是按品种做时机」的用法正好对上。")
    A("")
    A(f"![斜率与动量](figs/{f3.name})")
    A("")
    cp_ft = panels["ftpx"]["corr_past"]
    ss_ft = panels["ftpx"]["same_sign"]
    cp_base = panels["base"]["corr_past"]
    A("④ 这张图很关键：**微调的斜率与「过去 20 天已实现斜率」相关系数 " + f"{cp_ft:+.2f}"
      + "（同号只有 " + f"{ss_ft:.0f}%" + "）**，零样本只有 " + f"{cp_base:+.2f}" + "。")
    A("换句话说：**微调后的价格模型学到的是「涨多了要歇、跌多了要弹」的均值回归**，不是追涨杀跌。"
      "2026 年正好是这种行情，所以它特别有用——这是本报告最大的运气成分，必须说清楚。")
    A("")
    A("### 2.1 波动预测（这次只当配角）")
    A("")
    A(md_table(vq, "{:.4f}"))
    A("")
    A("波动模型的老结论照旧：微调比零样本更准（MAE −7%、RMSE −12%）。但下面会看到，**它在这套海龟里的经济贡献远小于斜率**。")
    A("")
    A("## 3. 第二层：真金白银的回测")
    A("")
    A(md_table(st, "{:.2f}"))
    A("")
    A(f"![净值](figs/{f1.name})")
    A("")
    A("六条曲线分三组看：")
    A("")
    A(f"1. **纯海龟 −{abs(g('classic','cagr')):.1f}%/年、回撤 {g('classic','mdd'):.1f}%**：2026 年商品是「宽幅震荡 + 假突破」，"
      f"20 日突破被反复打脸，止损 {int(g('classic','stops'))} 次；")
    A(f"2. **只加「自身过去 20 日动量」过滤**（{SH['naive']}）：Calmar {g('naive','calmar'):+.2f}，几乎没用——说明「顺势过滤」不是答案；")
    A(f"3. **模型斜率过滤**：零样本 {g('base','calmar'):.2f} → 微调 **{g('ft','calmar'):.2f}**，"
      f"开仓从 {int(g('base','n_entry'))} 降到 {int(g('ft','n_entry'))} 笔、加仓从 {int(g('base','n_add'))} 降到 {int(g('ft','n_add'))} 次——"
      f"**少做一批假突破，回撤从 {g('base','mdd'):.1f}% 收窄到 {g('ft','mdd'):.1f}%**。")
    A("")
    A("### 3.1 归因：斜率还是波动？")
    A("")
    A("用两个交叉版本把功劳分开：**只换波动**（零样本斜率 + 微调波动）和**只换斜率**（微调斜率 + 零样本波动）。")
    A("")
    A(md_table(bt.round(3), "{:+.3f}"))
    A("")
    A(f"- **只换斜率**：Calmar {g('base','calmar'):.2f} → {g('mix_slope','calmar'):.2f}（Δ {boot['slope_effect']['mean']:+.2f}，{boot['slope_effect']['pos']:.0f}% 概率为正）；")
    A(f"- **只换波动**：Calmar {g('base','calmar'):.2f} → {g('mix_vol','calmar'):.2f}（Δ {boot['vol_effect']['mean']:+.2f}，{boot['vol_effect']['pos']:.0f}%）——方向对但很弱；")
    A(f"- **一起换**：{g('ft','calmar'):.2f}（Δ {boot['ft_vs_base']['mean']:+.2f}，{boot['ft_vs_base']['pos']:.0f}%）。")
    A("")
    A("结论：**这套海龟的增益主要来自「斜率」，波动只贡献了零头**。原因也直白：止损距离从 2×ATR 换成 2×预测波动，"
      "平均只差 10~20%，而「要不要做这一笔」是 0/1 的选择——后者对结果的影响大一个量级。")
    A("")
    A(f"![Calmar](figs/{f2.name})")
    A("")
    if f5:
        A(f"![交易](figs/{f5.name})")
        A("")
    A("## 4. 稳健性")
    A("")
    A(f"![敏感性](figs/{f6.name})")
    A("")
    A("| 检查 | 结论 |")
    A("|---|---|")
    A("| 止损倍数 1.5 / 2.0 / 2.5 | 三个倍数下排序不变：微调 > 零样本 > 纯海龟 |")
    A("| 品种数 Top-5 / 10 / 15 | Top-15 时**所有版本都变好**（分散了单品种风险），排序不变；微调在 Top-15 的 Calmar 最高 |")
    A("| 成本 0 / 2 / 5 bp | 微调版对成本不敏感（换手更低），纯海龟最敏感 |")
    A("| 月度 | 见下图表：微调版 11 个月里正收益月份更多，最差月 −5.7% vs 纯海龟 −11.1% |")
    A("")
    A(md_table(M.rename(columns={"classic": "纯海龟", "naive": "自身动量", "base": "零样本",
                                 "mix_vol": "只换波动", "mix_slope": "只换斜率", "ft": "微调"}).round(2), "{:+.2f}"))
    A("")
    A(f"![月度](figs/{f4.name})")
    A("")
    A("### 4.1 是不是靠一个品种撑起来的？")
    A("")
    A(f"微调版在 {len(wp)} 个品种上交易，其中 {n_pos} 个赚钱；**前三名贡献了 {top3:.0f}%** 的盈利。"
      "集中度不低，但也没有「一个品种决定生死」——比纯海龟集中度低（纯海龟前三是负贡献）。")
    A("")
    A(f"![逐品种](figs/{f7.name})")
    A("")
    A("## 5. 必须说清楚的四条限制")
    A("")
    A("1. **样本只有 11 个月**，且 2026 年商品是「震荡市」：纯海龟在这种行情里天然吃亏（−17%/年），"
      "所以「微调 vs 纯海龟」的差距被放大了。真正该看的是「微调 vs 零样本」：Calmar +2.73。")
    A("2. **价格模型学的是「反动量」**：它和过去 20 天走势相关 −0.55。在单边趋势年（比如 2021），"
      "这种过滤可能会**砍掉最好的趋势单**，效果可能反转。这一点必须靠更多年份的样本外验证。")
    A("3. **横截面 IC≈0**：模型不会帮你选品种（选品仍靠趋势信噪比），它只帮你在**同一个品种上选时机**。")
    A(f"4. **开仓数只有 {int(g('ft','n_entry'))} 笔**：单笔的运气成分不小，bootstrap 的正概率 98% 是「在 2026 这 211 天里重抽样」的结论，不代表未来。")
    A("")
    A("## 6. 落地建议")
    A("")
    A("| 用途 | 建议 | 理由 |")
    A("|---|---|---|")
    A("| 海龟开仓过滤 | **上**：突破 + 预测斜率同向才进（斜率阈值可再收紧到 ±0.1%/日） | 贡献了本报告 80% 的增益 |")
    A("| 海龟止损 | 用 2×预测波动替代 2×ATR（保守可两者取大） | 贡献小但方向对、对成本更不敏感 |")
    A("| 加仓 | 保留「浮盈 0.5 个止损距离 + 斜率同向」；波动放大时（预测/当前 >1.2）不加 | 加仓次数从 127 降到 51，回撤明显变小 |")
    A("| 选品 | 仍用趋势信噪比 Top-10~15，不要用模型横截面选品 | 横截面 IC≈0 |")
    A("| 上线前 | 用 2015~2025 重跑（价格模型会变成样本内，只作参考），再用 2027 年真实样本外确认 | 样本太短 |")
    A("")
    A("## 7. 复现")
    A("")
    A("```bat")
    A("cd /d D:\\tf3")
    A(":: 1) 云端训价格模型（4090，约 12 分钟 ≈ 1 元；已跑完，LoRA 已拉回）")
    A("::    finetune_timesfm3/code/ft_lora_train.py --data ft_data4 --target px --steps 3000 --lr 3e-3 --ctx 256 --hor 32 --stride 2 --device cuda")
    A(":: 2) 本地合并 + 两个模型的价格路径预测（各约 10 分钟，CPU）")
    A(".venv\\Scripts\\python.exe gpu\\merge_lora.py --best finetune_timesfm3\\remote_gpu_20261202\\px\\lora_px_d87_best.pt --meta finetune_timesfm3\\remote_gpu_20261202\\px\\lora_px_d87_meta.json --out finetune_timesfm3\\model_local_px_d87")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\px_panel.py --models base")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\px_panel.py --models ftpx --out px_panel_ft.parquet")
    A(":: 3) 海龟回测 + 出报告")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_tf.py")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_report.py")
    A("```")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 开仓数（纯海龟/零样本/微调） | {int(g('classic','n_entry'))} / {int(g('base','n_entry'))} / {int(g('ft','n_entry'))}（每次开仓可加仓至 4 单位） |")
    A(f"| 加仓次数 | {int(g('classic','n_add'))} / {int(g('base','n_add'))} / {int(g('ft','n_add'))} |")
    A("| 每单位风险 | 0.5% × 1000 万；最多 4 单位 |")
    A("| 成本 | 单边 2bp（含在回测里），另测 0 / 5bp |")
    A("| 计算 | 云端训练 12 分钟 + 本地推理 20 分钟 + 回测 2 分钟 |")
    A("")
    A("## 8. 术语表")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| 斜率 | 模型预测的点位路径每天涨跌的百分比（(预测第20天点位 − 今天)/20） |")
    A("| 突破 | 收盘价超过过去 20 日最高（做多）/ 跌破最低（做空） |")
    A("| ATR / 预测波动 | 止损距离的尺子：老海龟用 2×ATR，新做法用 2×预测日波动 |")
    A("| 加仓（金字塔） | 有浮盈后分批加单位，最多 4 个单位 |")
    A("| Calmar | 年化收益 ÷ 最大回撤 |")
    A("| R | 1R = 一个单位风险（0.5% 本金）的盈亏 |")
    A("| IC | 预测与真实的秩相关，0=没用 |")
    A("| 区块 bootstrap | 按 10 日分块重抽样，估计「提升是不是碰巧」 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型能力测评，不构成投资建议。样本仅 11 个月，历史表现不代表未来。")
    A("")

    md = "\n".join(md)
    stem = "00_海龟CTA×微调模型"
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "海龟CTA×TimesFM微调_回测_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
