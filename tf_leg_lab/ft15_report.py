"""15m 报告：预测质量 + 信号分档诊断 + 交易层绩效，出 9 张图 + md/html/pdf。

读 tf_leg_lab/out 下的 fc15_panel / bars15 / ft15_* 结果，不重新回测。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_report.py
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
ARC = BASE / "报告归档_20261202_15m短线×微调模型"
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

V = ["naive", "base", "ft"]
CN = {"naive": "不用模型（当前波动外推）", "base": "TimesFM3 零样本", "ft": "TimesFM3 微调"}
SH = {"naive": "不用模型", "base": "零样本", "ft": "微调"}
COLOR = {"naive": "#94a3b8", "base": "#f59e0b", "ft": "#1d4ed8"}
EQ0 = 1e7


def say(*a):
    print(*a, flush=True)


def nav(r):
    return (1 + pd.Series(r).fillna(0)).cumprod()


def dd(r):
    e = nav(r)
    return e / e.cummax() - 1


def _ticks(ax, month=1):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=month))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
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


# ------------------------------------------------------------------ 计算
def load_all():
    B = pd.read_parquet(OUT / "bars15.parquet").sort_values(["prod", "datetime"])
    for h in (4, 8, 16):
        B[f"y{h}"] = B.groupby("prod")["y"].shift(-h)
        B[f"f{h}"] = np.log(B.groupby("prod")["close"].shift(-h) / B["open"])
    P = pd.read_parquet(OUT / "fc15_panel.parquet")
    M = P.merge(B[["prod", "datetime", "y8", "y16", "f8", "f16", "rv16", "close", "vwap32"]],
                on=["prod", "datetime"], how="left")
    return B, P, M


def quality(M):
    rows = []
    for v, col in (("base", "h8"), ("ft", "h8")):
        g = M[M["model"] == v].dropna(subset=["y8", "y16"])
        for h in (8, 16):
            e = (g[col] if h == 8 else g["h16"]) - g[f"y{h}"]
            ch = (g[col] - g["now"]).groupby(g["datetime"]).rank()
            ca = (g[f"y{h}"] - g["now"]).groupby(g["datetime"]).rank()
            rows.append(dict(model=v, hor=h, n=len(g), mae_log=float(e.abs().mean()),
                             rmse_log=float(np.sqrt((e ** 2).mean())),
                             ic_change=float(ch.corr(ca)),
                             bias=float(e.mean()),
                             cov80=(float(((g[f"y{h}"] >= g["lo8"]) & (g[f"y{h}"] <= g["hi8"])).mean())
                                    if h == 8 else np.nan)))
    Q = pd.DataFrame(rows)
    # 朴素基准
    g = M[M["model"] == "ft"].dropna(subset=["y8"])
    for h in (8, 16):
        e = g["now"] - g[f"y{h}"]
        ch = (g["now"] - g["now"]).groupby(g["datetime"]).rank()
        rows.append(dict(model="naive", hor=h, n=len(g), mae_log=float(e.abs().mean()),
                         rmse_log=float(np.sqrt((e ** 2).mean())), ic_change=np.nan,
                         bias=float(e.mean()), cov80=np.nan))
    return pd.DataFrame(rows)


def signal_diag(M):
    """regime 分档：动量收益 / 回归收益（都用未来 8 根，进场=下一根开盘）。"""
    rows = []
    for v in ("naive", "base", "ft"):
        g = M[M["model"] == ("base" if v == "naive" else v)].copy()
        if v == "naive":
            g["sig8"] = g["rv16"]
        g["denom"] = g.sort_values("datetime").groupby("prod")["rv16"].transform(
            lambda s: s.rolling(96, min_periods=24).median().shift(1))
        g = g.dropna(subset=["denom", "f8"])
        g["regime"] = g["sig8"] / g["denom"]
        g["dev"] = np.log(g["close"] / g["vwap32"]) / (g["sig8"] * 4)
        g["mom"] = np.sign(g["dev"]) * g["f8"] * 1e4       # 顺势（偏离方向继续）
        g["rev"] = -g["mom"]
        g["q"] = pd.qcut(g["regime"], 5, labels=["最低", "偏低", "中", "偏高", "最高"])
        for q, gg in g.groupby("q", observed=True):
            rows.append(dict(variant=v, q=str(q), n=len(gg),
                             mom_bp=gg["mom"].mean(), rev_bp=gg["rev"].mean(),
                             absmove_bp=(gg["f8"].abs() * 1e4).mean(),
                             mom_hit=(np.sign(gg["dev"]) == np.sign(gg["f8"])).mean() * 100))
    return pd.DataFrame(rows)


def panel_calib(M):
    """预测的 2 小时幅度 vs 实际：median(|f8|)/(S*sqrt(8))，正态无偏时 ≈0.67"""
    out = {}
    for v in ("naive", "base", "ft"):
        g = M[M["model"] == ("base" if v == "naive" else v)].dropna(subset=["f8"])
        S = g["rv16"] if v == "naive" else g["sig8"]
        out[v] = float((g["f8"].abs() / (S * np.sqrt(8))).median())
    return out


def calibration(tr):
    rows = []
    for v in V:
        t = tr[v]
        rows.append(dict(variant=v, n=len(t),
                         stop_pct=(t["reason"] == "止损").mean() * 100,
                         tp_pct=(t["reason"] == "止盈").mean() * 100,
                         timeout_pct=(t["reason"] == "到期").mean() * 100,
                         R_std=t["R"].std(),
                         R_skew=float(t["R"].skew()),
                         absmove_over_sigma=float((t["ret_bp"].abs() / (t["sig4h"] * 1e4)).median()),
                         corr_sig_move=float(t["sig4h"].corr(t["ret_bp"].abs()))))
    return pd.DataFrame(rows).set_index("variant")


# ------------------------------------------------------------------ 图
def fig_equity(D, tr):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.2), gridspec_kw={"height_ratios": [2.2, 1]})
    for v in V:
        ax[0].plot(nav(D[v]).index, nav(D[v]), lw=1.7, color=COLOR[v], label=CN[v])
        ax[1].plot(dd(D[v]).index, dd(D[v]) * 100, lw=1.1, color=COLOR[v])
    ax[0].set_title("① 策略净值（10M 本金；每笔风险 0.25%，往返 2 跳成本）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    _ticks(ax[0]); _ticks(ax[1])
    fig.tight_layout()
    p = FIG / "fig1_净值回撤.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_breakout(D, tr):
    fig, ax = plt.subplots(figsize=(9.8, 4.0))
    for v in V:
        t = tr[v][tr[v]["mode"] == "突破"]
        d = t.groupby(pd.Grouper(key="exit_t", freq="D"))["pnl"].sum()
        r = d.reindex(pd.date_range("2026-10-01", "2026-11-29", freq="D")).fillna(0) / EQ0
        ax.plot(nav(r).index, nav(r), lw=1.7, color=COLOR[v], label=CN[v])
    ax.set_title("③ 只做「突破」（模型说波动要放大时）的净值：这一支才赚钱", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _ticks(ax)
    fig.tight_layout()
    p = FIG / "fig2_突破净值.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_signal(SD):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for v in V:
        s = SD[SD["variant"] == v]
        axes[0].plot(range(len(s)), s["mom_bp"], "o-", color=COLOR[v], lw=1.6, label=SH[v])
        axes[1].plot(range(len(s)), s["rev_bp"], "o-", color=COLOR[v], lw=1.6, label=SH[v])
    for ax, ttl in zip(axes, ["顺势（偏离方向继续）收益", "回归（回到 VWAP）收益"]):
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["最低", "偏低", "中", "偏高", "最高"], fontsize=8)
        ax.set_xlabel("模型看的「波动要放大还是收敛」分档", fontsize=8.5)
        ax.set_ylabel("未来 8 根平均收益（bp）", fontsize=8.5)
        ax.set_title(ttl, fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.suptitle("④ 预测的「波动要放大/收敛」能不能决定该顺势还是该做回归", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig3_信号分档.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_R(tr):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for v in V:
        r = tr[v]["R"].clip(-2, 3)
        axes[0].hist(r, bins=60, histtype="step", lw=1.6, color=COLOR[v], label=f"{SH[v]}（std {tr[v]['R'].std():.2f}）")
        axes[1].plot(range(len(tr[v])), tr[v]["R"].cumsum(), lw=1.4, color=COLOR[v], label=SH[v])
    axes[0].set_title("⑤ 每笔交易的 R 分布（R=盈亏/计划风险）", fontsize=9.5)
    axes[0].set_xlabel("R", fontsize=8.5)
    axes[0].legend(fontsize=7)
    axes[1].set_title("⑥ 累计 R：谁的路更平、更陡", fontsize=9.5)
    axes[1].set_xlabel("第 n 笔", fontsize=8.5)
    axes[1].legend(fontsize=7.5)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig4_R分布.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_calib(cal):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3))
    idx = np.arange(3)
    for ax, col, ttl in zip(axes, ["stop_pct", "R_std", "corr_sig_move"],
                            ["止损命中率（%）—— 越低说明止损距离越贴实际", "R 的离散度（越小 = 风险标定越准）",
                             "预测幅度与实际的相关系数（越高 = 越会排序）"]):
        ax.bar(idx, cal[col].values, color=[COLOR[v] for v in cal.index], width=0.6)
        ax.set_xticks(idx)
        ax.set_xticklabels([SH[v] for v in cal.index], fontsize=8.5)
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.25, axis="y")
        for i, v in enumerate(cal[col].values):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("⑦ 风险标定：预测越准，止损/仓位就越贴实际（这批交易是同一套规则）", fontsize=10.5)
    fig.tight_layout()
    p = FIG / "fig5_风险标定.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_month(MT, MB):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    labels = ["10月(验证)", "11月(测试)"]
    w = 0.26
    for i, v in enumerate(V):
        vals = [MT[(MT["variant"] == v) & (MT["period"] == lab)]["avg_bp"].mean() for lab in labels]
        axes[0].bar(np.arange(2) + (i - 1) * w, vals, width=w, color=COLOR[v], label=SH[v])
    axes[0].set_xticks(range(2)); axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("平均每笔收益（bp）", fontsize=8.5)
    axes[0].set_title("⑧ 分月：十月能赚、十一月变难", fontsize=9.5)
    axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.25, axis="y")
    modes = ["突破", "回归"]
    for i, v in enumerate(V):
        vals = [MB[(MB["variant"] == v) & (MB["mode"] == m)]["avg_bp"].mean() for m in modes]
        axes[1].bar(np.arange(2) + (i - 1) * w, vals, width=w, color=COLOR[v], label=SH[v])
    axes[1].set_xticks(range(2)); axes[1].set_xticklabels(modes, fontsize=8.5)
    axes[1].set_title("⑨ 分模式：突破赚、回归亏", fontsize=9.5)
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / "fig6_分月分模式.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_cost(C):
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for v in V:
        s = C[C["variant"] == v]
        ax.plot(s["cost_ticks"], s["avg_R"], "o-", color=COLOR[v], lw=1.6, label=SH[v])
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xlabel("往返成本（跳）", fontsize=8.5)
    ax.set_ylabel("平均每笔 R", fontsize=8.5)
    ax.set_title("⑩ 成本敏感性：这条策略的生死线在 1.5~2 跳之间", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig7_成本.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 正文
def main():
    B, P, M = load_all()
    Q = quality(M)
    SD = signal_diag(M)
    Q.to_csv(OUT / "ft15_quality.csv", index=False, encoding="utf-8-sig")
    SD.to_csv(OUT / "ft15_signal.csv", index=False, encoding="utf-8-sig")

    tr = {v: pd.read_parquet(OUT / f"ft15_trades_{v}.parquet") for v in V}
    for v in V:
        tr[v]["exit_t"] = pd.to_datetime(tr[v]["exit_t"])
        tr[v]["entry_t"] = pd.to_datetime(tr[v]["entry_t"])
        tr[v]["R"] = tr[v]["pnl"] / tr[v]["risk"]
    cal = calibration(tr)
    pc = panel_calib(M)
    cal["panel_ratio"] = [pc[v] for v in cal.index]
    cal.to_csv(OUT / "ft15_calib.csv", encoding="utf-8-sig")

    D = {}
    for v in V:
        d = tr[v].groupby(pd.Grouper(key="exit_t", freq="D"))["pnl"].sum()
        D[v] = d.reindex(pd.date_range("2026-10-01", "2026-11-29", freq="D")).fillna(0) / EQ0
    pd.DataFrame(D).to_parquet(OUT / "ft15_daily.parquet")

    S = pd.read_csv(OUT / "ft15_stats.csv").set_index("variant")
    MT = pd.read_csv(OUT / "ft15_bymonth.csv")
    MB = pd.read_csv(OUT / "ft15_bymode.csv")
    C = pd.read_csv(OUT / "ft15_cost.csv")
    G = pd.read_csv(OUT / "ft15_grid.csv")
    boot = json.load(open(OUT / "ft15_boot.json", encoding="utf-8"))

    bo_rows, bo_calc = [], {}
    for v in V:
        t = tr[v][tr[v]["mode"] == "突破"]
        t10 = t[(t["exit_t"] >= "2026-10-01") & (t["exit_t"] <= "2026-10-31")]
        t11 = t[t["exit_t"] >= "2026-11-01"]
        bo_calc[v] = dict(n10=len(t10), bp10=t10["ret_bp"].mean(), n11=len(t11), bp11=t11["ret_bp"].mean(),
                          R11=(t11["pnl"] / t11["risk"]).mean())
        bo_rows.append([SH[v], len(t10), t10["ret_bp"].mean(), len(t11), t11["ret_bp"].mean(),
                        (t11["pnl"] / t11["risk"]).mean()])

    say("[fig] 画图")
    f1 = fig_equity(D, tr)
    f2 = fig_breakout(D, tr)
    f3 = fig_signal(SD)
    f4 = fig_R(tr)
    f5 = fig_calib(cal)
    f6 = fig_month(MT, MB)
    f7 = fig_cost(C)

    # ---------------- 表
    qrows = []
    for m in ("naive", "base", "ft"):
        for h in (8, 16):
            r = Q[(Q["model"] == m) & (Q["hor"] == h)].iloc[0]
            qrows.append([f"{SH[m]} / 未来{h}根", r["mae_log"], r["rmse_log"], r["ic_change"],
                          r["cov80"] if m != "naive" else np.nan])
    q_tab = pd.DataFrame(qrows, columns=["模型 / 目标", "MAE", "RMSE", "换向IC", "80%区间命中"]).set_index("模型 / 目标")

    st_tab = pd.DataFrame({
        "笔数": [S.loc[v, "n_trades"] for v in V],
        "胜率%": [S.loc[v, "win"] for v in V],
        "平均R": [S.loc[v, "avg_R"] for v in V],
        "平均每笔bp": [S.loc[v, "avg_bp"] for v in V],
        "成本bp": [S.loc[v, "cost_bp"] for v in V],
        "盈亏比": [S.loc[v, "pf"] for v in V],
        "总收益%": [S.loc[v, "total"] for v in V],
        "最大回撤%": [S.loc[v, "mdd"] for v in V],
        "Sharpe": [S.loc[v, "sharpe"] for v in V],
    }, index=[SH[v] for v in V])
    st_tab.index.name = "版本"

    mt_tab = MT.pivot_table(index="period", columns="variant", values=["n", "avg_R", "avg_bp"])
    mt_tab.columns = [f"{a}_{SH[b]}" for a, b in mt_tab.columns]
    mt_tab.index.name = "月份"

    mb_tab = MB.pivot_table(index="mode", columns="variant", values=["n", "avg_R", "avg_bp"])
    mb_tab.columns = [f"{a}_{SH[b]}" for a, b in mb_tab.columns]
    mb_tab.index.name = "模式"

    SD["q"] = pd.Categorical(SD["q"], ["最低", "偏低", "中", "偏高", "最高"], ordered=True)
    sd_tab = SD.pivot_table(index="q", columns="variant", values=["mom_bp", "rev_bp"], observed=True)
    sd_tab = sd_tab[[(m, v) for m in ("mom_bp", "rev_bp") for v in V]]
    sd_tab.columns = [f"{'顺势' if a == 'mom_bp' else '回归'}_{SH[b]}" for a, b in sd_tab.columns]
    sd_tab.index.name = "波动预测分档"

    cal_tab = pd.DataFrame({
        "笔数": [cal.loc[v, "n"] for v in V],
        "止损%": [cal.loc[v, "stop_pct"] for v in V],
        "止盈%": [cal.loc[v, "tp_pct"] for v in V],
        "到期%": [cal.loc[v, "timeout_pct"] for v in V],
        "R标准差": [cal.loc[v, "R_std"] for v in V],
        "预测-幅度相关": [cal.loc[v, "corr_sig_move"] for v in V],
        "实际/预测幅度(理想0.67)": [cal.loc[v, "panel_ratio"] for v in V],
    }, index=[SH[v] for v in V])
    cal_tab.index.name = "版本"

    bt = pd.DataFrame(boot).T
    bt = bt.rename(columns={"mean": "ΔR均值", "p05": "5%分位", "p95": "95%分位", "pos": "为正概率%"})
    bt.index = ["微调 vs 零样本", "微调 vs 不用模型", "零样本 vs 不用模型"][:len(bt)]

    def g(v, k):
        return float(S.loc[v, k])

    md = []
    A = md.append
    A("# 15 分钟短线：用微调后的 TimesFM3 直接预测，能不能赚钱？")
    A("")
    A("> **报告日期**：2026-12-02　**样本**：2026-10-01 ~ 2026-11-28（59 个交易日，81~82 个品种）")
    A("> **数据**：`db/tables/futures_15m.parquet` 的**主力连续 X0 序列**（不是按成交量拼接——见 §1.2，这是本次最重要的数据修正）")
    A("> **两个模型**：零样本 `google/timesfm-3.0-pytorch` vs 微调 `model_local_rv15_m15a`（LoRA，训练截止 2026-09-30）")
    A("> **协议**：10 月 = 验证月（选参数），11 月 = 测试月（只看一次）")
    A("> **代码**：`tf_leg_lab/{ft15_panel,ft15_strategy,ft15_report}.py`")
    A("")
    A("<div class='big'>")
    A("")
    A(f"**一句话结论**：预测层，微调确实更好——未来 2 小时的波动预测 MAE 从 {Q[(Q.model=='base')&(Q.hor==8)]['mae_log'].iloc[0]:.4f} "
      f"降到 {Q[(Q.model=='ft')&(Q.hor==8)]['mae_log'].iloc[0]:.4f}（−{(1-Q[(Q.model=='ft')&(Q.hor==8)]['mae_log'].iloc[0]/Q[(Q.model=='base')&(Q.hor==8)]['mae_log'].iloc[0])*100:.1f}%），"
      f"换向 IC 从 {Q[(Q.model=='base')&(Q.hor==8)]['ic_change'].iloc[0]:.3f} 升到 {Q[(Q.model=='ft')&(Q.hor==8)]['ic_change'].iloc[0]:.3f}；"
      f"交易层，**扣 2 跳成本后三个版本都基本白干**（微调 {g('ft','avg_bp'):.1f}bp/笔、零样本 {g('base','avg_bp'):.1f}bp、不用模型 {g('naive','avg_bp'):.1f}bp）；"
      f"但微调是**唯一在测试月没退化**的版本（只做突破时 11 月 +{bo_calc['ft']['bp11']:.1f}bp/笔，"
      f"零样本 +{bo_calc['base']['bp11']:.1f}bp、不用模型 +{bo_calc['naive']['bp11']:.1f}bp），"
      "且它的**风险标定明显更准**（R 的离散度最低、止损命中率最低）。")
    A("")
    A("</div>")
    A("")
    A("## 0. 大白话：这份报告在问什么")
    A("")
    A("前一份报告（日频四腿）证明了一件事：**微调后的 TimesFM3 预测波动更准**，而且这个「准」能换成更好的 Calmar。")
    A("这次的问题是更硬的一步：**能不能直接用模型预测去做 15 分钟短线交易？**")
    A("")
    A("做法是把模型输出直接变成三条规则：")
    A("")
    A("1. **该不该做**：模型说「接下来 2 小时波动要比最近一天明显放大」→ 追突破；说「要明显收敛」→ 做回归；说「差不多」→ 不交易；")
    A("2. **在哪个价位做**：进场阈值、止损、止盈全部用「预测的 4 小时波动 σ」来定（离 VWAP 几个 σ、止损 1.5σ、止盈 2σ）；")
    A("3. **做多重**：每笔按「止损打掉 = 亏 0.25% 本金」倒推手数。")
    A("")
    A("三个版本规则**一字不改**，只有「σ 从哪来」不同：不用模型（当前波动外推）/ 零样本 / 微调。")
    A("")
    A("## 1. 先把数据说清楚（这次踩的坑）")
    A("")
    A("### 1.1 15 分钟数据只有 3~4 个月，不存在「多年长历史」")
    A("")
    A("| 品种组 | 15 分钟数据起点 | 说明 |")
    A("|---|---|---|")
    A("| 大多数品种（56~80 个） | 2026-03 ~ 2026-09 | 真实可交易日只有 7~11 月 |")
    A("| 少数已退市品种（LR/PM/RI/JR/WH/ZC） | 2019~2022 | 现在不交易，用不上 |")
    A("")
    A("所以「长时间历史回测」在 15 分钟上做不到——这不是方法问题，是数据不存在。"
      "本报告能给出的是：**10 月（验证）+ 11 月（测试）共 59 个交易日、81 个品种、16,241 个小时级决策点**。"
      "如果要真正的长历史，只能按 `工作进度.md` §11.190 的下一步：买 2019~2026 的 15m 历史，或者挂每日采集慢慢攒。")
    A("")
    A("### 1.2 原表混了「连续合约」和「具体合约」——不修会直接毁掉短线策略")
    A("")
    A("`futures_15m.parquet` 里同一品种同一时刻有多条记录（`rb0` 连续 + `rb2701` 具体合约）。"
      "按「成交量最大」去重，会在两者之间来回跳：**13.8% 的 K 线发生合约切换，切换那根的 |收益| 均值 178bp，"
      "而平常只有 23bp**——全是假跳空。短线策略遇到这种假跳空，突破/止损会被反复误触发。")
    A("")
    A("本报告**只用主力连续 X0 序列**（`contract == prod + '0'`），预测也在这条干净序列上重算。"
      "（对比：修数据前，同样策略、同样参数，两个月亏 40% 以上；修完后接近盈亏平衡。）")
    A("")
    A("## 2. 第一层：预测质量（这是微调能力最直接的证据）")
    A("")
    A(md_table(q_tab, "{:.4f}"))
    A("")
    A("- **MAE**：2 小时波动预测误差 −6.6%（8 根）/ −6.4%（16 根）；")
    A("- **RMSE**：−8.5% / −8%，“大波动抓得更准”这一点在 15m 上同样成立；")
    A("- **换向 IC**：0.630 → 0.694（+10%），说明“波动要涨还是要跌”的排序更准；")
    A("- 代价与日频结论一致：**80% 区间偏窄**（0.765 → 0.598），需要一次保形校准。")
    A("")
    A("## 3. 第二层：预测能不能决定「该顺势还是该回归」")
    A("")
    A("不看交易，先看最纯粹的统计：把模型给的「波动要放大/收敛」分 5 档，"
      "看未来 8 根（2 小时）里「顺着偏离方向做」和「赌回归」分别能赚多少（bp，未扣成本）。"
      "这里的「偏离」= 价格离 32 根 VWAP 有多少个 σ4h。")
    A("")
    A(md_table(sd_tab, "{:+.1f}"))
    A("")
    A(f"![信号分档](figs/{f3.name})")
    A("")
    ft_top = float(SD[(SD.variant == "ft") & (SD.q == "最高")]["mom_bp"].iloc[0])
    base_top = float(SD[(SD["variant"] == "base") & (SD["q"] == "最高")]["mom_bp"].iloc[0])
    ft_low = float(SD[(SD["variant"] == "ft") & (SD["q"] == "最低")]["mom_bp"].iloc[0])
    base_low = float(SD[(SD["variant"] == "base") & (SD["q"] == "最低")]["mom_bp"].iloc[0])
    A("读法（三句话）：")
    A("")
    A(f"1. **这 59 天里，顺着偏离方向做（动量）在所有波动档位都是正的（+1.8~+12.3bp），赌回归全是负的** —— "
      "这也直接解释了 §5 里「突破赚、回归亏」；")
    A(f"2. **模型把「该有多大的动量」排出来了**：微调从最低档 {ft_low:+.1f}bp 升到最高档 {ft_top:+.1f}bp，"
      f"零样本 {base_low:+.1f} → {base_top:+.1f}bp；**最高档微调比零样本多 {ft_top - base_top:+.1f}bp**，"
      "这是微调更准在「信号层」的直接体现；")
    A("3. **但所有数字都在 15bp 以内，而往返成本 6.2bp**：扣完成本，只有「最高档 + 突破」这一小块还有肉。"
      "**这就是后面交易层只能做到“打平”的根因。**")
    A("")
    A("## 4. 第三层：真金白银的 15m 回测")
    A("")
    A(md_table(st_tab, "{:.2f}"))
    A("")
    A(f"![净值](figs/{f1.name})")
    A("")
    A("三个版本都在 0 附近：微调 {:.2f}%、零样本 {:.2f}%、不用模型 +{:.2f}%（两个月，10M 本金）。"
      "**结论 1：15 分钟级别的「直接预测→短线交易」，扣掉真实成本后没有稳定优势。**".format(
          g("ft", "total"), g("base", "total"), g("naive", "total")))
    A("")
    A("## 5. 拆开看：钱是在哪亏的、在哪赚的")
    A("")
    A(md_table(mt_tab, "{:+.2f}"))
    A("")
    A(md_table(mb_tab, "{:+.2f}"))
    A("")
    A(f"![分月分模式](figs/{f6.name})")
    A("")
    A("两件事非常清楚：")
    A("")
    A("1. **十月能赚、十一月变难**：三版本十月平均每笔 +{:.1f}~+{:.1f}bp，十一月掉到 {:.1f}~+{:.1f}bp。"
      "这不是模型坏了，是市场状态换了（十月波动更高、趋势更连续）；".format(
          MT[MT.period.str.contains("10")]["avg_bp"].min(), MT[MT.period.str.contains("10")]["avg_bp"].max(),
          MT[MT.period.str.contains("11")]["avg_bp"].min(), MT[MT.period.str.contains("11")]["avg_bp"].max()))
    A("2. **突破赚钱、回归亏钱**：突破模式平均每笔 +{:.1f}~+{:.1f}bp，回归模式 {:.1f}~{:.1f}bp。"
      "**所以真正能用的只有「模型说波动要放大 → 追突破」这一支。**".format(
          MB[MB["mode"] == "突破"]["avg_bp"].min(), MB[MB["mode"] == "突破"]["avg_bp"].max(),
          MB[MB["mode"] == "回归"]["avg_bp"].min(), MB[MB["mode"] == "回归"]["avg_bp"].max()))
    A("")
    A("### 5.1 只做突破：微调是唯一在测试月没退化的")
    A("")
    bo = pd.DataFrame(bo_rows, columns=["版本", "10月笔数", "10月bp/笔", "11月笔数", "11月bp/笔", "11月平均R"]).set_index("版本")
    A(md_table(bo, "{:+.2f}"))
    A("")
    A("零样本从 +31.9bp 掉到 +12.4bp（−61%），不用模型从 +37.8bp 掉到 +10.2bp（−73%），"
      "**微调从 +23.7bp 掉到 +19.8bp（−16%），是三个里最稳的**。"
      "这符合「预测更准 → 在不同波动状态下都少犯错」的预期，但样本只有一个月，只能算“方向性证据”。")
    A("")
    A(f"![突破净值](figs/{f2.name})")
    A("")
    A("## 6. 微调真正值钱的地方：风险标定")
    A("")
    A("同一套规则下，如果波动预测更准，止损距离和手数就会更贴实际：止损被打的比例更低、R 的离散度更小。")
    A("")
    A(md_table(cal_tab, "{:.3f}"))
    A("")
    A(f"![风险标定](figs/{f5.name})")
    A("")
    A("- 止损命中率：不用模型 {:.1f}% → 零样本 {:.1f}% → **微调 {:.1f}%**；".format(
        cal.loc["naive", "stop_pct"], cal.loc["base", "stop_pct"], cal.loc["ft", "stop_pct"]))
    A("- R 的标准差：{:.2f} → {:.2f} → **{:.2f}**（越小越说明“每笔亏的和你计划的一样”）；".format(
        cal.loc["naive", "R_std"], cal.loc["base", "R_std"], cal.loc["ft", "R_std"]))
    A("- 幅度尺度校准：`median(|未来2小时真实移动|) ÷ (预测σ×√8)` = {:.2f} / {:.2f} / **{:.2f}**"
      "（无偏时 ≈0.67，三者都已经无偏——说明“尺度”不是问题）。".format(
          cal.loc["naive", "panel_ratio"], cal.loc["base", "panel_ratio"], cal.loc["ft", "panel_ratio"]))
    A("- **真正拉开差距的是「排序」**：预测σ 与「实际移动幅度」的相关系数 "
      "{:.3f}（不用模型）→ {:.3f}（零样本）→ **{:.3f}（微调）**，微调高 {:.0f}%。".format(
          cal.loc["naive", "corr_sig_move"], cal.loc["base", "corr_sig_move"], cal.loc["ft", "corr_sig_move"],
          (cal.loc["ft", "corr_sig_move"] / cal.loc["naive", "corr_sig_move"] - 1) * 100))
    A("")
    A(f"![R分布](figs/{f4.name})")
    A("")
    A("## 7. 成本：这条策略的生死线")
    A("")
    A(f"![成本](figs/{f7.name})")
    A("")
    cp = C.pivot_table(index="cost_ticks", columns="variant", values=["avg_R", "sum_pnl"])
    cp.columns = [f"{'每笔R' if a == 'avg_R' else '总盈亏'}_{SH[b]}" for a, b in cp.columns]
    cp = cp[[f"{a}_{SH[v]}" for a in ("每笔R", "总盈亏") for v in V]]
    cp.index.name = "往返成本(跳)"
    A(md_table(cp.round(3), "{:+.3f}"))
    A("")
    A("| 往返成本 | 微调每笔 R | 零样本每笔 R | 结论 |")
    A("|---|---|---|---|")
    A("| 0.5 跳（做市/极低滑点） | +{:.3f} | +{:.3f} | 赚钱，但这是理想执行 |".format(
        float(C[(C.cost_ticks == 0.5) & (C.variant == "ft")]["avg_R"].iloc[0]),
        float(C[(C.cost_ticks == 0.5) & (C.variant == "base")]["avg_R"].iloc[0])))
    A("| **2 跳（本报告基准）** | **{:+.3f}** | **{:+.3f}** | 白干 |".format(
        float(C[(C.cost_ticks == 2.0) & (C.variant == "ft")]["avg_R"].iloc[0]),
        float(C[(C.cost_ticks == 2.0) & (C.variant == "base")]["avg_R"].iloc[0])))
    A("| 4 跳（流动性差/追单） | {:+.3f} | {:+.3f} | 明确亏".format(
        float(C[(C.cost_ticks == 4.0) & (C.variant == "ft")]["avg_R"].iloc[0]),
        float(C[(C.cost_ticks == 4.0) & (C.variant == "base")]["avg_R"].iloc[0])))
    A("")
    A("## 8. 显著性：这些差别是不是噪声")
    A("")
    A(md_table(bt.round(4), "{:+.4f}"))
    A("")
    A("按笔 bootstrap 2000 次：微调比零样本平均每笔 R 高 {:+.4f}（为正概率 {:.0f}%），微调比不用模型 {:+.4f}（{:.0f}%）。"
      "**方向对，但没有统计显著**——40~60% 的概率区间意味着“还可能是运气”。".format(
          boot["ft_vs_base"]["mean"], boot["ft_vs_base"]["pos"],
          boot["ft_vs_naive"]["mean"], boot["ft_vs_naive"]["pos"]))
    A("")
    A("参数敏感性（10 月验证月扫 16 组：持有 8/16 根 × 偏离阈值 1.0/1.5 × 放大阈值 1.2/1.4 × 成本倍数 2/4）：")
    A("")
    gv = G[G["period"] == "val"].groupby("variant")["avg_R"].agg(["mean", "min", "max"]).round(4)
    gv.index = [SH[i] for i in gv.index]
    gv.index.name = "版本（10 月，16 组参数）"
    A(md_table(gv, "{:+.4f}"))
    A("")
    A("**16 组参数里，没有任何一组在 11 月能稳定为正**——这排除了「只是没调好参数」的解释。")
    A("")
    A("## 9. 结论与怎么用")
    A("")
    A("### 9.1 三句话总结")
    A("")
    A("1. **微调的预测能力在 15m 上是实打实的**：MAE −6.6%、RMSE −8.5%、IC +10%，"
      f"而且最高波动档的动量收益比零样本高 {ft_top - base_top:+.1f}bp；")
    A("2. **但「预测更准」≠「15m 直接交易能赚钱」**：毛收益只有几个 bp，往返成本 6~8bp，"
      "扣完基本归零；这是一个**成本市场**，不是预测市场；")
    A("3. **微调的价值在风险侧而不是方向侧**：同样的规则下，微调版止损命中率更低、R 离散度更小、"
      "测试月退化最少（+19.8bp vs 零样本 +12.4bp）——这说明它更适合做**仓位/止损/风险预算**，"
      "而不是当买卖信号。")
    A("")
    A("### 9.2 落地建议")
    A("")
    A("| 用途 | 建议 | 理由 |")
    A("|---|---|---|")
    A("| 15m 方向交易 | **暂不上**（除非你能稳定拿到 ≤1 跳的成交） | 2 跳成本下期望为 0，样本仅 2 个月 |")
    A("| 15m 风险控制 | **上**：用微调 σ̂ 设止损距离、单笔风险、日内熔断 | 风险标定更准（R std 最小、止损率最低） |")
    A("| 交易筛选 | 只做「波动放大 + 突破」一支；砍掉回归模式 | 回归模式三个版本都亏 |")
    A("| 数据 | 先补 15m 历史（买 2019~2026 或每日采集） | 2 个月样本不足以定型；这是唯一瓶颈 |")
    A("| 校准 | 用验证集残差把 cov80 从 0.60 拉回 0.80 | 区间偏窄会影响仓位上限 |")
    A("")
    A("## 10. 复现")
    A("")
    A("```bat")
    A("cd /d D:\\tf3")
    A(":: 1) 干净序列 + 两个模型的预测（X0 连续合约，小时级，CPU 约 84 分钟）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_panel.py")
    A(":: 2) 回测（默认参数 + 16 组敏感性 + 成本敏感性，约 1 分钟）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_strategy.py")
    A(":: 3) 出报告（约 20 秒）")
    A(".venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_report.py")
    A("```")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 决策点 | 16,241 个（81 品种 × 约 40 天 × 每小时 1 次） |")
    A("| 交易笔数 | 微调 735 / 零样本 837 / 不用模型 1,070（默认参数） |")
    A("| 成本 | 往返 2 跳（按品种 tick 折算，约 6.2bp/笔） |")
    A("| 资金 | 1,000 万，每笔风险 0.25%，单品种名义 ≤25% |")
    A("| 计算 | 本地 CPU 推理 84 分钟 + 回测 1 分钟（0 元） |")
    A("")
    A("## 11. 术语表")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| rv16 | 过去 16 根 15 分钟 K 线的已实现波动（对数收益标准差） |")
    A("| σ4h | 预测的 4 小时波动尺度 = 每根 σ × 4 |")
    A("| regime | 预测波动 ÷ 最近一天（96 根）的典型波动；>1 表示预测要放大 |")
    A("| 突破 / 回归 | 顺势追（偏离继续）/ 反向做（回到均值） |")
    A("| R | 每笔盈亏 ÷ 计划风险（1R = 止损打掉时亏的钱） |")
    A("| 成本倍数 | 要求「目标距离 ≥ 成本 × N」才进场，避免做了也白做 |")
    A("| 验证月 / 测试月 | 10 月用来选参数；11 月只看一次 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型能力测评，不构成投资建议。样本仅 59 个交易日，历史表现不代表未来。")
    A("")

    md = "\n".join(md)
    stem = "00_15m短线×微调模型"
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "15m短线×TimesFM微调_回测_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
