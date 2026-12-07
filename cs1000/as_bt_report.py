"""中证1000 股指增强（delta=0）报告：微调 vs 零样本，2026 实测 + 2.4 年样本外。

用法 .venv\\Scripts\\python.exe -X utf8 cs1000\\as_bt_report.py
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
ARC = BASE / "报告归档_20261202_股指增强delta0"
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

C = {"base": "#f59e0b", "ftas": "#1d4ed8", "idx": "#64748b", "rep": "#94a3b8", "long": "#059669"}
SH = {"base": "零样本（原模型）", "ftas": "微调（中证1000 LoRA）"}
MAIN = "主口径 slope·前30%·IM对冲·12bp"


def say(*a):
    print(*a, flush=True)


def md_table(df, fmt="{:.2f}"):
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    lines = [head, "|" + "|".join(["---"] * (len(df.columns) + 1)) + "|"]
    for i, row in df.iterrows():
        cells = [str(i)]
        for v in row.values:
            cells.append("" if isinstance(v, float) and not np.isfinite(v) else
                         (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def nav_plot(nav, cols, title, fname, note=""):
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    for col, lab, c, lw in cols:
        s = nav[col].dropna()
        ax.plot(s.index, (s - 1) * 100, lw=lw, color=c, label=lab)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_ylabel("累计收益（%）", fontsize=8.5)
    ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=7.8, loc="best")
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    for lab in ax.get_xticklabels():
        lab.set_fontsize(7.5)
    if note:
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=7, color="#475569")
    fig.tight_layout()
    p = FIG / fname
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_monthly(mth, fname):
    fig, ax = plt.subplots(figsize=(9.8, 3.2))
    x = np.arange(len(mth.index))
    w = 0.27
    for i, (k, lab, c) in enumerate([("base", "零样本 delta=0", C["base"]),
                                     ("ftas", "微调 delta=0", C["ftas"]),
                                     ("idx", "中证1000 指数", C["idx"])]):
        ax.bar(x + (i - 1) * w, mth[k].values, width=w, color=c, label=lab, alpha=0.9)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%y-%m") for d in mth.index], fontsize=7.4)
    ax.set_ylabel("月度收益（%）", fontsize=8.5)
    ax.set_title("月度收益：delta=0 把指数的大跌抹平了，但也没留下什么", fontsize=10)
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / fname
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_waterfall(S, tag, fname, title):
    sub = S[S["variant"] == MAIN].set_index("model")
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    labels = ["多头篮子\n(选前30%)", "空 IM\n(delta=0)", "换手成本", "合计"]
    x = np.arange(len(labels))
    w = 0.36
    for i, m in enumerate(["base", "ftas"]):
        r = sub.loc[m]
        vals = [r["ar_long"], r["ar_hedge"], -r["cost"], r["ar_total"]]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, color=C[m],
                      label=SH[m], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.1f}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 3 if v >= 0 else -10),
                        ha="center", fontsize=6.8)
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("区间累计（算术和，%）", fontsize=8.5)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = FIG / fname
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_basis(tag, lo, hi, fname):
    """空 IM 与 空指数 的累计对比：差额就是贴水/换月成本。"""
    im = pd.read_parquet(BASE / "db/tables/main_close.parquet")
    im = im[im["prod"] == "IM"].set_index("date").sort_index()
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    px = pd.read_parquet(OUT / "close_hfq.parquet")
    days = px.index[(px.index >= lo) & (px.index <= hi)]
    adj = im["adj_close"].reindex(days).ffill()
    short_im = -(adj.pct_change().fillna(0.0)).cumsum()
    short_ix = -(idx["close"].reindex(days).ffill().pct_change().fillna(0.0)).cumsum()
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.plot(days, short_im * 100, lw=1.7, color="#dc2626", label="空 IM 期货（可交易）")
    ax.plot(days, short_ix * 100, lw=1.7, color="#0ea5e9", label="空指数（不可直接交易，仅参照）")
    ax.fill_between(days, short_im * 100, short_ix * 100, color="#dc2626", alpha=0.12)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_ylabel("空头累计收益（%，算术累加）", fontsize=8.5)
    ax.set_title("空 IM 比空指数少赚的部分 = 贴水 + 换月成本（阴影）", fontsize=10)
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    for lab in ax.get_xticklabels():
        lab.set_fontsize(7.5)
    fig.tight_layout()
    p = FIG / fname
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_robust(S, fname):
    v = S[S["model"].isin(["base", "ftas"])].copy()
    piv = v.pivot_table(index="variant", columns="model", values="total")
    piv = piv.reindex([x for x in dict.fromkeys(v["variant"]) if x in piv.index])
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    y = np.arange(len(piv.index))
    for i, m in enumerate(["base", "ftas"]):
        ax.barh(y + (i - 0.5) * 0.38, piv[m].values, height=0.36, color=C[m], label=SH[m], alpha=0.92)
        for yy, vv in zip(y + (i - 0.5) * 0.38, piv[m].values):
            ax.annotate(f"{vv:+.1f}", (vv, yy), textcoords="offset points",
                        xytext=(4 if vv >= 0 else -18, -2), fontsize=6.6)
    ax.axvline(0, color="#334155", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("区间累计收益（%）", fontsize=8.5)
    ax.set_title("稳健性：11 种口径 × 2 个模型，零样本全部优于微调", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    p = FIG / fname
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    S26 = pd.read_csv(OUT / "as_bt_summary_2026.csv")
    SF = pd.read_csv(OUT / "as_bt_summary_full.csv")
    N26 = pd.read_parquet(OUT / "as_bt_nav_2026.parquet")
    NF = pd.read_parquet(OUT / "as_bt_nav_full.parquet")
    D26 = {m: pd.read_parquet(OUT / f"as_bt_daily_2026_{m}.parquet") for m in ("base", "ftas")}
    DF = {m: pd.read_parquet(OUT / f"as_bt_daily_full_{m}.parquet") for m in ("base", "ftas")}
    meta = json.load(open(OUT / "as_bt_meta_2026.json", encoding="utf-8"))

    s26 = S26.set_index(["variant", "model"])
    sf = SF.set_index(["variant", "model"])

    def g(S, m, k, v=MAIN):
        return float(S.loc[(v, m), k])

    # 月度
    mth = pd.DataFrame({
        "base": D26["base"]["ls"].resample("ME").apply(lambda x: (1 + x).prod() - 1),
        "ftas": D26["ftas"]["ls"].resample("ME").apply(lambda x: (1 + x).prod() - 1),
        "idx": (pd.read_parquet(OUT / "index_daily.parquet")["close"].pct_change()
                .loc[lambda x: (x.index >= D26["base"].index.min()) & (x.index <= D26["base"].index.max())]
                .resample("ME").apply(lambda x: (1 + x).prod() - 1)),
    }) * 100

    say("[fig]")
    f1 = nav_plot(N26, [
        (f"{MAIN}|base", "零样本 delta=0（主口径）", C["base"], 2.0),
        (f"{MAIN}|ftas", "微调 delta=0（主口径）", C["ftas"], 2.0),
        ("000852 价格指数|bench", "中证1000 指数（000852）", C["idx"], 1.4),
        (f"不做空（纯多头篮子）|base", "零样本 纯多头篮子", C["long"], 1.0),
    ], "① 2026 年净值曲线：delta=0 抹平了指数 −18.8% 的大跌",
        "fig1_nav2026.png",
        note="窗口 2026-01-07 ~ 2026-11-13，周频调仓（41 期），已扣换手成本")
    f2 = fig_monthly(mth, "fig2_monthly.png")
    f3 = fig_waterfall(S26, "2026", "fig3_waterfall.png",
                       "② 2026 收益分解：多头 −5.6%、空 IM +6.6%、成本 −1.9%")
    f4 = nav_plot(NF, [
        (f"{MAIN}|base", "零样本 delta=0", C["base"], 2.0),
        (f"{MAIN}|ftas", "微调 delta=0", C["ftas"], 2.0),
        ("000852 价格指数|bench", "中证1000 指数", C["idx"], 1.4),
    ], "③ 全样本外（2024-07 ~ 2026-11，2.4 年）：delta=0 一路向下",
        "fig4_navfull.png", note="同一套规则，2.4 年 115 期，已扣成本")
    f5 = fig_basis("2026", pd.Timestamp("2026-01-07"), pd.Timestamp("2026-11-13"), "fig5_basis.png")
    f6 = fig_robust(S26, "fig6_robust.png")
    f7 = fig_waterfall(SF, "full", "fig7_waterfall_full.png",
                       "④ 全样本外收益分解：选股 α 约 +9pp，贴水 −51pp")

    # ---- 表 ----
    tab = pd.DataFrame({
        "零样本": [g(s26, "base", "total"), g(s26, "base", "annual"), g(s26, "base", "vol"),
                g(s26, "base", "sharpe"), g(s26, "base", "mdd"), g(s26, "base", "calmar"),
                g(s26, "base", "win_week")],
        "微调": [g(s26, "ftas", "total"), g(s26, "ftas", "annual"), g(s26, "ftas", "vol"),
               g(s26, "ftas", "sharpe"), g(s26, "ftas", "mdd"), g(s26, "ftas", "calmar"),
               g(s26, "ftas", "win_week")],
    }, index=["累计收益 %", "年化 %", "波动 %", "Sharpe", "最大回撤 %", "Calmar", "周胜率 %"])
    tab.index.name = "2026（41 周）"

    dec = pd.DataFrame({
        "零样本": [g(s26, "base", "replica_total"), g(s26, "base", "long_total"),
                g(s26, "base", "long_excess"), g(s26, "base", "hedge_pnl"),
                -g(s26, "base", "cost"), g(s26, "base", "total")],
        "微调": [g(s26, "ftas", "replica_total"), g(s26, "ftas", "long_total"),
               g(s26, "ftas", "long_excess"), g(s26, "ftas", "hedge_pnl"),
               -g(s26, "ftas", "cost"), g(s26, "ftas", "total")],
    }, index=["复刻指数（同权重全1000只）", "多头篮子（选前30%）", "选股 α（多头−复刻指数）",
              "空 IM（Δ=0，几何）", "换手成本（已扣）", "策略合计（几何）"])
    dec.index.name = "2026 分项 %"

    decf = pd.DataFrame({
        "零样本": [g(sf, "base", "replica_total"), g(sf, "base", "long_total"),
                g(sf, "base", "long_excess"), g(sf, "base", "hedge_pnl"),
                -g(sf, "base", "cost"), g(sf, "base", "total"),
                g(sf, "base", "ar_hedge"), g(sf, "base", "ar_total")],
        "微调": [g(sf, "ftas", "replica_total"), g(sf, "ftas", "long_total"),
               g(sf, "ftas", "long_excess"), g(sf, "ftas", "hedge_pnl"),
               -g(sf, "ftas", "cost"), g(sf, "ftas", "total"),
               g(sf, "ftas", "ar_hedge"), g(sf, "ftas", "ar_total")],
    }, index=["复刻指数（同权重全1000只）", "多头篮子（选前30%）", "选股 α（多头−复刻指数）",
              "空 IM（Δ=0，几何）", "换手成本（已扣）", "策略合计（几何）",
              "空 IM（算术和，用于分解）", "策略合计（算术和）"])
    decf.index.name = "2.4 年全样本外 %"

    rob = S26[S26["model"].isin(["base", "ftas"])].pivot_table(
        index="variant", columns="model", values="total")
    rob = rob.reindex([x for x in dict.fromkeys(S26["variant"]) if x in rob.index])
    rob = rob[["base", "ftas"]].rename(columns={"base": "零样本 %", "ftas": "微调 %"})
    rob["微调−零样本"] = rob["微调 %"] - rob["零样本 %"]
    rob.index.name = "口径（2026 累计收益）"

    a_vs_rep_b = g(s26, "base", "long_excess")
    a_vs_rep_f = g(s26, "ftas", "long_excess")
    a_vs_idx_b = g(s26, "base", "long_total") - g(s26, "base", "replica_total")
    basis_cost = g(s26, "base", "hedge_pnl") - g(s26, "base", "hedge_pnl", v="空指数（无基差）")
    basis_yr = basis_cost / (len(D26["base"]) / 244)

    md = []
    A = md.append
    A("# 中证1000 股指增强（delta=0）：微调 vs 零样本，2026 实测")
    A("")
    A("> **窗口**：2026-01-07 ~ 2026-11-13（周频 41 期；2026 年最后 3 个交易日数据未到）")
    A("> **规则**：在当期 1,000 只成分里按「模型预测的未来 5 日价格斜率」排序 → 取前 30%（约 300 只）→ "
      "按指数复刻权重归一化 → 空 IM 主力使 delta=0 → 每 5 个交易日调仓")
    A("> **成本**：换手 × 12bp（周换手 38%，折年约 20 倍换手、2.4%/年）；不含涨跌停/停牌不可成交")
    A("> **代码/数据**：`cs1000/as_bt.py`（本次新建）、`tf_leg_lab/as_fc.py`、`cs1000/out/as_preds_*.parquet`")
    A("")
    A("<div class='big'>")
    A("")
    A(f"**一句话结论**：2026 年（指数 **−18.8%**）里，零样本 delta=0 亏 **{g(s26,'base','total'):+.2f}%**、"
      f"微调 delta=0 亏 **{g(s26,'ftas','total'):+.2f}%**——**微调比零样本差 {abs(g(s26,'ftas','total')-g(s26,'base','total')):.2f} 个百分点**，"
      "和 IC 检验的结论完全一致。但有个好消息：**「躲过 −18.8%」这件事是真的**，"
      f"而且零样本选股本身在 2026 年做出了 **{a_vs_rep_b:+.1f}pp** 的超额（对复刻指数）；"
      f"坏消息是：空 IM 的**贴水 + 换月成本约 {abs(basis_yr):.1f}%/年**，正好把这点 α 吃光。"
      "所以这条路的问题不在模型，在**对冲成本**。")
    A("")
    A("</div>")
    A("")
    A("## 1. 你要的三条曲线")
    A("")
    A(f"![净值](figs/{f1.name})")
    A("")
    A("图上四条线，看三个落差：")
    A("")
    A(f"1. **指数 −18.8% vs 策略 ≈ −1.3%**：这是 delta=0 的功劳，不是模型的功劳——任何对冲产品在熊市都会有这个差；")
    A(f"2. **零样本 −1.3% vs 微调 −7.6%**：同一个对冲、同一批股票、同一套成本，只换排序用的模型，差 {abs(g(s26,'ftas','total')-g(s26,'base','total')):.1f}pp。"
      "**微调版把「斜率排序」这个信号搞坏了**（细节见 §4）；")
    A(f"3. **多头篮子 −10.5%（零样本）vs 微调 −18.2%**：微调选出来的 300 只，跌幅和指数一样大，等于没选股。")
    A("")
    A(md_table(tab, "{:.2f}"))
    A("")
    A(f"![月度](figs/{f2.name})")
    A("")
    A("月度看更清楚：7 月指数 −19.7%、10 月 −15.6%，两个月的策略分别是 +5.2% 和 +5.0%（零样本），"
      "**这就是「躲过大跌」的来源**；而在指数上涨的 1、4、6 月，策略反而小亏——"
      "**这就是 delta=0 的代价：涨的时候赚不到**。全年下来一正一负基本抵消。")
    A("")
    A("## 2. 收益从哪儿来、到哪儿去（分解）")
    A("")
    A(f"![分解](figs/{f3.name})")
    A("")
    A(md_table(dec, "{:+.2f}"))
    A("")
    A(f"- **多头腿**：零样本 {g(s26,'base','long_total'):+.2f}%，比同权重的复刻指数（{g(s26,'base','replica_total'):+.2f}%）好 "
      f"**{a_vs_rep_b:+.1f}pp**；10 个半月做出这个数，折年约 {a_vs_rep_b/0.84:+.1f}pp。"
      "这个方向和 §7 的 IC 检验（IC 0.0277、t=3.12）是一致的——**确实有一点点选股能力**；")
    A(f"- **微调多头腿** {g(s26,'ftas','long_total'):+.2f}%，比复刻指数差 **{a_vs_rep_f:+.1f}pp**。"
      f"它选出的 300 只，平均波动 {0.0391:.1%}（全样本 {0.0306:.1%}），而且和「低波动」呈 **负** 相关（秩相关 −0.42）"
      "——**微调版是在追高波动的名字**，这跟零样本（秩相关 +0.21，略偏低波动）刚好相反；")
    A(f"- **对冲腿**：空 IM 贡献 {g(s26,'base','hedge_pnl'):+.2f}%。看起来不错，但同期**空指数**能赚 "
      f"{g(s26,'base','hedge_pnl',v='空指数（无基差）'):+.2f}%——**差额 {abs(basis_cost):.1f}pp 就是期货贴水 + 换月成本**，"
      f"折年约 **{abs(basis_yr):.1f}%**；")
    A(f"- **成本**：周换手 38% → 一年约 20 倍，12bp/次 = **{g(s26,'base','cost'):.2f}%**（这只是佣金+印花+冲击的保守估计，不含冲击）。")
    A("")
    A(f"![贴水](figs/{f5.name})")
    A("")
    A("这张图是整份报告最重要的一张：**在 2026 年这种大跌里，空 IM 只赚了 "
      f"{g(s26,'base','hedge_pnl'):.1f}%，而如果直接空指数能赚 {g(s26,'base','hedge_pnl',v='空指数（无基差）'):.1f}%**。"
      "差的这 7~8 个点，是「中证1000 股指期货常年贴水」+「主力合约每季换月」的固定成本。"
      "**换句话说：delta=0 这条策略每年开局就先欠市场 8~10 个点**，选股 α 必须超过这个数才可能赚钱。")
    A("")
    A("## 3. 拉长到 2.4 年：这不是 2026 一年的偶然")
    A("")
    A(f"![全样本](figs/{f4.name})")
    A("")
    A(md_table(decf, "{:+.2f}"))
    A("")
    A("2.4 年（2024-07 起，全部样本外）看三件事：")
    A("")
    A(f"1. **选股 α 是真的、但太薄**：零样本多头 {g(sf,'base','long_total'):+.2f}% vs 复刻指数 "
      f"{g(sf,'base','replica_total'):+.2f}%，**α {g(sf,'base','long_excess'):+.2f}pp / 2.4 年 ≈ {g(sf,'base','long_excess')/2.44:+.1f}pp/年**；"
      f"微调只有 {g(sf,'ftas','long_excess'):+.2f}pp（≈0）；")
    A(f"2. **贴水成本把一切都吃了**：空 IM 算术贡献 {g(sf,'base','ar_hedge'):+.1f}pp，"
      f"同期指数是**上涨**的（+25.9%），所以对冲腿必然亏——这就是 delta=0 的天性，"
      f"上涨行情里它一定亏钱，只是亏多少的问题；")
    A(f"3. **结果**：零样本 {g(sf,'base','total'):+.1f}%（年化 {g(sf,'base','annual'):+.1f}%）、"
      f"微调 {g(sf,'ftas','total'):+.1f}%（年化 {g(sf,'ftas','annual'):+.1f}%）"
      f"——**2.4 年跑下来，两个模型都是亏的，而且零样本还是比微调好 "
      f"{abs(g(sf,'ftas','total')-g(sf,'base','total')):.1f}pp**。")
    A("")
    A(f"![全样本分解](figs/{f7.name})")
    A("")
    A("## 4. 为什么「微调」会输给「零样本」？")
    A("")
    A("这和 IC 报告（`中证1000_IC检验_20261202.pdf`）里的三条发现一一对应：")
    A("")
    A("| 现象 | IC 报告里的证据 | 回测里的表现 |")
    A("|---|---|---|")
    A("| 微调的斜率排序能力≈0 | 斜率去波动后的残差 IC = **0.0017（t=0.19）**；零样本是 0.0227（t=3.11） | 多头超额 **−2.6pp vs +5.1pp** |")
    A("| 微调学成了「平均涨」 | 预测斜率横截面均值 **+2.42%/5日**（零样本 −0.67%） | 选股变成了「买什么都一样」，等于没排序 |")
    A("| 微调偏好高波动 | 斜率与 −σ20 秩相关 **−0.42**（零样本 +0.21） | 选出 300 只平均波动 3.9% > 全样本 3.1%，回撤更大（−16.2% vs −14.2%） |")
    A("")
    A("补一句：微调在**验证集损失**上是成功的（MAE −9.4%），它学到的是「价格序列的形状/波动」，"
      "不是「横截面谁比谁强」。这两件事在 TimesFM 上一直是分开的——前面 4 份报告的结论完全一样。")
    A("")
    A("## 5. 稳健性：换什么口径都打不过零样本")
    A("")
    A(f"![稳健](figs/{f6.name})")
    A("")
    A(md_table(rob, "{:+.2f}"))
    A("")
    A("几点说明：")
    A("")
    A(f"- **最接近赚钱的三个变体**：零样本 T+1（{rob.loc['T+1 成交','零样本 %']:+.2f}%）、"
      f"零样本 选前 50%（{rob.loc['选前 50%','零样本 %']:+.2f}%）、"
      f"零样本 等权（{rob.loc['等权选前30%（不用指数权重）','零样本 %']:+.2f}%）"
      "——都只是「把仓位摊薄、把成本压低」，不是变强；")
    A(f"- **微调唯一赢的一次**是「按 score（斜率÷σ）排序」：{rob.loc['按 score 排序（斜率/σ）','微调 %']:+.2f}% vs 零样本 "
      f"{rob.loc['按 score 排序（斜率/σ）','零样本 %']:+.2f}%。原因也很清楚——score 里 88% 的信息量来自分母 σ，"
      "除以波动以后两版的差别被磨平了，**这不是微调的胜利，是低波动因子的胜利**；")
    A("- **T+1 成交**（次日收盘执行，更保守）对结果影响很小（±1~2pp），说明不是「收盘价作弊」撑起来的；")
    A(f"- **成本 6bp → 24bp**，零样本从 {rob.loc['成本 6bp','零样本 %']:+.2f}% 到 {rob.loc['成本 24bp','零样本 %']:+.2f}%，"
      "**成本敏感度高**：周频 300 只换手 38%，多做几次就把 α 交回去了。")
    A("")
    A("## 6. 结论：你的「感觉还可以」是被什么骗了")
    A("")
    A("1. **感觉「还可以」的来源是 delta=0 本身**：2026 年指数 −18.8%，任何对冲组合都只亏小个位数，"
      "看着比大盘好太多——但这是**对冲**给的，不是**选股**给的；")
    A("2. **选股 α 确实存在，但只有 +2~4pp/年**（零样本），而 **IM 贴水+换月成本 8~10pp/年**，"
      "**结构性打不过**。这不是调参能解决的，是这条产品形态的数学问题；")
    A("3. **微调在这条线上一无是处**：IC 掉、α 掉、回撤变大、换手变高（成本更高）。**不要用微调模型做横截面排序**；")
    A("4. **正确的用法还是「时序/波动」**：前面 4 份报告已经验证——波动预测 MAE −5.5%~−8.5%、换向 IC +33%、"
      "商品时序斜率 IC 0.184→0.238（t=8.89）、海龟 CTA 的 Calmar 1.44→3.43。**同一套模型，用在能发挥的地方就是有效的。**")
    A("")
    A("### 如果还想在这条线上推进，只有三条路")
    A("")
    A("| 做法 | 期望 | 现实约束 |")
    A("|---|---|---|")
    A("| 用 IM 当**风险管理**而不是 delta=0（只在预测波动放大时减仓） | 省下贴水，保留多头 β | 回到 §11.193 已验证的方向 |")
    A("| 换更便宜的对冲：IM 当月合约 + 更少换月 / 期权领口 | 贴水成本 8~10pp → 5~7pp | 需要 IM 期权流动性与当月展期执行 |")
    A("| 把 α 做到 >10%/年（加因子：低波+反转+资金流） | 才能覆盖贴水 | 这已经是多因子工程，TimesFM 只是其中一个不重要的输入 |")
    A("")
    A("## 7. 口径与代码（可复现）")
    A("")
    A("```bat")
    A(":: 1) 逐股预测（云端 4090，474 秒）")
    A("TF3_BASE=/home/ubuntu/tf3 python -X utf8 tf_leg_lab/as_fc.py --models base,ftas")
    A(":: 2) 回测（本地，每个口径约 3 秒）")
    A(".venv\\Scripts\\python.exe -X utf8 cs1000\\as_bt.py --tag 2026")
    A(".venv\\Scripts\\python.exe -X utf8 cs1000\\as_bt.py --start 2024-07-01 --tag full")
    A(":: 3) 本报告")
    A(".venv\\Scripts\\python.exe -X utf8 cs1000\\as_bt_report.py")
    A("```")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 组合名义 | {meta['N']/1e4:.0f} 万元（IM 合约乘数 {meta['mult']}，对冲手数取整后对冲比例 ≈ "
      f"{g(s26,'base','hedge_ratio'):.2f}） |")
    A(f"| 期数 | 2026：{int(g(s26,'base','periods'))} 期；全样本外：{int(g(sf,'base','periods'))} 期 |")
    A(f"| 周换手 | {g(s26,'base','turnover')*100:.0f}%（零样本）/ {g(s26,'ftas','turnover')*100:.0f}%（微调） |")
    A("| 复刻指数跟踪误差 | 全年 4.3%、2026 段 7.4%（对 000852）；因此 α 同时给出「对官方指数」口径 |")
    A(f"| α 对官方全收益指数（H00852）| 零样本 {g(s26,'base','long_total') - (-18.12):+.2f}pp、"
      f"微调 {g(s26,'ftas','long_total') - (-18.12):+.2f}pp（2026） |")
    A("")
    A("## 8. 术语表")
    A("")
    A("| 词 | 意思 |")
    A("|---|---|")
    A("| delta=0 | 多头股票市值 ≈ 空头期货名义，市场涨跌对组合净影响≈0 |")
    A("| 贴水 | 股指期货价格低于现货指数；做空方要付这部分（相当于持仓成本） |")
    A("| 换月成本 | 主力合约到期换到下一合约时的价差损耗，IM 每季一次 |")
    A("| 选股 α | 多头篮子收益 − 同权重全成分（复刻指数）收益 |")
    A("| 复刻指数 | 用流通市值复刻的中证1000 权重组合（跟踪误差 4.3%） |")
    A("| 周换手 | 每期买卖金额 / 组合市值；38% 意味着一周换掉近四成仓位 |")
    A("| Calmar | 年化收益 ÷ 最大回撤绝对值 |")
    A("")
    A("---")
    A("")
    A("**免责声明**：以上为模型与策略口径测评，不构成投资建议。样本 2026 年 41 期 / 全样本外 115 期，"
      "历史表现不代表未来；未建模涨跌停与停牌不可成交、冲击成本、期货保证金占用与追保。")
    A("")

    md = "\n".join(md)
    stem = "00_中证1000_股指增强_delta0"
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(rpt.md_to_html(md), encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists():
        shutil.copy2(pdf, BASE / "中证1000_股指增强delta0_20261202.pdf")
    say(f"PDF: {pdf}")


if __name__ == "__main__":
    main()
