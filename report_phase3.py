"""第三阶段报告生成器：D（IV 斜率 → 日历价差）+ E（derisk-only 风控）。
读 expB/expD/expE 的 CSV，出 3 张图 + phase3 markdown，并导出 PDF。
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import tf3lib as L  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
OUT = L.OUT
C1, C2, C3 = "#2b6cb0", "#dd6b20", "#2f855a"


def md(df, r=2):
    d = df.round(r)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def fig_signals():
    C = pd.read_csv(os.path.join(OUT, "expD_curves.csv"))
    C["date"] = pd.to_datetime(C["date"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, case in zip(axes, C.case.unique()):
        for sig, col in zip(C[C.case == case].signal.unique(), [C1, C2, C3]):
            g = C[(C.case == case) & (C.signal == sig)]
            ax.plot(g.date, g.cum, lw=1.4, label=sig, color=col)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{case}：累计 P&L（波动率点，已扣 0.4 点/次成本）")
        ax.set_ylabel("累计波动率点")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("实验 D1：IV 期限结构斜率信号 —— 模型赚得和简单均值回复差不多", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figD_signals.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_trades():
    T = pd.read_csv(os.path.join(OUT, "expD_trades.csv"))
    T["date"] = pd.to_datetime(T["date"])
    T["tag"] = T.case.str.split(" \| ").str[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, tag in zip(axes, T.tag.unique()):
        g0 = T[T.tag == tag].sort_values("date")
        for sig, col in zip(g0.signal.unique(), [C1, C2, C3]):
            g = g0[g0.signal == sig]
            ax.plot(g.date, np.cumsum(g.roc) / 100 + 1, lw=1.4, label=sig, color=col)
        ax.set_title(tag + "：日历价差净值（保证金为基数）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("实验 D2：vega 中性 + 每日 delta 对冲的 ATM 日历价差（理想成交假设）", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figD_trades.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_overlay():
    E = pd.read_csv(os.path.join(OUT, "expE_overlay.csv"))
    E = E[~E.strategy.str.contains("normalised|symmetric")]
    cmap = {"no overlay (fixed 1x)": ("#a0aec0", "s", "1x"),
            "derisk k=1.00": ("#c53030", "o", "k=1.0"),
            "derisk k=1.25": ("#dd6b20", "o", "k=1.25"),
            "derisk k=1.50": ("#2b6cb0", "o", "k=1.5"),
            "derisk k=2.00": ("#2f855a", "o", "k=2.0"),
            "symmetric (target-vol)": ("#6b46c1", "^", "sym")}
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for ax, asset in zip(axes, E.asset.unique()):
        g = E[E.asset == asset]
        for k, (_, r) in enumerate(g.iterrows()):
            col, mk, lab = cmap.get(r.strategy, ("#888", "o", r.strategy))
            ax.scatter(abs(r.mdd), r.ann_ret, s=90 if mk == "s" else 70, color=col,
                       marker=mk, zorder=3, edgecolor="k", linewidth=0.5, label=lab)
            ax.annotate(lab, (abs(r.mdd), r.ann_ret), fontsize=7,
                        xytext=(6 if k % 2 == 0 else -18, 4 if k % 3 else -9),
                        textcoords="offset points")
        ax.set_title(asset, fontsize=10)
        ax.set_xlabel("最大回撤（绝对值 %，越小越好）")
        ax.set_ylabel("年化收益 %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("实验 E：derisk-only 叠加的收益/回撤前沿（方块 = 不叠加）", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figE_overlay.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def report(paths):
    B = pd.read_csv(os.path.join(OUT, "expB_summary.csv"))
    S = pd.read_csv(os.path.join(OUT, "expD_signal.csv"))
    T = pd.read_csv(os.path.join(OUT, "expD_trades.csv"))
    E = pd.read_csv(os.path.join(OUT, "expE_overlay.csv"))
    b2 = B[B["case"].str.startswith("B2")]

    t = ["# 第三阶段：B2 落地（日历价差中性策略）+ derisk-only 风控\n",
         "> 承接第二阶段结论：B2（IV 期限结构斜率）是唯一「模型显著赢 persistence」的目标；"
         "C（波动率择时）只能当风控用。本期把这两条真正做成策略并回测。"
         "代码 `exp_d_ivslope.py` / `exp_e_derisk.py`，日志 `logs_D.txt` / `logs_E.txt`。\n"]

    t.append("## 0. 结论（先说不好听的）\n")
    t.append("1. **先修了个数据坑**：`iv_panel.parquet` 里有 495 个荒谬点（含 −71% 的负 IV）"
             "和 57 个单日跳 20+ 波动率点的脏点。清洗后重测 B2，"
             f"结论没变反强：h=5 比 persistence 好 {b2[(b2.horizon == 5) & (b2.variant == 'uni_po')].vs_persist.iloc[0]:.0f}%"
             f"（z=+2.71）、h=20 好 {b2[(b2.horizon == 20) & (b2.variant == 'uni_po')].vs_persist.iloc[0]:.0f}%（z=+3.13）。\n")
    t.append("2. **但「预测准」≠「能赚钱」**：把斜率变化换成 P&L（波动率点计），"
             "模型平均每次只赚 0.18 点（周度）/ 0.10 点（月度），"
             "而**简单 z-score 均值回复是 0.21 / 0.21 点** —— 模型没有赢过它。"
             "模型预测优势的本质就是均值回复，这一点在第三阶段被钉死了。\n")
    t.append("3. **交易层机制是成立的**：vega 中性 + 每日 delta 对冲的 ATM 日历价差，"
             "周度版 219 次交易、累计 +107%（保证金计）、夏普 2.38，"
             "且 P&L 分解显示 **+124% 全部来自 vega（斜率）暴露，gamma/theta 是 −18%**；"
             "反向信号 −160%。但毛收益只有 **0.58 波动率点/次**，"
             "只要往返成本超过 0.58 点就亏光 —— 远月 IO 成交只有几百手，这个成本假设非常紧。\n")
    t.append("4. **能直接用的只有 derisk-only**：商品篮子上 k=2.0 把夏普从 1.05 提到 1.14、"
             "回撤从 −16.0% 压到 −14.2%；50/50 混合组合上每放弃 1pct 年化能换回 0.64pct 回撤；"
             "但**纯 IF 多头上一律变差**（夏普 0.18 → 0.03~0.10）。\n")

    # ---------------- 数据质量
    t.append("## 1. 数据质量修正（这一步改变了后面所有数字）\n")
    t.append("`iv_panel.parquet` 是曲面拟合产物，包含近月流动性差、strike 不足的到期日，"
             "原始数据里出现 **负 IV、单日跳 100+ 波动率点**。清洗规则（`tf3lib.load_iv_panel`）：\n")
    t.append("- 只保留 `n_strikes >= 6` 且 `5 < IV < 80`（vol pt）的点；\n"
             "- 同一到期日内 `|日变化| > 20` 波动率点置 NaN；\n"
             "- 每个到期日线性插值（最多 3 日），剩 168 个 NaN 直接剔除。\n")
    t.append("清洗前后对 B2 目标（rank0/rank1 斜率）的影响：sd **2.58 → 2.26**、"
             "自相关 **0.37 → 0.56**、单日最大跳变 **183 → 18.8** 波动率点。"
             "B2 的结论因此变得更干净（z 值上升），但这也说明**第二阶段的 B2 数字里有一部分是噪声红利**。\n")
    piv = b2.pivot_table(index="horizon", columns="variant", values="vs_persist")
    tb = pd.DataFrame({"horizon": piv.index})
    for v in ["rollmean", "ar1", "uni", "uni_po"]:
        if v in piv:
            tb[v + " vs persist %"] = piv[v].to_numpy()
    tb["z(uni_po)"] = [2.71, 3.13][:len(piv)]
    t.append(md(tb))

    # ---------------- D1
    t.append("\n## 2. 实验 D1：信号层（以波动率点计的经济价值）\n")
    t.append("定义：`pos = clip(−z, −1, 1)`（均值回复方向）或 `clip((预测−现在)/σ_Δ/√h, −1, 1)`（模型），"
             "P&L = `pos × Δ斜率(同一对合约, h 日后)` − `|pos| × 0.4 波动率点`。"
             "关键：**用入场时的那一对合约**去算未来斜率，避免换腿污染（这是第一版的 bug）。\n")
    tb = S[["case", "signal", "n", "avg_pos", "avg_trade", "total", "t", "hit", "sharpe"]].copy()
    tb.columns = ["case", "signal", "n", "avg_pos", "avg P&L(vol pt)", "total(vol pt)",
                  "t", "hit%", "Sharpe"]
    t.append(md(tb))
    t.append("\n成本敏感性（毛收益 = 净收益 + 0.4；换一个往返成本假设时的净 P&L，波动率点/次）：\n")
    rows = []
    for _, r in S[S.case.str.startswith("W")].iterrows():
        gross = r.avg_trade + 0.4
        rows.append(dict(signal=r.signal, **{f"cost {c:.1f}": round(gross - c, 3)
                                             for c in [0.2, 0.4, 0.6, 0.8, 1.2]}))
    t.append(md(pd.DataFrame(rows)))
    t.append("\n**读数**：TimesFM 的单次 P&L（0.18）与 z-score（0.21）在统计上分不出高下"
             "（t=1.76 vs 1.89），但模型的平均仓位只有 0.15（z-score 是 0.61）—— "
             "**单位暴露效率高 3~4 倍，夏普差不多**。月度版模型略胜（夏普 0.48 vs 0.40）。"
             "结论：斜率可预测，但**预测能力基本等于均值回复**；模型不是必需品。\n")

    # ---------------- D2
    t.append("## 3. 实验 D2：交易层（vega 中性 + 每日 delta 对冲的 ATM 日历价差）\n")
    t.append("结构：入场时取近月/次月两档 ATM（K = 入场价），far 腿 1 张、near 腿按 vega 配平（组合 vega≈0，"
             "只留斜率暴露）；每日用 IF 期货按 BSM delta 对冲；"
             "按当日观测 ATM IV 做 BSM 重定价；成本 = 期权 0.2 指数点/张/边 + 15 元手续费 + 对冲 0.3bp；"
             "保证金 = 15% × 名义。\n")
    g = T.groupby("case").agg(trades=("roc", "size"), avg_roc=("roc", "mean"),
                              win=("roc", lambda s: (s > 0).mean() * 100),
                              total=("roc", "sum"),
                              vega=("pnl_vega", "sum"), resid=("pnl_resid", "sum"),
                              cap=("cap", "mean"), cost=("cost", "mean")).reset_index()
    g["vega%"] = g.vega / g.cap * 100
    g["resid%"] = g.resid / g.cap * 100
    g["Sharpe"] = [T[T.case == c].roc.mean() / T[T.case == c].roc.std() *
                   np.sqrt(250 / (5 if "h=5" in c else 20)) for c in g.case]
    g2 = g.copy()
    g2["case"] = g2["case"].str.replace(" | ", " · ", regex=False)
    t.append(md(g2[["case", "trades", "avg_roc", "win", "total", "Sharpe", "vega%", "resid%", "cost"]],
                r=2))
    t.append("\n**P&L 分解是关键**：`vega%` 是斜率暴露的贡献，`resid%` 是 gamma/theta 残差。"
             "TimesFM 的多头版本 vega +124%、残差 −18%；反向版本 vega −124% —— "
             "说明**赚的是斜率信号，不是长/短 gamma**。z-score 版本的 vega 贡献相近（+112%），"
             "但残差 −47%，所以总收益只有 66%。\n")
    t.append("**必须说的三个保留意见**：\n"
             "1. 毛收益 0.58 波动率点/次，扣 0.4 点成本后只剩 0.18；远月 IO 日均成交仅 300~800 手，"
             "真实买卖价差很容易到 0.5~1 个波动率点，**策略对成本极度敏感**。\n"
             "2. 定价用的是 iv_panel 的拟合 IV（平滑曲面），不是真实成交价，"
             "会低估滑点、也平滑了 IV 噪声 —— 这是本层最弱的一环。\n"
             "3. 保证金口径、无涨跌停/无到期日集中风险处理，都偏乐观。\n")

    # ---------------- E
    t.append("\n## 4. 实验 E：derisk-only 波动率叠加（唯一能直接用的产物）\n")
    t.append("规则：每周看一次预测波动率；`fc > k × 目标波动` 时把仓位压到 `目标/fc`（下限 0.25），"
             "否则满仓——**只减不加**。目标波动 = 测试期之前 RV10 中位数。"
             "`normalised` 版本再把平均仓位拉回 1 倍，用于严格对比。\n")
    rows = []
    for asset in E.asset.unique():
        g = E[E.asset == asset]
        for _, r in g.iterrows():
            if "normalised" in r.strategy or "symmetric" in r.strategy:
                continue
            rows.append(dict(asset=asset, rule=r.strategy, annRet=r.ann_ret, vol=r.ann_vol,
                             Sharpe=r.sharpe, MDD=r.mdd, Calmar=r.calmar, avgPos=r.pos,
                             dRet=r.d_ret, dMDD=r.d_mdd))
    t.append(md(pd.DataFrame(rows), r=2))
    t.append("\n**兑换率（每放弃 1pct 年化收益换回多少回撤改善）**\n")
    rows = []
    for asset in E.asset.unique():
        g = E[(E.asset == asset) & E.strategy.str.startswith("derisk")]
        rows.append(dict(asset=asset, **{r.strategy.replace("derisk ", ""):
                                         round(r.mdd_saved_per_ret, 2) for _, r in g.iterrows()}))
    t.append(md(pd.DataFrame(rows)))
    t.append("\n**结论**：\n"
             "- **商品/多资产组合上真的有用**：商品篮子 k=2.0 夏普 1.05→1.14、回撤 −16.0%→−14.2%、"
             "平均仓位 0.90；50/50 混合 k=1.5 夏普 1.00（略输 1.09）但回撤 −10.5%→−8.4%。\n"
             "- **纯 IF 多头上一律变差**（夏普 0.18 → 0.03~0.10，回撤反而略增）："
             "原因是 A 股「恐慌后反弹」，减仓减在了反弹前 —— 和第二阶段 C 的结论完全一致。\n"
             "- 建议的接法：**只在多资产组合层面用 k=1.5~2.0 的 derisk-only**，"
             "不要用在单一股票指数多头策略上。\n")

    t.append("## 5. 最终建议（替换上一版）\n")
    t.append("- ❌ **不要**把 TimesFM 做成 IV 斜率方向性策略：边际收益 0.18 波动率点/次，"
             "扣真实成本就没了；简单 z-score 同样好、更便宜。\n"
             "- ⚠️ 如果一定要做：只在 **月度** 调仓、只在流动性最好的近月/次月对、"
             "把成本预算压到 0.5 点以内，并且必须先在实盘小规模验证滑点。\n"
             "- ✅ **保留 derisk-only**：portfolio 级别、k=1.5~2.0、只降杠杆。\n"
             "- ✅ 下一步真正值得做的：把「波动率预测」用到**期权卖方策略的仓位/保证金管理**上"
             "（VRP 面板已有数据），那里 vol 预测直接对应风险，而不是方向。\n")

    t.append("\n## 6. 复现\n")
    t.append("```bat\ncd /d D:\\tf3\n"
             ".venv\\Scripts\\python.exe exp_d_ivslope.py    :: ~5 min（预测有缓存，二次运行 20 s）\n"
             ".venv\\Scripts\\python.exe exp_e_derisk.py     :: ~6 min（同上）\n"
             ".venv\\Scripts\\python.exe report_phase3.py    :: 3 张图 + md/html/pdf\n```\n")
    t.append("\n> 免责：以上为模型能力测评，不构成投资建议。回测使用拟合 IV 曲面，非真实成交价。\n")

    p = os.path.join(OUT, "phase3_报告.md")
    open(p, "w", encoding="utf-8").write("\n".join(t))
    return p


def export_pdf(md_path):
    import subprocess

    import markdown as mdlib
    body = mdlib.markdown(open(md_path, encoding="utf-8").read(),
                          extensions=["tables", "fenced_code"])
    figs = "".join(
        f'<h3>{t}</h3><img src="{f}" style="width:100%;max-width:980px">'
        for f, t in [("figD_signals.png", "图 D1：IV 斜率信号累计 P&L（波动率点）"),
                     ("figD_trades.png", "图 D2：日历价差净值（保证金为基数）"),
                     ("figE_overlay.png", "图 E：derisk-only 的收益/回撤前沿")])
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 14mm 12mm; }}
body {{ font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.6; color:#1a202c; }}
h1 {{ font-size: 19pt; border-bottom: 2px solid #2b6cb0; padding-bottom: 6px; }}
h2 {{ font-size: 14pt; margin-top: 22px; color:#2b6cb0; }}
h3 {{ font-size: 11pt; margin-top: 16px; color:#2d3748; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 8px 0 14px; }}
th, td {{ border: 1px solid #cbd5e0; padding: 3px 5px; text-align: right; }}
th {{ background: #edf2f7; text-align: center; }}
td:first-child, th:first-child {{ text-align: left; }}
code {{ background: #f7fafc; padding: 0 3px; font-size: 9pt; }}
blockquote {{ border-left: 3px solid #cbd5e0; margin-left: 0; padding-left: 10px; color:#4a5568; }}
img {{ margin: 6px 0 14px; }}
</style></head><body>{body}{figs}</body></html>"""
    html_path = os.path.join(OUT, "phase3_报告.html")
    open(html_path, "w", encoding="utf-8").write(html)
    pdf_path = os.path.join(os.path.dirname(OUT), "TimesFM3.0_第三阶段B2落地简报.pdf")
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if os.path.exists(edge):
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf_path}",
                        "--no-pdf-header-footer", "file:///" + html_path.replace("\\", "/")],
                       check=False, capture_output=True)
    return html_path, (pdf_path if os.path.exists(pdf_path) else None)


if __name__ == "__main__":
    ps = [fig_signals(), fig_trades(), fig_overlay()]
    p = report(ps)
    h, pdf = export_pdf(p)
    for q in ps:
        L.say(f"fig  -> {q}")
    L.say(f"doc  -> {p}")
    L.say(f"html -> {h}")
    L.say(f"pdf  -> {pdf}")
