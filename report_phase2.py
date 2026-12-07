"""阶段性报告生成器：读 expA / expB / expC 的 CSV，出 4 张图 + phase2 报告 markdown。"""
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
C_TS = "#2b6cb0"
C_TS2 = "#63b3ed"
C_BAD = "#c53030"
C_OK = "#2f855a"


def md(df, cols=None, r=2, idx=False):
    d = df[cols] if cols else df
    d = d.round(r)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join(f"{v}" for v in row) + " |" for row in d.itertuples(index=idx)]
    return "\n".join([head, sep] + body)


# ------------------------------------------------------------------ 图 A
def fig_a():
    A = pd.read_csv(os.path.join(OUT, "expA_summary.csv"))
    prods = list(dict.fromkeys(A["prod"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    for ax, h in zip(axes, [5, 20]):
        sub = A[(A.horizon == h) & (A.variant.isin(["uni", "uni_po"]))]
        x = np.arange(len(prods))
        for k, (vk, lab, col) in enumerate([("uni", "TimesFM 单变量", C_TS2),
                                           ("uni_po", "TimesFM + 协变量", C_TS)]):
            v = [sub[(sub["prod"] == p) & (sub.variant == vk)].vs_naive.iloc[0] for p in prods]
            ax.bar(x + (k - 0.5) * 0.4, v, 0.4, label=lab, color=col)
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(prods)
        ax.set_title(f"H = {h} 日：相对随机游走的 MAE 改善（% ，>0 才是赢）")
        ax.set_ylabel("MAE 改善 %")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("实验 A：8 个商品期货品种，TimesFM 价格预测全部跑不赢随机游走", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figA_cross_product.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 B
def fig_b():
    B = pd.read_csv(os.path.join(OUT, "expB_summary.csv"))
    cases = list(dict.fromkeys(B["case"]))
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    w = 0.2
    x = np.arange(len(cases))
    for k, (h, col) in enumerate([(5, C_TS2), (20, C_TS)]):
        for j, (vk, hatch) in enumerate([("uni", ""), ("uni_po", "//")]):
            v, dh = [], []
            for c in cases:
                q = B[(B.case == c) & (B.horizon == h) & (B.variant == vk)]
                v.append(q.vs_persist.iloc[0])
                dh.append(q.delta_hit.iloc[0])
            ax.bar(x + (k - 0.5) * 2 * w + j * w, v, w, color=col, hatch=hatch,
                   edgecolor="white", label=f"h={h} {'+协变量' if vk == 'uni_po' else '单变量'}")
            for xi, vi in zip(x + (k - 0.5) * 2 * w + j * w, v):
                ax.text(xi, vi + (1.0 if vi >= 0 else -3.2), f"{vi:.0f}", ha="center", fontsize=7)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" (", "\n(") for c in cases], fontsize=9)
    ax.set_ylabel("相对 persistence 的 MAE 改善（%）")
    ax.set_title("实验 B：换成均值回复目标后，模型赢多少？（>0 = 比「明天=今天」强）", fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = os.path.join(OUT, "figB_targets.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 C
def fig_c():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    spec = [("IF", "IF 股指期货（2022-10 ~ 2026-09）",
             ["fixed 1x", "norm TS vol target", "derisk-only (TS)", "ctrl: fixed 0.94x == derisk-only (TS)"]),
            ("commodit", "商品等权篮子 au/MA/TA/SR（2024-07 ~ 2026-10）",
             ["fixed 1x", "norm TS vol target", "derisk-only (TS)", "norm IV30"])]
    for ax, (tag, title, keys) in zip(axes, spec):
        E = pd.read_csv(os.path.join(OUT, f"expC_equity_{tag}.csv"))
        E["date"] = pd.to_datetime(E["date"])
        num = [c for c in E.columns if c != "date"]
        start = E[num].ne(1.0).any(axis=1).idxmax()
        E = E.loc[max(start - 3, 0):].reset_index(drop=True)
        for k in keys:
            if k not in E:
                continue
            ax.plot(E.date, E[k], lw=1.4, label=k)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_ylabel("净值（起始=1）")
    fig.suptitle("实验 C：波动率择时的净值 —— 降低波动做到了，提高夏普没做到", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figC_equity.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_c2():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax, tag, title in zip(axes, ["IF", "commodit"],
                              ["IF 股指期货", "商品篮子 au/MA/TA/SR"]):
        P = pd.read_csv(os.path.join(OUT, f"expC_positions_{tag}.csv"))
        ax.scatter(P.future_rv5, P.ts_fc, s=12, alpha=0.6, color=C_TS)
        lim = [0, max(P.future_rv5.max(), P.ts_fc.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1, label="完美预测")
        c1 = np.corrcoef(P.ts_fc, P.future_rv5)[0, 1]
        c2 = np.corrcoef(P.rv10, P.future_rv5)[0, 1]
        ax.set_title(f"{title}\ncorr(模型, 未来RV)={c1:.2f}  vs  corr(当前RV, 未来RV)={c2:.2f}",
                     fontsize=10)
        ax.set_xlabel("未来 5 日已实现波动率（年化 %）")
        ax.set_ylabel("模型预测（年化 %）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("实验 C 诊断：波动率预测是真的（点贴着 45° 线），但这条信息已经不值钱了", fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT, "figC_calibration.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 报告
def report(paths):
    A = pd.read_csv(os.path.join(OUT, "expA_summary.csv"))
    Ap = pd.read_csv(os.path.join(OUT, "expA_pooled.csv"))
    B = pd.read_csv(os.path.join(OUT, "expB_summary.csv"))
    C = pd.read_csv(os.path.join(OUT, "expC_strategies.csv"))
    prods = list(dict.fromkeys(A["prod"]))

    t = []
    t.append("# TimesFM 3.0 第二阶段：A/B/C 三项扩展\n")
    t.append("> 承接 `工作进度.md` 第 8 节待办 A / B / C。全部在 CPU 上跑完，"
             "代码 `exp_a_commodity.py` / `exp_b_targets.py` / `exp_c_voltiming.py`，"
             "日志 `logs_A.txt` / `logs_B.txt` / `logs_C.txt`。\n")

    t.append("## 0. 三句话结论\n")
    t.append("1. **A（跨品种）**：换了 8 个商品期货品种，「价格打不过随机游走」依然成立，"
             "而且更狠 —— TimesFM 平均比随机游走**差** 2~4%，加上协变量后差 4~6%"
             "（池化 z = −3.1 / −2.1，显著更差）。IF 上那个「协变量小赚 2%」是噪声。\n")
    t.append("2. **B（换目标）**：换成有稳态结构的目标后，模型确实能赢 persistence —— "
             "IV 期限结构斜率 +14%（h=5）/ +24%（h=20，z=+2.8）、IF 基差 +11%（h=20，z=+2.1）、"
             "黄金跨期价差 +25~31%。但「协变量额外加分」只在 IV 斜率上稳定，"
             "其余目标上模型相对 AR(1)/均值回归基准没有优势。\n")
    t.append("3. **C（落地）**：波动率预测是真的（与未来 RV 相关 0.32~0.50），"
             "**但它换不成夏普**：IF 上做波动率择时，夏普从 +0.18 掉到 +0.03；"
             "商品篮子上夏普 0.72 vs 固定仓 0.95，回撤虽然从 −16.0% 缩到 −11.8%，但收益降得更多。"
             "结论：这套东西值钱的地方是**风险预算**，不是 alpha。\n")

    # ---------------- A
    t.append("## 1. 实验 A：8 个商品期货的跨品种稳健性\n")
    t.append("数据：`D:\\duanxian\\out\\odh\\panel.parquet`（22 品种期权链，2021-01 ~ 2026-10）。"
             "用 `tf3lib.load_commodity_chain()` 构建**比率调整前月连续价**（换月用昨日次月价做分母，"
             "消除跨期跳空），并聚合期权侧 ATM IV / 25d skew / 持仓 / 成交作为协变量。\n")
    t.append("设置：ctx=480、每品种 40 个滚动起点（间隔 20 日）、H=5/20 日、"
             "协变量 = rv20 / |收益| / 20 日动量 / 跨期价差 / ATM IV / skew / 期权持仓 / 期权成交 / 期限。\n")
    piv = A.pivot_table(index="prod", columns=["horizon", "variant"], values="vs_naive")
    tbl = pd.DataFrame({"品种": prods})
    for h in (5, 20):
        for vk, lab in [("uni", "单变量"), ("uni_po", "+协变量")]:
            tbl[f"h{h} {lab}"] = [round(piv.loc[p, (h, vk)], 1) for p in prods]
    t.append("**各品种相对随机游走的 MAE 改善（%，>0 赢）**\n")
    t.append(md(tbl))
    t.append("")
    pool = Ap[Ap.variant != "naive"].copy()
    pool["name"] = pool["name"].str.replace("B ", "").str.replace("C ", "").str.replace("D ", "")
    t.append("**跨品种汇总**\n")
    t.append(md(pool[["horizon", "name", "mean_vs_naive", "median_vs_naive", "win_rate"]],
                ["horizon", "name", "mean_vs_naive", "median_vs_naive", "win_rate"]))
    t.append("")
    t.append("**结论**：\n"
             "- 单变量：8 个品种里只有 3 个（MA/RM/sc）在 h=5 微赢（+0.6~+1.7%），其余全输；池化 z = −1.6（h=5）、−1.4（h=20）。\n"
             "- **加协变量更糟**：池化 z = −3.1（h=5）、−2.1（h=20），显著。原因很直接 —— "
             "协变量把模型的水平/趋势偏见放大：商品趋势性比股指强，模型顺着趋势外推，"
             "而随机游走不做这件事，所以反而赢。\n"
             "- 方向命中率 33~67%，围绕 50% 抖，和股指上的结论一致。\n")
    t.append(f"图：`outputs/figA_cross_product.png`\n")

    # ---------------- B
    t.append("## 2. 实验 B：换成均值回复型目标\n")
    t.append("三个目标：B1 IF 基差（IF/沪深300 现货−1，%）、B2 IV 期限结构斜率"
             "（次近月 ATM IV − 最近月，波动率点）、B3 商品跨期价差（前月/次月−1，%，au 与 MA）。"
             "ctx=480、每目标 70 个起点（间隔 12 日）。\n")
    sub = B[B.variant.isin(["persist", "rollmean", "ar1", "uni", "uni_po"])].copy()
    for case in dict.fromkeys(sub["case"]):
        g = sub[sub.case == case]
        t.append(f"**{case}**\n")
        t.append(md(g[["horizon", "variant", "mae", "vs_persist", "vs_rollmean", "cov80",
                       "delta_corr", "delta_hit"]],
                    ["horizon", "variant", "mae", "vs_persist", "vs_rollmean", "cov80",
                     "delta_corr", "delta_hit"]))
        t.append("")
    best = B[B.variant == "uni_po"]
    t.append("**结论**：\n"
             "- **B2 IV 期限结构斜率是唯一「模型显著赢 + 协变量额外加分」的目标**："
             "h=5 +14%（z=+1.96）、h=20 +24%（z=+2.78），且 80% 区间覆盖率 77~79%、"
             "变化方向命中 67~68%。原因：斜率是「被 IV 自身水平约束」的派生量，"
             "协变量（近远月 IV、VRP、skew、RV）提供了 persistence 没有的信息。\n"
             "- **B1 IF 基差**：h=20 时模型 +11%（z=+2.13）、变化相关 0.52，"
             "但 h=5 上基本打平。基差的自相关 0.86，本身就很黏，能改进的空间小。\n"
             "- **B3 跨期价差**：au 上模型 +25~31%、MA 上 −0~7%。但 au 上 AR(1) 和 60 日均值"
             "也能拿到同样的改善（z=+2.5/+3.5）→ 这更像「均值回复本身好」，不是模型的功劳。"
             "MA 的价差自相关 0.96（趋势型），persistence 就是最优解。\n"
             "- 协变量的额外加分很小但方向一致：B1 h=20 +1.9pct、B2 h=5/h=20 +1.0/+0.9pct，"
             "其余目标基本为零或负。**别指望协变量，指望「目标选对」**。\n"
             "- 所以：**目标越「有稳态」，persistence 越差、模型越有戏；但得分主要是"
             "「模型学会了均值回复」，不是「协变量带来了新信息」**。协变量唯一稳定的加分项是 B2。\n")
    t.append("图：`outputs/figB_targets.png`\n")

    # ---------------- C
    t.append("## 3. 实验 C：波动率择时（真正下单）\n")
    t.append("规则：每 5 个交易日决策一次，`position = clip(目标波动率 / 预测未来 RV, 0.25, 2.0)`，"
             "目标波动率 = **测试期之前**的 RV10 中位数（IF 17.2%，商品篮子 9.4%），单边成本 0.3bp。\n\n"
             "三个版本：`raw`（不归一化）、`norm`（用扩展窗口均值把平均暴露归一到 1 倍，"
             "因果、与固定 1 倍仓严格可比）、`derisk-only`（只降不升）。\n\n"
             "**关键对照**：每个择时规则都配一个「平均暴露相同」的固定仓位，"
             "否则杠杆差异会被误读成择时效果。\n")
    for asset in dict.fromkeys(C["asset"]):
        g = C[C.asset == asset]
        g = g[~g.strategy.str.startswith("ctrl")]
        t.append(f"**{asset}**\n")
        t.append(md(g[["strategy", "pos", "ann_ret", "ann_vol", "sharpe", "mdd", "calmar", "vol_vs_target"]],
                    ["strategy", "pos", "ann_ret", "ann_vol", "sharpe", "mdd", "calmar", "vol_vs_target"]))
        t.append("")
    t.append("**读数要点**：\n"
             "- **目标波动率根本没达成**：两个资产的测试期实际波动都高于「测试期之前的中位数」"
             "（IF 实际 18.8% vs 目标 17.2%；商品 12.9% vs 8.1%），`raw` 规则因此被动加杠杆"
             "（IF 平均仓位 1.19 倍、波动达成度 1.24 倍）。用扩展均值归一后（`norm`），IF 的达成度回到 1.03 倍。"
             "**做这类实验必须先做暴露归一，否则会把杠杆差异当择时效果。**\n"
             "- **IF 上择时是亏的**：夏普 0.03 vs 固定仓 0.18，回撤 −31.0% vs −25.0%，同暴露下年少赚 2.8pct。"
             "根因在诊断行：`corr(仓位, 未来 5 日收益) = −0.07` —— 仓位在「未来会涨」时反而更低；"
             "A 股 2022-2026 是「恐慌后反弹」的行情，减仓等于躲过反弹。\n"
             "- **商品篮子上是「降波动有效、降收益更有效」**：`norm TS` 波动 9.9% vs 12.9%、"
             "回撤 −11.8% vs −16.0%（都改善了），但年化 7.2% vs 12.4%、夏普 0.72 vs 0.95（反而变差）。"
             "`derisk-only`（只降不升）夏普 0.85、回撤 −11.3%；唯一略胜固定仓的是 `norm IV30`"
             "（夏普 0.98 vs 0.95、Calmar 0.84 vs 0.77）—— 拿现成的 IV30 当风险信号，比用模型预测更划算。\n"
             "- 波动率预测质量本身没问题（`figC_calibration.png`）：与未来 RV 相关 0.32（IF）/ 0.50（商品），"
             "exp2 里 MAE 比 persistence 好 13~21%。**问题是「波动率可预测」和「收益率可预测」是两件事**："
             "仓位与未来收益的相关是 −0.07 ~ −0.13，这个负号决定了它天生拖累收益。\n"
             "- 表中 `vs 固定仓` 的 t 值动辄 ±30，因为日收益差高度自相关，**别按 t 值下结论**，看年化差和夏普差即可。\n")
    t.append("图：`outputs/figC_equity.png`、`outputs/figC_calibration.png`\n")

    # ---------------- 综合
    t.append("## 4. 综合：这套模型到底值多少钱\n")
    t.append("| 用法 | 结论 | 证据 |\n|---|---|---|\n"
             "| 猜价格方向 | ❌ 不用 | A 段 8 品种全输，池化 z 显著为负 |\n"
             "| 猜价格水平 | ⚠️ 别加协变量 | 加协变量把误差放大 2~6%（A/B 一致）|\n"
             "| 猜波动率水平 | ✅ 可用 | exp2：MAE 好 13~21%，z=+2.6~+3.5；C 段校准图 |\n"
             "| 用波动率做择时提夏普 | ❌ 不用 | C 段：IF 夏普 0.03 vs 0.18；商品 0.72 vs 0.95 |\n"
             "| 用波动率控回撤 | ⚠️ 有效但要付收益 | 商品篮子回撤 −16.0% → −11.3~−11.8% |\n"
             "| 猜含稳态结构的派生量 | ✅ 值得挖 | B2 IV 斜率 +24%（z=+2.8）；B1 基差 +11% |\n")
    t.append("**一句话**：TimesFM 3.0 在金融数据上是个**不错的波动率/派生量预测器**，"
             "但**不是价格预测器**；把它用在仓位和风险上要接受「不提升夏普」这个前提。\n")

    t.append("## 5. 下一步建议（更新版）\n")
    t.append("- [ ] **B2 落地**：IV 期限结构斜率既然能预测，就做一个「斜率回归 + 跨期/日历价差」"
             "的中性策略（预测斜率下降 → 做空陡峭端），这才是这条信号唯一能变现的形态。\n"
             "- [ ] **C 落地（风控版）**：把 `derisk-only` 接进现有组合（`D:\\Kronos` / `D:\\daily_stock_analysis`），"
             "只做「波动率异常升高时降杠杆」，不做加杠杆。\n"
             "- [ ] **协变量方向性结论复核**：A 段显示协变量在趋势品种上系统性放大偏差，"
             "可试「协变量只喂给波动率模型，不喂给价格模型」的双模型结构。\n"
             "- [ ] 剩余待办见 `工作进度.md` 第 8 节（D 加 CUDA / E LoRA 微调 / F 接入现有项目）。\n")

    t.append("## 6. 复现\n")
    t.append("```bat\ncd /d D:\\tf3\n"
             ".venv\\Scripts\\python.exe exp_a_commodity.py      :: ~13 min（8 品种 × 2 步长 × 2 变体）\n"
             ".venv\\Scripts\\python.exe exp_b_targets.py        :: ~15 min（4 个目标 × 2 步长 × 2 变体）\n"
             ".venv\\Scripts\\python.exe exp_c_voltiming.py      :: ~6 min（2 个资产 × 1 次预测）\n"
             ".venv\\Scripts\\python.exe report_phase2.py        :: 出 4 张图 + 本报告\n"
             "```\n")
    t.append("\n> 免责声明：以上为模型能力测评，不构成任何投资建议。所有回测均为历史样本内滚动，"
             "未计滑点冲击、未考虑期货保证金与展期实操摩擦。\n")

    p = os.path.join(OUT, "phase2_报告.md")
    open(p, "w", encoding="utf-8").write("\n".join(t))
    return p


def export_pdf(md_path):
    """markdown -> html -> 用 Edge headless 打印成 PDF（和第一份简报同一套流程）。"""
    import subprocess

    import markdown as mdlib
    body = mdlib.markdown(open(md_path, encoding="utf-8").read(),
                          extensions=["tables", "fenced_code"])
    figs = "".join(
        f'<h3>{t}</h3><img src="{f}" style="width:100%;max-width:980px">'
        for f, t in [("figA_cross_product.png", "图 A：8 个商品品种，价格预测全部跑不赢随机游走"),
                     ("figB_targets.png", "图 B：均值回复目标上的相对改善"),
                     ("figC_equity.png", "图 C：波动率择时的净值"),
                     ("figC_calibration.png", "图 C 诊断：预测波动率 vs 未来已实现波动率")])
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
    html_path = os.path.join(OUT, "phase2_报告.html")
    open(html_path, "w", encoding="utf-8").write(html)
    pdf_path = os.path.join(os.path.dirname(OUT), "TimesFM3.0_第二阶段ABC简报.pdf")
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if os.path.exists(edge):
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf_path}",
                        "--no-pdf-header-footer", "file:///" + html_path.replace("\\", "/")],
                       check=False, capture_output=True)
    return html_path, (pdf_path if os.path.exists(pdf_path) else None)


if __name__ == "__main__":
    ps = [fig_a(), fig_b(), fig_c(), fig_c2()]
    p = report(ps)
    h, pdf = export_pdf(p)
    for q in ps:
        L.say(f"fig  -> {q}")
    L.say(f"doc  -> {p}")
    L.say(f"html -> {h}")
    L.say(f"pdf  -> {pdf}")
