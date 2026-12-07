"""第四阶段报告：横截面 VRP 组合（G）+ Gamma 开关（H）+ 15 分钟预测（F）
出 4 张图 + 大白话 markdown（含回测报告 / 策略报告 / 使用说明）→ PDF。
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
BLUE, ORANGE, GREEN, RED, GREY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#a0aec0"


def md(df, r=2):
    d = df.round(r)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


# ------------------------------------------------------------------ 图
def fig_vrp_scatter():
    """14 个品种：IV vs 过去 RV，点越靠上=期权越贵。"""
    C = L.add_comm_features(pd.read_parquet(os.path.join(OUT, "commodity_chain.parquet")))
    g = C.groupby("prod").agg(iv=("iv_pct", "mean"), rv=("rv20", "mean"),
                              n=("rv20", "size")).reset_index()
    g = g[(g.n >= 600) & (g.iv > 8)]
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.scatter(g.rv, g.iv, s=70, color=BLUE, edgecolor="k", linewidth=0.5, zorder=3)
    lim = [0, max(g.iv.max(), g.rv.max()) * 1.1]
    ax.plot(lim, lim, "k--", lw=1, label="IV = 实现波动（不多不少）")
    for _, r in g.iterrows():
        ax.annotate(r["prod"], (r.rv, r.iv), fontsize=8, xytext=(4, 4),
                    textcoords="offset points")
    ax.set_xlabel("过去 20 日已实现波动率（年化 %）")
    ax.set_ylabel("近月平值隐含波动率 IV（年化 %）")
    ax.set_title("14 个商品品种：点几乎全在虚线上方 → 期权普遍比实际波动贵", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "figG_vrp_scatter.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_g_curves():
    E = pd.read_csv(os.path.join(OUT, "expG_curves.csv"), index_col=0, parse_dates=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, h, keys in [(axes[0], "h5", [c for c in E.columns if c.startswith("h5")]),
                        (axes[1], "h20", [c for c in E.columns if c.startswith("h20")])]:
        for c in keys:
            col = BLUE if "模型" in c else (ORANGE if "传统" in c else GREY)
            ax.plot(E.index, E[c], lw=1.5, label=c.replace("h5 ", "").replace("h20 ", ""),
                    color=col)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{h[1:]} 日持有：累计 P&L（波动率点，每单位 vega）")
        ax.set_ylabel("累计波动率点")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("横截面 VRP 组合：卖「贵」的波动、买「便宜」的波动", fontsize=13)
    fig.tight_layout()
    p = os.path.join(OUT, "figG_curves.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_h_switch():
    R = pd.read_csv(os.path.join(OUT, "expH_gamma_switch.csv"))
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    cols = [RED if "做多" in s else GREEN for s in R.rule]
    x = np.arange(len(R))
    ax.bar(x, R.per_held, color=cols, edgecolor="white")
    for i, (_, r) in enumerate(R.iterrows()):
        if np.isfinite(r.per_held):
            ax.text(i, r.per_held + (0.4 if r.per_held >= 0 else -1.2), f"{r.per_held:.1f}",
                    ha="center", fontsize=8)
        else:
            ax.text(i, 0.5, "从不触发", ha="center", fontsize=8, color=GREY)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s[2:] for s in R.rule], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("每次持有赚（波动率点）")
    ax.set_title("Gamma 开关：买 gamma（红）系统性亏钱，卖 gamma（绿）赚；"
                 "择时只能改善「卖多少」，改变不了方向", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "figH_gamma.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_f_intraday():
    F = pd.read_csv(os.path.join(OUT, "expF_intraday.csv"))
    F = F[F.variant != "seasonal RV×mult"]
    F["label"] = F["variant"].str.replace("RV_h", "", regex=False)
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    w = 0.36
    for j, h in enumerate([4, 16]):
        g = F[F.h == h]
        ax.bar(np.arange(len(g)) + (j - 0.5) * w, g.mae, w,
               label=f"未来 {h} 根（{'1 小时' if h == 4 else '半天'}）",
               color=BLUE if h == 4 else ORANGE)
        for i, v in enumerate(g.mae):
            ax.text(i + (j - 0.5) * w, v + 0.1, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(F[F.h == 4])))
    ax.set_xticklabels(F[F.h == 4].label, fontsize=8)
    ax.set_ylabel("MAE（年化波动率百分点，越小越好）")
    ax.set_title("15 分钟级别：模型把误差压到最低（沪银，样本外 1 年）", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "figF_intraday.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ 报告
def report(paths):
    G = pd.read_csv(os.path.join(OUT, "expG_summary.csv"))
    H = pd.read_csv(os.path.join(OUT, "expH_gamma_switch.csv"))
    Fi = pd.read_csv(os.path.join(OUT, "expF_intraday.csv"))
    Ft = pd.read_csv(os.path.join(OUT, "expF_intraday_trade.csv"))
    Hd = pd.read_csv(os.path.join(OUT, "expH_days.csv"))

    def gv(h, sig, cost):
        q = G[(G.h == h) & (G.signal == sig) & (np.isclose(G.cost, cost))]
        return q.iloc[0] if len(q) else None

    t = ["# 波动率策略实战报告（第四阶段）\n",
         "> 本期把「波动率可预测」真正落成两个可回测的东西：**横截面 VRP 组合**（卖贵的、买便宜的）"
         "和 **Gamma 开关**（该不该持有买期权）；外加把上一轮的 **15 分钟预测**做成正式回测报告。\n"
         "> 全部大白话，含**回测报告 / 策略报告 / 使用说明**。想看名词解释见 `TimesFM3.0_今日工作总结_大白话版.pdf`。\n"]

    # ---------------- 0 一页纸
    v5 = gv(5, "② 卖 IV-模型预测RV（本项目）", 0.0)
    v5t = gv(5, "① 卖 IV-过去RV（传统）", 0.0)
    v5i = gv(5, "③ 对照：按 IV 水平", 0.0)
    v5b = gv(5, "⑤ 基准：无脑全卖（不做横截面）", 0.0)
    v5w = gv(5, "⑦ 加权全卖（按 IV 高低配权）", 0.0)
    h_long = H[H.rule.str.startswith("①")].iloc[0]
    h_short = H[H.rule.str.startswith("②")].iloc[0]
    t.append("## 0. 四句话结论\n")
    t.append(f"1. **中国商品期权长期偏贵**：14 个品种逐个看，期权全都贵过实际波动"
             f"（平均每家贵 +2.6 ~ +19.2 个波动率点）。所以**方向是「卖」不是「买」**——"
             f"一直买 gamma 每段亏 {abs(h_long.per_held):.1f} 点，一直卖 gamma 每段赚 "
             f"{h_short.per_held:.1f} 点。\n")
    t.append(f"2. **「卖贵买便宜」的多空结构是这轮最大的意外：它比「全部做空」差一半以上**。"
             f"每 5 天调仓（扣 0 成本，每单位 vega）："
             f"全部做空等权 {v5b['mean']:+.2f} 点/期（夏普 {v5b.sharpe:.1f}），"
             f"按 IV 高低加权全部做空 {v5w['mean']:+.2f} 点/期；"
             f"而「卖前 1/3 + 买后 1/3」只有 {v5i['mean']:+.2f}（按 IV 排序）"
             f"到 {v5['mean']:+.2f}（按模型排序）。"
             f"原因：**所谓「便宜」的品种其实也不便宜**，买腿等于白送钱。\n")
    t.append(f"3. **模型在横截面上是最差的排序器**：按「IV - 模型预测 RV」排序每期 {v5['mean']:+.2f}，"
             f"还不如「IV - 过去 RV」{v5t['mean']:+.2f} 和「按 IV 水平」{v5i['mean']:+.2f}。"
             f"Gamma 开关上同理：模型选时的夏普 5.1，传统分位选时 7.9。"
             f"**模型给的是「更准的波动率数字」，但排序不需要那么准。**"
             f"（这些夏普不可当真，见 2.4 节）\n")
    t.append("4. **15 分钟级别预测确实有效**：沪银 15 分钟波动率，模型 MAE 比「照抄当前」好 15%（1 小时）"
             "和 21%（半天），比 EWMA 也好 8~10%；用它判断「接下来更吵还是更安静」，方向命中 68~75%。"
             "但**交易成本比边际毛利更贵**，只能当「持仓时间过滤器」，不能每小时翻多空。\n")

    # ---------------- 1 数据与口径
    t.append("## 1. 数据与通用口径\n")
    t.append("| 项 | 内容 |\n|---|---|\n"
             "| 横截面品种 | 14 个商品期货/期权：AP/CF/MA/OI/PK/PX/RM/SA/SH/TA/UR/ag/au/sc |\n"
             "| 期权数据 | `D:\\duanxian\\out\\odh\\panel.parquet` 聚合出的近月 ATM IV（已按 delta 选平值）|\n"
             "| 价格数据 | 比率调整后的前月连续价（换月无跳空），用来算已实现波动 RV |\n"
             "| 15 分钟数据 | 沪银 ag 主力 1 分钟 → 15 分钟，2024-04-08 ~ 2025-04-07，242 个交易日 |\n"
             "| 「波动率点」 | 1 个波动率点 = 波动率 1 个百分点（如 20% → 21%）。本文 P&L 大多用这个单位 |\n"
             "| 已实现波动 RV | 用过去/未来 h 天的收益平方均值算，年化 |\n"
             "| 隐含波动 IV | 从期权价格反推的市场预期波动（本文取近月平值）|\n"
             "| VRP | IV − RV，即「期权贵的程度」|\n")

    # ---------------- 2 回测报告 1
    t.append("## 2. 回测报告 ①：横截面 VRP 组合（卖贵的、买便宜的）\n")
    t.append("### 2.1 策略定义（一句话一行）\n")
    t.append("- **标的池**：14 个流动的商品期权品种（剔除期权持仓过小、历史不足的）。\n"
             "- **排序信号**：`IV − 预期 RV`。预期 RV 有两个版本：① 过去 20 日 RV（传统）；"
             "② TimesFM 预测的未来 RV（本项目）。\n"
             "- **建仓**：每次调仓，把品种按信号从高到低排，**卖前 1/3、买后 1/3**，两侧各 1 单位 vega（vega 中性）。\n"
             "- **持有/调仓**：h = 5 天或 20 天，到期重排。\n"
             "- **盈亏口径**：方差互换式 —— 卖方赚 `IV − 未来 RV`，买方赚 `未来 RV − IV`，单位波动率点。\n"
             "- **成本**：每单位 vega 往返扣 c 个波动率点，c ∈ {0, 0.25, 0.5, 1.0}。\n")
    t.append("### 2.2 回测设置\n")
    t.append("| 项 | 值 |\n|---|---|\n"
             "| 样本区间 | 2024-09 ~ 2026-10（共同样本：模型口径可用的日子；全样本自 2023-09 起）|\n"
             "| 调仓次数 | 5 天版 110 次（共同样本）/ 20 天版 28 次 |\n"
             "| 每期持仓 | 多空版约 4~5 个做空 + 4~5 个做多；全卖版 14 个品种均仓或加权 |\n"
             "| 数据泄漏 | 无：排序只用当天及以前的 IV / RV / 模型预测 |\n"
             "| 计算 | 纯 CPU，模型预测 14 品种 × 2 个步长约 12 分钟（有缓存）|\n")

    t.append("### 2.3 回测结果（单位：波动率点／每单位 vega；共同样本，便于横向对比）\n")
    for _h in (5, 20):
        q = G[(G.h == _h) & (G["sample"] == "共同样本") & (G.cost.isin([0.0, 0.5]))].copy()
        q["期数"] = q.periods.astype(int)
        q = q[["signal", "期数", "cost", "mean", "ann", "sharpe", "hit", "mdd_volpts"]]
        q.columns = ["策略", "期数", "成本(点)", "每期(点)", "年化(点)", "夏普", "胜率%",
                     "最大回撤(点)"]
        t.append(f"**持有 {_h} 天版**\n")
        t.append(md(q, r=2))
        t.append("")
    t.append("\n**怎么读**：\n"
             "1. **排序方式的影响远小于「做不做多空」**：全部做空（等权）每期 "
             f"{v5b['mean']:+.2f}，按 IV 加权做空 {v5w['mean']:+.2f}，"
             f"而多空结构只有 {v5t['mean']:+.2f}~{v5i['mean']:+.2f}。**结论：只卖不买。**\n"
             "2. **按 IV 水平配权比按 VRP 配权更好**：IV 高既是「贵」，也是「赔率高」，"
             "两件事叠在一起效果最好。\n"
             "3. **成本主要打 5 天版**：加权全卖换手低，0→0.5 点几乎不变；"
             "5 天多空版掉 15%~20%，1.0 点时基本被吃掉。**仍然建议以月度为基准。**\n")
    t.append("### 2.4 必须说的四个保留意见\n")
    t.append("1. **夏普 2~5 完全不可信**。因为 IV 用的是**拟合曲面**的价格，不是真实可成交报价；"
             "「IV − 未来 RV」也忽略了卖跨式的路径风险（gamma/theta、跳空、保证金追缴）。"
             "**这个回测只能看方向和相对排序，不能看绝对值。**\n"
             "2. **卖期权是负偏分布**：平时小赚、极端时大亏。回测里的「最大回撤」是按逐期 P&L 累加算的，"
             "看不到「一天之内爆仓」的风险。\n"
             "3. **成本假设偏乐观**：商品期权买卖价差通常 1~3 个大点（不是波动率点），"
             "远月更宽。真实成本很可能落在 c = 1~2 之间 —— 那 5 天版就没了。\n"
             "4. **IV 系统性偏高的部分原因是流动性/散户买保险**，这类溢价随行情消失（2026 年就转负过），"
             "不能当常数收租。\n")

    # ---------------- 3 回测报告 2
    t.append("## 3. 回测报告 ②：Gamma 开关（该不该持有买期权）\n")
    t.append("### 3.1 策略定义\n")
    t.append("持有「平值跨式 + 每日 delta 对冲」，一段时间的收益 ≈ vega × (该段实际 RV − 进场 IV)。"
             "所以问题变成：**这一段该不该持有**。开关规则 = 只有「预判这段 RV 高于 IV」时才持有。\n"
             "持有单位 = **一个交易日**（夜盘 21:00 → 次日 15:00，含盘中跳空），"
             "这样比较对象才是「当天全部方差 vs 当天 IV」，而不是「一个时段 vs 30 天 IV」。\n")
    t.append("### 3.2 回测设置\n")
    t.append("| 项 | 值 |\n|---|---|\n"
             "| 样本 | 沪银 ag，2024-04-08 ~ 2025-04-07，230 个交易日 |\n"
             "| 样本外 | 后 104 天（前 120 天做上下文）|\n"
             "| 进场 IV | 商品期权链 ag 近月平值 IV（日频）|\n"
             "| 成本 | 每段固定扣 0.5 点对冲成本，另做 0.5/1/1.5/2 敏感性 |\n"
             "| 单位 | 每段 P&L（波动率点／每单位 vega）|\n")
    t.append("### 3.3 结果\n")
    tb = H[["rule", "held", "share", "per_held", "total", "hit", "sharpe"]].copy()
    tb.columns = ["规则", "持有段数", "占比%", "每段(点)", "累计(点)", "胜率%", "夏普"]
    t.append(md(tb, r=2))
    t.append("\n**三个读数**：\n"
             f"1. **方向清楚了**：一直买 gamma 每段 {h_long.per_held:+.1f} 点（胜率 {h_long.hit:.0f}%），"
             f"一直卖 gamma 每段 {h_short.per_held:+.1f} 点（胜率 {h_short.hit:.0f}%）。"
             "**这不是「模型发现」，是结构性事实：中国商品期权长期比实际波动贵。**\n"
             "2. **「做多开关」根本触发不了**：进场的 IV 平均比模型预测 RV 高 10 个点，"
             "104 天里没有一天满足「预测 RV > IV」→ 这条规则一次都没开仓。"
             "也就是说**「用波动率预测来择时买期权」在数据上不成立**。\n"
             "3. **「做空择时」有点用，但不需要模型**：只在 VRP 处于过去 60 日高位时才卖，"
             "每段收益从 6.7 点提到 13.0 点（前 25%）／9.8 点（传统信号）；"
             "但用**传统「IV − 当前 RV」分位**选时的夏普（7.9）反而高于模型（5.1）。\n")
    t.append("### 3.4 信号质量（这是最干净的一个检验）\n")
    t.append("问：**「预测的 VRP」能不能预测「事后真实的 VRP」？**\n")
    t.append("| 信号 | 皮尔逊相关 | 斯皮尔曼相关 |\n|---|---|---|\n"
             "| 模型：IV − 预测 RV | +0.21 | **+0.47** |\n"
             "| 传统：IV − 当前 RV | +0.08 | +0.26 |\n"
             "| 简单：IV − EWMA | +0.21 | **+0.51** |\n")
    t.append("模型确实比「照抄当前 RV」更能判断「期权贵不贵」（0.47 vs 0.26），"
             "但**和一条简单的 EWMA 打平（0.51）**。和前面几轮完全一致：模型 ≈ 更好的指数平滑，没有独家信息。\n")

    # ---------------- 4 回测报告 3
    t.append("## 4. 回测报告 ③：15 分钟波动率预测（沪银）\n")
    t.append("### 4.1 设置\n")
    t.append("1 分钟聚合到 15 分钟；当前 RV 与未来 RV **必须用同样根数**（各 h 根、跳过休市跳空），"
             "否则会凭空造出「做空波动很赚钱」。样本外 = 后 45%（2024-09 ~ 2025-04）。\n")
    tb = Fi[["h", "variant", "mae", "corr", "hit_dir", "z"]].copy()
    tb["h"] = tb.h.astype(int)
    tb.columns = ["未来根数", "方法", "MAE", "相关", "方向命中%", "z"]
    t.append(md(tb, r=3))
    t.append("\n**读数**：\n"
             "- 15 分钟的波动率「不黏」（当前与未来相关仅 0.26~0.40，日频是 0.8），所以空间更大："
             "模型比「照抄当前」好 **15%/21%**，比 EWMA 也好 **8~10%**，比 AR(1) 好 4~8%。\n"
             "- **日内季节性很大但别硬调**：最吵时段是最安静时段的 2.7 倍，可简单乘季节乘数反而更差（−10%）。\n"
             "- **交易层**：预测「要变吵/变安静」的方向命中 68~75%，选时贡献约 +4.5 个波动率点/次；"
             "但 1 小时级别的期权价差 + 对冲滑点比这个更贵，**只能当持仓过滤，不能当翻多空信号**。\n")

    # ---------------- 5 策略报告
    t.append("## 5. 策略报告（三个可落地的形态）\n")

    t.append("### 策略 A：商品期权「卖贵买便宜」横截面组合\n")
    t.append("| 项 | 内容 |\n|---|---|\n"
             "| 一句话 | 每周/每月把 14 个品种按「期权贵的程度」排序，卖最贵的 1/3、买最便宜的 1/3，vega 中性 |\n"
             "| 信号 | `VRP = 近月平值 IV − 过去 20 日已实现波动`（不需要模型）|\n"
             "| 仓位 | 空头 1 单位 vega、多头 1 单位 vega，按品种数均分；单品种不超过总 vega 的 25% |\n"
             "| 调仓 | **月度优先**（20 天）。周度在 1 个波动率点成本下会被吃光 |\n"
             "| 成本预算 | 每单位 vega 往返 ≤0.5 点才做，>1 点不做 |\n"
             "| 风控 | 组合级 derisk-only（预测波动高时整体降杠杆）；单一品种 IV 突然暴涨时禁止加空 |\n"
             "| 预期 | 回测年化 ~+40 个波动率点（0.5 点成本下），夏普不可信，但方向稳定 |\n"
             "| 不适用 | 市场整体 VRP 转负的时期（2026 年出现过），必须每周检查 |\n")

    t.append("### 策略 B：卖方择时（只在期权特别贵时卖）\n")
    t.append("| 项 | 内容 |\n|---|---|\n"
             "| 一句话 | 不做横截面，只在「IV − 当前 RV 处于过去 60 日高位（>75% 分位）」时卖 gamma，其余空仓 |\n"
             "| 信号 | `IV − RV20` 的滚动分位（因果）|\n"
             "| 效果 | 每段收益从 6.7 点提到 9.8~13.0 点（回测），但**开仓天数降到 25~35%** |\n"
             "| 优点 | 不用模型、不需要横截面数据、逻辑最干净 |\n"
             "| 风险 | 开仓少 → 样本短、统计弱；尾部风险更集中 |\n")

    t.append("### 策略 C：15 分钟 Gamma 持仓开关\n")
    t.append("| 项 | 内容 |\n|---|---|\n"
             "| 一句话 | 只在「预测下一段波动 > 当前波动」时持有买跨式并动态对冲，其余时间空仓 |\n"
             "| 用途 | **持仓时间过滤**（不是方向信号）|\n"
             "| 效果 | 方向命中 68~75%，选时贡献 +4.5 个波动率点/次 |\n"
             "| 前提 | 期权价差 + 对冲成本必须 < 4.5 点；1 小时级别通常做不到，**建议持有半天以上** |\n"
             "| 数据要求 | 15 分钟（或更细）行情 + 分钟级可交易的期权报价（本文没有，是最大缺口）|\n")

    t.append("### 策略 D：组合级 derisk-only（沿用上一轮结论）\n")
    t.append("| 项 | 内容 |\n|---|---|\n"
             "| 一句话 | 组合层面只在「预测波动 > k × 目标波动」时降杠杆，永不加杠杆 |\n"
             "| 参数 | k = 1.5 ~ 2.0，仓位下限 0.25，按周调 |\n"
             "| 效果 | 商品篮子夏普 1.05→1.14、回撤 −16.0%→−14.2%；纯股指多头无效 |\n")

    # ---------------- 6 使用说明
    t.append("## 6. 使用说明（怎么跑、怎么调、怎么盯）\n")
    t.append("### 6.1 回测/复现\n")
    t.append("```bat\ncd /d D:\\tf3\n"
             ".venv\\Scripts\\python.exe exp_g_cross_vrp.py     :: 横截面 VRP 组合（~12 min，预测有缓存）\n"
             ".venv\\Scripts\\python.exe exp_h_gamma_switch.py   :: Gamma 开关（~1 min）\n"
             ".venv\\Scripts\\python.exe exp_f_intraday.py       :: 15 分钟预测（~12 min，预测有缓存）\n"
             ".venv\\Scripts\\python.exe report_phase4.py        :: 出图 + 本报告 PDF\n```\n")
    t.append("### 6.2 参数含义与建议区间\n")
    t.append("| 参数 | 含义 | 建议 | 调错会怎样 |\n|---|---|---|---|\n"
             "| 调仓周期 h | 多久重排一次 | **20 天** | 5 天版被成本吃光 |\n"
             "| 成本 c | 每单位 vega 往返成本（波动率点）| 先用 1.0 做压力测试 | 用 0.25 会严重高估收益 |\n"
             "| 多空腿数 | 各取前/后 k 个品种 | 1/3 池子（约 4~5 个）| 太少 → 集中风险；太多 → 接近「全卖」 |\n"
             "| derisk 阈值 k | 预测波动高于目标的倍数才降仓 | 1.5~2.0 | <1.2 会频繁降仓、收益流失 |\n"
             "| 仓位下限 | 降仓的下限 | 0.25 | 设 0 会在极端行情空仓错过反弹 |\n")
    t.append("### 6.3 上线检查清单（照着打勾）\n")
    t.append("- [ ] 用**真实报价**重算一遍（本文用的是拟合 IV），确认每期毛收益仍 > 成本\n"
             "- [ ] 实测一次真实价差：挑 3 个品种、各 10 次开平，记录滑点（这是最关键的一步）\n"
             "- [ ] 确认保证金占用：卖跨式按交易所规则算，别用 15% 名义拍脑袋\n"
             "- [ ] 加尾部保护或硬止损（卖期权不做保护 = 早晚一次大亏）\n"
             "- [ ] 设定「VRP 转负就停手」的熔断（2026 年发生过）\n"
             "- [ ] 小资金跑 1~2 个月，对比「无脑全卖」基准，确认择时确实加分\n")
    t.append("### 6.4 每天/每周要盯的四个数\n")
    t.append("1. **组合 VRP**（IV − RV 的加权均值）：转负 → 减仓或停手。\n"
             "2. **各品种 IV 分位**：单品种 IV 处于历史 90% 以上 → 不要加空（可能还有事件溢价）。\n"
             "3. **预测 RV vs 实际 RV 的偏差**：连续高估实际波动 → 模型需要重新校准（它本来就偏低估 1 点）。\n"
             "4. **每单位 vega 的实际滑点**：> 0.5 点就要重新评估这条线是否还值得做。\n")

    # ---------------- 7 名词 + 局限
    t.append("## 7. 关键名词（本文用到的）\n")
    t.append("| 名词 | 大白话 |\n|---|---|\n"
             "| VRP | 期权隐含波动 IV 比实际波动 RV 贵出来的那部分，卖期权就是在收这个 |\n"
             "| 平值（ATM）| 行权价 ≈ 当前价格的那一档期权，最活跃 |\n"
             "| 跨式（straddle）| 同时买/卖一张平值看涨 + 一张平值看跌，赌「会不会动」不赌方向 |\n"
             "| vega | 波动率每变 1 个点，期权价格变多少；vega 中性 = 两侧重量配平 |\n"
             "| delta 对冲 | 用期货把方向风险抵掉，只留波动率敞口 |\n"
             "| gamma | 做多 gamma = 越动越赚（买期权）；做空 gamma = 越动越亏（卖期权）|\n"
             "| 波动率点 | 波动率 1 个百分点，如 20%→21% |\n"
             "| 分位（percentile）| 当前值在过去 60 天里排第几（百分位），用来判断「特别贵/特别便宜」|\n"
             "| 夏普比率 | 每承担 1 份波动换多少收益；**本文的夏普因口径问题不可当真** |\n"
             "| 样本外 | 只用模型没见过的那段数据检验 |\n")

    t.append("\n## 8. 这轮工作的局限（务必一起读）\n")
    t.append("1. **IV 是拟合值，不是报价**：所有「卖期权」的收益都被系统性高估。\n"
             "2. **15 分钟只有 1 个品种、1 年**：`D:\\duanxian\\raw\\*_15m.csv` 里另外 22 个品种每个只有约 10 天数据，不够。\n"
             "3. **没有真实的买卖价差数据**：策略能不能活，最终取决于这一项。\n"
             "4. **卖期权的尾部没有建模**：回测看不到「一天爆仓」。\n"
             "5. 模型在全部检验里都**没有战胜简单规则**（EWMA / 滚动分位），"
             "所以真要上线，优先用简单规则 + 模型只做交叉验证。\n")

    t.append("\n> 免责：以上为模型能力与策略结构的研究记录，不构成投资建议。"
             "所有回测均使用拟合隐含波动率而非真实成交价，绝对收益与夏普不可直接外推。\n")

    p = os.path.join(OUT, "phase4_报告.md")
    open(p, "w", encoding="utf-8").write("\n".join(t))
    return p


def export_pdf(md_path):
    import subprocess

    import markdown as mdlib
    body = mdlib.markdown(open(md_path, encoding="utf-8").read(),
                          extensions=["tables", "fenced_code"])
    figs = "".join(
        f'<div style="page-break-inside:avoid;margin-bottom:14px"><h3>{cap}</h3>'
        f'<img src="{f}"></div>' if os.path.exists(os.path.join(OUT, f)) else ""
        for f, cap in [("figG_vrp_scatter.png", "图 1：14 个品种的 IV vs 实际波动（点几乎都在 45° 线上方）"),
                       ("figG_curves.png", "图 2：横截面 VRP 组合的累计 P&L"),
                       ("figH_gamma.png", "图 3：Gamma 开关 —— 买 gamma 亏、卖 gamma 赚"),
                       ("figF_intraday.png", "图 4：15 分钟波动率预测精度（沪银）")])
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 14mm 12mm; }}
body {{ font-family: "Microsoft YaHei", sans-serif; font-size: 10.5pt; line-height: 1.68; color:#1a202c; }}
h1 {{ font-size: 20pt; border-bottom: 3px solid #2b6cb0; padding-bottom: 8px; }}
h2 {{ font-size: 14.5pt; margin-top: 24px; color:#2b6cb0; border-left: 5px solid #2b6cb0; padding-left: 8px; }}
h3 {{ font-size: 11.5pt; margin-top: 18px; color:#2d3748; page-break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.4pt; margin: 10px 0 14px; }}
th, td {{ border: 1px solid #cbd5e0; padding: 3px 5px; vertical-align: top; }}
th {{ background: #edf2f7; text-align: center; }}
td:first-child {{ text-align: left; }}
code {{ background: #f7fafc; padding: 0 3px; font-size: 9pt; }}
blockquote {{ border-left: 4px solid #cbd5e0; margin: 10px 0; padding: 6px 12px; color:#2d3748; background:#f7fafc; }}
img {{ margin: 6px 0 14px; width: 100%; max-width: 960px; }}
</style></head><body>{body}<h2>附：关键图</h2>{figs}</body></html>"""
    html_path = os.path.join(OUT, "phase4_报告.html")
    open(html_path, "w", encoding="utf-8").write(html)
    pdf_path = os.path.join(os.path.dirname(OUT), "TimesFM3.0_波动率策略实战报告.pdf")
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if os.path.exists(edge):
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf_path}",
                        "--no-pdf-header-footer", "file:///" + html_path.replace("\\", "/")],
                       check=False, capture_output=True)
    return html_path, (pdf_path if os.path.exists(pdf_path) else None)


if __name__ == "__main__":
    ps = [fig_vrp_scatter(), fig_g_curves(), fig_h_switch(), fig_f_intraday()]
    p = report(ps)
    h, pdf = export_pdf(p)
    for q in ps:
        L.say(f"fig  -> {q}")
    L.say(f"doc  -> {p}")
    L.say(f"html -> {h}")
    L.say(f"pdf  -> {pdf}")
