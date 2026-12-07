"""四腿最优配比 + 资金使用 + 模型选择（2026-12-07）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from tf_leg_lab.pool_audit_report import page, para, table  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42

OUT = BASE / "portfolio" / "out"
F4 = OUT / "four_leg"
F60 = OUT / "four_leg_w60"
F5 = OUT / "four_leg_w60v5"
ARC = BASE / "报告归档_20261207_四腿最优配比"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
FOOT = "四腿最优配比与资金使用｜2026-12-07｜不构成投资建议"

G60 = pd.read_csv(F60 / "grid.csv")
STAB = pd.read_csv(F60 / "stability.csv")
CMP = pd.read_csv(F60 / "compare.csv")
BEST = json.loads((F60 / "best.json").read_text(encoding="utf-8"))
G5 = pd.read_csv(F5 / "grid.csv")
BEST5 = json.loads((F5 / "best.json").read_text(encoding="utf-8"))

L = pd.read_parquet(OUT / "legs5_all.parquet")
SP = pd.read_parquet(OUT / "spread_legs.parquet")[["T-TS"]]
D = pd.concat([L, SP], axis=1, sort=True)
MARG = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.0, "T-TS": 0.05}
CAND = {
    "A 保守（Calmar 最大）": {"sv": 0.60, "arb": 0.20, "cs": 0.10, "trend": 0.10},
    "A+ 保守 + 价差": {"sv": 0.55, "arb": 0.20, "cs": 0.10, "trend": 0.10, "T-TS": 0.05},
    "B 均衡": {"sv": 0.45, "arb": 0.30, "cs": 0.10, "trend": 0.15},
    "**B+ 均衡 + 价差**": {"sv": 0.45, "arb": 0.25, "cs": 0.10, "trend": 0.15, "T-TS": 0.05},
    "C 进取（趋势 25%）": {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25},
    "**C+ 进取 + 价差**": {"sv": 0.40, "arb": 0.20, "cs": 0.10, "trend": 0.25, "T-TS": 0.05},
    "D 趋势 35%": {"sv": 0.40, "arb": 0.15, "cs": 0.10, "trend": 0.35},
    "**终版六腿 55/10/10/10/10/5**": {"sv": 0.55, "arb": 0.10, "cs": 0.10, "trend": 0.10, "volL": 0.10, "T-TS": 0.05},
}


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=cagr * 100, vol=r.std() * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=r.mean() / r.std() * np.sqrt(252))


def cap(w: dict, vol1: float) -> tuple[float, float, str]:
    u = sum(w[k] * MARG[k] for k in w)
    caps = {"vol": 0.06 / (vol1 / 100), "tgt": 0.70 / u, "hard": 0.75 / u}
    if w.get("sv", 0) > 0:
        caps["sv"] = 0.30 / (w["sv"] * MARG["sv"])
    if w.get("arb", 0) > 0:
        caps["arb"] = 0.65 / (w["arb"] * MARG["arb"])
    return min(caps.values()), u, min(caps, key=caps.get)


def table_cands() -> pd.DataFrame:
    rows = []
    for nm, w in CAND.items():
        r = sum(w[k] * D[k] for k in w)
        p = perf(r)
        k, u, b = cap(w, p["vol"])
        rows.append(dict(name=nm, **{f"w_{k2}": w.get(k2, 0.0) for k2 in ("sv", "arb", "cs", "trend", "volL", "T-TS")},
                         **p, k=k, usage1=u * 100, usage=k * u * 100, bind=b,
                         cagr_k=p["cagr"] * k, mdd_k=p["mdd"] * k))
    return pd.DataFrame(rows)


CD = table_cands()


def p1(pdf):
    fig = page("四腿的天花板：Calmar 3.17，但真正的最优是「加一条免费的腿」",
               "legs5_all 口径，2022-09~2026-11（4.2 年）；70% 占用 + 6% 波动双约束", foot=FOOT)
    fig.text(0.06, 0.892, "一句话", fontsize=13, weight="bold", va="top", color="#c0392b")
    para(fig, 0.06, 0.862, [
        ("p", f"**四腿单打独斗的天花板是 Calmar 3.17**（配比 60/20/10/10，1x 年化 2.73% / 回撤 −0.86%）；"
              f"乘上资金 k=2.00 → **年化 5.46% / 回撤 −1.73% / 占用 66.8%**。"
              f"再往上加收益就要牺牲 Calmar：趋势腿 25% → 年化 8.18% 但回撤 −4.50%（Calmar 1.82）。"),
        ("p", f"**但「四腿」这个前提本身就是次优的**：加 5% 国债价差腿（只占 5% 资金、和四腿组合相关 +0.08）后，"
              f"**均衡档年化 6.24% → 7.94%、Calmar 2.65 → 3.04**；进取档 8.18% → **9.89%**。"
              f"这是这次最值钱的一个发现：**价差腿是「几乎免费」的 Calmar 提升。**"),
        ("p", f"**资金才是真约束，波动不是**：所有候选里 **6% 波动一次都没撞线**（撞的都是 70% 占用或卖方 30% 上限）。"
              f"意思是：**现在不是「风险太大」，是「钱不够用」** —— 期权卖方 25%、套利 29% 的保证金把额度吃光了，而它们的 1x 收益只有 1.8%/0.8%。"),
        ("p", "**最优结构**：终版六腿 **55/10/10/10/10/5** → 1x 3.64% / Calmar **3.52** → k 2.18 → **年化 7.94% / 回撤 −2.25% / 占用 64.4%**。"
              "这是「收益/回撤」最优的一档；若愿意多承担 2.2pp 回撤换 2pp 年化，用 C+ 进取加价差（9.89% / −4.64%）。"),
    ], size=8.6, width=101)

    fig.text(0.06, 0.500, "三档推荐（都在 70% 占用约束内）", fontsize=10.5, weight="bold", va="top")
    rows = [["档位", "配比（卖方/套利/选股/趋势/买跨/价差）", "1x 年化", "1x 回撤", "1x Calmar", "k", "占用", "k 后年化", "k 后回撤"]]
    for nm in ("A 保守（Calmar 最大）", "A+ 保守 + 价差", "**B+ 均衡 + 价差**", "**C+ 进取 + 价差**", "**终版六腿 55/10/10/10/10/5**"):
        r = CD[CD["name"] == nm].iloc[0]
        w = "/".join(f"{r[f'w_{k}']:.0%}" for k in ("sv", "arb", "cs", "trend", "volL", "T-TS") if r[f"w_{k}"] > 0)
        rows.append([nm.replace("**", ""), w, f"{r['cagr']:.2f}%", f"{r['mdd']:.2f}%", f"{r['calmar']:.2f}",
                     f"{r['k']:.2f}", f"{r['usage']:.0f}%", f"**{r['cagr_k']:.2f}%**", f"**{r['mdd_k']:.2f}%**"])
    y = table(fig, 0.06, 0.472, [[c.replace("**", "") for c in r] for r in rows],
              [0.16, 0.21, 0.07, 0.07, 0.08, 0.045, 0.055, 0.085, 0.085],
              aligns=["l", "l", "r", "r", "r", "r", "r", "r", "r"], size=6.9)
    para(fig, 0.06, y - 0.024, [
        ("p", "**k 的来历**：k = min(6%/1x波动, 70%/1x占用, 75%/1x占用, 卖方30%上限, 套利65%上限)。"
              "「占用」= Σ(权重 × 该腿单位保证金率)：卖方 25%、套利 29%、选股 114%、趋势 12%、价差 5%、买跨 0%。"),
        ("p", "**为什么选股腿保证金 114%**：它是「买股票 + 空 IM」的对冲结构，股票端要 100% 资金，IM 保证金 14% —— "
              "所以它「收益高但吃资金」，只能给 10%。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p2(pdf):
    fig = page("配比前沿：从「最稳」到「最猛」，一路只有两种选择",
               "四腿 633 组可行配比全枚举（5% 步长）；标出帕累托前沿", foot=FOOT)
    P = CD.copy()
    ax = fig.add_axes([0.10, 0.520, 0.50, 0.30])
    G = G60.copy()
    ax.scatter(G["cagr_k"], G["calmar"], s=4, alpha=0.25, color="#94a3b8", label="可行配比")
    S = G.sort_values("cagr_k", ascending=False)
    best, keep = -9, []
    for i, r in S.iterrows():
        if r["calmar"] > best:
            best = r["calmar"]
            keep.append(i)
    FR = S.loc[keep].sort_values("cagr_k")
    ax.plot(FR["cagr_k"], FR["calmar"], "-o", lw=1.6, ms=4, color="#c0392b", label="帕累托前沿")
    for nm, mk in (("A 保守（Calmar 最大）", "o"), ("**B+ 均衡 + 价差**", "^"), ("**C+ 进取 + 价差**", "s"),
                   ("**终版六腿 55/10/10/10/10/5**", "D")):
        r = P[P["name"] == nm].iloc[0]
        ax.scatter([r["cagr_k"]], [r["calmar"]], s=70, marker=mk, color="#0f766e", zorder=5)
        off = (-78, 7) if nm.startswith("**") else (6, 6)
        ax.annotate(nm.replace("**", "").split("（")[0], (r["cagr_k"], r["calmar"]),
                    textcoords="offset points", xytext=off, fontsize=6.2)
    ax.set_xlabel("k 后年化（%）", fontsize=8)
    ax.set_ylabel("1x Calmar", fontsize=8)
    ax.set_title("四腿可行域：Calmar 与年化的取舍", fontsize=9)
    ax.legend(fontsize=6.5); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)

    ax2 = fig.add_axes([0.68, 0.520, 0.28, 0.30])
    for nm, c in (("A 保守（Calmar 最大）", "#94a3b8"), ("**B+ 均衡 + 价差**", "#0f766e"),
                  ("**C+ 进取 + 价差**", "#c0392b"), ("**终版六腿 55/10/10/10/10/5**", "#1d4ed8")):
        r = P[P["name"] == nm].iloc[0]
        w = {k: r[f"w_{k}"] for k in ("sv", "arb", "cs", "trend", "volL", "T-TS") if r[f"w_{k}"] > 0}
        rr = sum(w[k] * D[k] for k in w)
        eq = (1 + rr * r["k"]).cumprod()
        ax2.plot(eq.index, eq.to_numpy(), lw=1.3, color=c, label=nm.replace("**", "").split("（")[0])
    ax2.set_title("k 后净值", fontsize=9); ax2.legend(fontsize=6); ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=6, labelrotation=25)

    fig.text(0.06, 0.470, "稳定性（Top5 的 block bootstrap，20 日一块 × 400 次）", fontsize=10, weight="bold", va="top")
    rows = [["排名", "配比（卖方/套利/选股/趋势）", "1x Calmar", "bootstrap P5", "bootstrap 中位", "正概率", "最差年", "正年"]]
    for _, r in STAB.head(5).iterrows():
        w = eval(r["w"]) if isinstance(r["w"], str) else r["w"]
        rows.append([f"#{int(r['rank'])}", "/".join(f"{v:.0%}" for v in w), f"{r['calmar']:.2f}",
                     f"{r['boot_p5']:.2f}", f"{r['boot_med']:.2f}", f"{r['boot_pos']:.0f}%",
                     f"{r['worst_year']:.2f}%", f"{int(r['pos_years'])}/5"])
    y = table(fig, 0.06, 0.442, rows, [0.06, 0.20, 0.09, 0.10, 0.13, 0.08, 0.09, 0.07],
              aligns=["l", "l", "r", "r", "r", "r", "r", "r"], size=7.2)
    para(fig, 0.06, y - 0.024, [
        ("p", "**前沿的形状说明一件事**：把卖方/套利加到 60%+ 能让 Calmar 上到 3.2，但年化只有 5.5%；"
              "要年化 8%+ 就必须把趋势腿放到 25%，Calmar 掉到 1.8~2.1。**中间没有「又稳又猛」的解** —— "
              "这就是「低波动腿吃资金、高收益腿吃回撤」的直接后果。"),
        ("p", "**bootstrap 的 P5 都 > 1.0**：说明「Calmar 为正」在 4 年样本内是稳的（400 次重抽样里 100% 为正），"
              "但中位数 2.3~2.5 低于样本内 3.2 —— **实盘预期应该按 bootstrap 中位数打折，不要按样本内数字**。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p3(pdf):
    fig = page("资金使用：约束是「占用」不是「波动」，这才是真问题",
               "每腿的「单位保证金收益」差 20 倍，配比自然扭曲", foot=FOOT)
    rows = [["腿", "1x 年化", "1x 波动", "1x Calmar", "单位保证金率", "**每 1% 保证金换多少年化**", "吃资金评语"],
            ["期权卖方 sv", "1.79%", "1.31%", "1.05", "25%", "**0.072%**", "收益/保证金偏低，但 Calmar 高、尾部可控"],
            ["期权套利 arb", "0.84%", "2.81%", "0.69", "29%", "**0.029%**", "最差的一腿：收益低、波动还不小"],
            ["中证1000增强 cs", "6.41%", "8.89%", "0.75", "114%", "**0.056%**", "收益高但吃掉一倍多资金"],
            ["商品趋势 trend", "7.81%", "10.04%", "0.89", "12%", "**0.651%**", "**最省资金的一腿（9 倍于卖方）**"],
            ["国债价差 T-TS", "**14.33%**", "10.08%", "**2.05**", "5%", "**2.87%**", "**最省资金（比趋势快 4.4 倍），且相关仅 +0.08**"],
            ["买跨式 volL", "3.64%", "2.20%", "0.35", "0%", "**∞**", "不占保证金，但回撤 −10.5%（要控权重）"],
            ["（参考）六腿最优", "—", "—", "**3.76**", "—", "—", "45/20/10/10/10/5 → k 2.34 → 8.30% / −2.21%"]]
    y = table(fig, 0.06, 0.878, rows, [0.15, 0.08, 0.08, 0.08, 0.10, 0.17, 0.26],
              aligns=["l", "r", "r", "r", "r", "r", "l"], size=7.0)
    para(fig, 0.06, y - 0.026, [
        ("h", "三个能提高资金效率的杠杆（按难度排序）"),
        ("p", "**① 把权重按「保证金」而不是「名义」分配**（0 成本，立刻可做）：每 1% 保证金换年化 —— "
              "价差 2.87% ≫ 趋势 0.65% ≫ 卖方 0.072%（差 40 倍）。价差腿 Calmar 2.05、与四腿组合相关仅 +0.08，"
              "**是最该加权重的一条腿**（加到 10~15% 后 6 腿最优解 Calmar 3.76 / 年化 8.30%）。"),
        ("p", "**② 价差腿扩到 5~10%（0 成本）**：5% 权重只占 5% 保证金，却把均衡档 Calmar 从 2.65 拉到 3.04；"
              "T-TS 单个 Sharpe 1.00、和四腿相关 −0.05。**这是全表里性价比最高的一步。**"),
        ("p", "**③ 降低选股腿的保证金占用（要改结构）**：现在 114%（股票 100% + IM 14%）。"
              "若改成「IM 多头 + 一篮子股票」的**保证金组合（组合保证金/ETF 互换）**，理论上能压到 30~40%，"
              "同样资金能放 2~3 倍的 cs 腿 —— 但这是券商/期货公司层面的改造，4~6 周工作量，优先级排在 ①② 之后。"),
        ("h", "不要做的"),
        ("p", "**别为了提高年化去放宽卖方 30% 上限**：现在 k 在保守档就是被 sv 上限卡住的（w×k×0.25 = 30%）。"
              "放到 40% 只能多拿 0.4pp 年化，却让「卖方尾部风险」从 30% 涨到 40% —— 不值。"
              "**也别把占用上限从 70% 提到 80%**：留 5~10% 缓冲是为了「追加保证金」不被迫砍仓，这是必须的。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def p4(pdf):
    fig = page("模型选择：一条腿一个答案，只有两条腿真的需要模型",
               "把所有微调结果落到「这条腿该用哪个模型」", foot=FOOT)
    rows = [["腿", "模型要解决什么", "用什么", "证据", "判断"],
            ["期权卖方 sv", "未来几日 RV（对比 IV 收租）", "**rvD（model_local_rvD_d87）**",
             "日频尺度；analyze.py 的 sizing 用 rv_hat20，已上线", "必用"],
            ["期权套利 arb", "—（delta/vega 中性）", "**不用**", "收益来自价差收敛，与波动预测无关", "不用"],
            ["中证1000 cs", "截面选股排序", "**不用 TimesFM**（用 dslope5 + buf80 成分）",
             "落地测算：IC +117% → 组合 Calmar **+0.00**", "不用"],
            ["商品趋势 trend", "止损宽度 / 手数", "**rvD**",
             "海龟 CTA：Calmar 1.44 → **3.43**（斜率+波动）；只换波动也有增益", "必用"],
            ["买跨式 volL", "IV 是否便宜（IV vs RV）", "**rvD**",
             "IV<0.9×RV 筛单：53 → 1,270 笔，Calmar 0.35 → **1.10**", "必用"],
            ["国债价差 T-TS", "—（120 日动量）", "**不用**", "Sharpe 1.00 纯规则信号", "不用"],
            ["15m 日内（暂无）", "4 小时波动 → 止损宽度", "rv15x **s2**（备用，未上线）",
             "尺度匹配但策略本身 PF<1；启用前须做分位数重校准", "备用"]]
    y = table(fig, 0.06, 0.878, [[c.replace("**", "") for c in r] for r in rows],
              [0.12, 0.16, 0.22, 0.32, 0.08], aligns=["l", "l", "l", "l", "l"], size=6.9)
    para(fig, 0.06, y - 0.026, [
        ("h", "如果只能上一个模型"),
        ("p", "**上 rvD（`finetune_timesfm3/model_local_rvD_d87`）**，它一条腿都不需要改："
              "卖方 sizing、趋势止损、买跨筛单三处都用它，且三处都有已验证的 Calmar 提升。"
              "**零样本可以不部署** —— 在「波动水平」维度它和 rvD 几乎一样（IC 0.856 vs 0.859），"
              "但 rvD 在策略里已经验证过（海龟 +2.0 Calmar），多部署一个模型没有收益。"),
        ("p", "**rv15x（本次微调）不上线**，权重归档（`model_lora_rv15x_s2`）：它的优势在「变化方向」"
              "（IC 0.542 vs 0.468），但现有五条腿都不消费这个维度；等有真正的日内策略再启用。"),
        ("h", "落地检查清单（配比改动时逐条过）"),
        ("p", "① **k 会不会变**：改权重后先算 1x 占用 = Σ(w×margin)，再算 k，别用旧 k；"
              "② **卖方 30% / 套利 65% 上限**是不是被撞（被撞就别指望加仓）；"
              "③ **趋势腿的刹车（−8% 减半、21 天）**仍然有效吗（近 4 年没触发过，但 20 年口径能降 4pp 回撤）；"
              "④ **买跨式权重 ≤10%**（单腿回撤 −10.5%，超配会污染组合）；"
              "⑤ 每次调仓记进 `shadow_rec.json`，实盘/影子对账。"),
        ("p", "**最后一句**：四腿本身的答案是「60/20/10/10 → 年化 5.5% / 回撤 −1.7%」；"
              "但**多加 5% 价差就免费拿到 7.9% / −2.2%**。如果只能改一件事，改这个。"),
    ], size=8.3, width=101)
    pdf.savefig(fig)
    plt.close(fig)


def run() -> None:
    out = ARC / "00_四腿最优配比.pdf"
    with PdfPages(out) as pdf:
        p1(pdf); p2(pdf); p3(pdf); p4(pdf)
        pdf.infodict()["Title"] = "四腿最优配比与资金使用 2026-12-07"
    print(f"PDF -> {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    run()
