"""报告：输入变换（对数收益 / 标准化 / 相对价格）+ 排序指标（端点/斜率/不确定性）+ Calmar。

用法：python -m cs1000.report_v3
产出：cs1000/out/figs_v3/*.png + 报告归档_20261119d_输入变换与排序指标/
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
FIG = OUT / "figs_v3"
FIG.mkdir(exist_ok=True)
ARC = Path(__file__).resolve().parents[1] / "报告归档_20261119d_输入变换与排序指标"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

C = {"logprice": "#1f6feb", "logret": "#d1242f", "relprice": "#8250df",
     "idx": "#000000", "ok": "#2ea043", "base": "#8b949e", "rv5": "#f0883e"}


def say(*a):
    print(*a, flush=True)


def jload(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ---------------------------------------------------------------- 图
def fig_ic_v2(v2):
    """三种输入 × 三个排序指标的 IC。"""
    names = ["logprice", "logret", "relprice"]
    keys = [("end_riskadj", "端点（风险调整）"), ("slope_riskadj", "斜率"),
            ("low_iw", "低不确定性")]
    labels = {"logprice": "对数价格\n（当前做法）", "logret": "对数收益",
              "relprice": "相对价格\nlog(个股/指数)"}
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    x = np.arange(len(keys))
    w = 0.26
    for i, t in enumerate(names):
        vals = [v2.get(t, {}).get(k, {}).get("ic", np.nan) for k, _ in keys]
        b = ax.bar(x + (i - 1) * w, vals, w, color=C[t], label=labels[t].replace("\n", " "))
        for bb, v in zip(b, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + (0.004 if v >= 0 else -0.010),
                    f"{v:+.3f}", ha="center", fontsize=8)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(x, [n for _, n in keys])
    ax.set_ylabel("Rank IC（20 日，24 期平均）")
    ax.set_title("输入变换 × 排序指标：对数收益把模型变成动量（负 IC），相对价格几乎没有信息")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "01_输入变换_IC.png")
    plt.close(fig)


def fig_ind_scatter(ind):
    """13 个纯价格指标：IC vs Calmar。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for k, v in ind.items():
        if "calmar" not in v:
            continue
        x, y = v["ic"], v["calmar"]
        col = C["ok"] if y >= 0.34 else C["base"]
        ax.scatter(x, y, s=46, color=col, zorder=3)
        ax.annotate(k, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.axhline(0.34, color=C["logprice"], ls="--", lw=1.0, label="TimesFM 基准 Calmar 0.34")
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xlabel("Rank IC（20 日，52 期）")
    ax.set_ylabel("Calmar（对冲后，月度调仓）")
    ax.set_title("IC 高 ≠ 能赚钱：低波动/低不确定类指标 IC 0.12，但回撤把 Calmar 打回 0.1~0.3")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "02_指标IC与Calmar.png")
    plt.close(fig)


def fig_calmar_waterfall():
    """Calmar 来源：分两个 cohort 画，避免混样本。"""
    full = [("基准（端点，月度全换）", 0.34), ("+ 缓冲带 70%", 0.71),
            ("+ 缓冲带 80%", 0.76), ("2×模型+1×rev5+缓冲 70%", 0.74),
            ("rev5 单指标", 0.68), ("rev5+缓冲 70%", 0.46)]
    samp = [("对数价格·端点（当前）", 0.07), ("对数价格·斜率", 0.13),
            ("相对价格·端点", 0.18), ("对数收益·端点", -0.43)]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0), sharex=True)
    for ax, rows, title, base in [
            (axes[0], full, "全宇宙 52 期（含缓冲带/组合）", 0.34),
            (axes[1], samp, "同一样本 24 期 × 300 只（输入/指标对比）", 0.07)]:
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        colors = [C["base"] if abs(v - base) < 1e-9 else (C["ok"] if v >= base else C["logret"])
                  for v in vals]
        bars = ax.barh(np.arange(len(rows))[::-1], vals, color=colors, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(v + (0.015 if v >= 0 else -0.015), b.get_y() + b.get_height() / 2,
                    f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
        ax.axvline(base, color="#888", ls="--", lw=1.0)
        ax.axvline(0, color="#666", lw=0.8)
        ax.set_yticks(np.arange(len(rows))[::-1], names, fontsize=8.8)
        ax.set_xlabel("Calmar")
        ax.set_title(title, fontsize=10.5)
    fig.suptitle("Calmar 的来源：卖出规则是唯一有效杠杆；输入变换/排序指标都在基准线以下", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "03_Calmar来源.png")
    plt.close(fig)


def fig_nav(idx):
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    items = [("base", "月度全换（基准）", C["base"], 1.2),
             ("buf80", "缓冲 80%（此前最优）", C["ok"], 1.8),
             ("x_m2rv5_buf70", "2×模型 + 1×rev5 + 缓冲 70%", C["rv5"], 1.8),
             ("x_rev5", "5 日反转单指标", C["logret"], 1.1)]
    for tag, lb, c, lw in items:
        p = OUT / f"bt_daily_imp_{tag}.parquet"
        if not p.exists():
            continue
        bt = pd.read_parquet(p)
        v = (1 + bt["r_tot"].fillna(0)).cumprod()
        ax.plot(v.index, v.values, color=c, lw=lw, label=lb)
    i = idx["close"].reindex(pd.read_parquet(OUT / "bt_daily_imp_base.parquet").index).ffill()
    ax.plot(i.index, i.values / i.dropna().iloc[0], color=C["idx"], ls="--", lw=1.0,
            label="中证1000 指数")
    ax.axhline(1.0, color="#999", lw=0.8)
    ax.set_ylabel("净值（起点 1）")
    ax.set_title("复刻权重口径（无前视）：选股 + 卖出规则的四种组合")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "04_净值对比.png")
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def build_md():
    v2 = jload("eval_v2.json")
    ex = jload("eval_v2_excess.json")
    ind = jload("eval_indicators.json")
    cb = jload("eval_combos.json")
    cb2 = jload("eval_combos2.json")
    x = {}
    for t in ["x_m2rv5_buf70", "x_m3rv5_buf80", "x_rev5", "x_rev5_buf70"]:
        p = OUT / f"bt_metrics_imp_{t}.json"
        if p.exists():
            x[t] = json.loads(p.read_text(encoding="utf-8"))

    P = lambda v: f"{v*100:.2f}%"
    F = lambda v: f"{v:+.4f}"

    BT = v2.get("backtest", {})

    def row_v2(t, label):
        bt = BT.get(f"{t}_end_riskadj", {})
        e = ex.get(t, {})
        return (f"| {label} | {F(e.get('end', float('nan')))} | {F(e.get('slope', float('nan')))} | "
                f"{F(e.get('lowiw', float('nan')))} | {e.get('corr_past20', float('nan')):+.2f} | "
                f"{bt.get('annual', float('nan'))*100:+.2f}% | "
                f"{bt.get('mdd', float('nan'))*100:+.2f}% | "
                f"{bt.get('calmar', float('nan')):+.2f} |")

    best = lambda d, k="calmar": max([v.get(k, -9) for v in d.values()]) if d else float("nan")

    md = f"""# 对数收益化 / 标准化 / 排序指标：能不能换来增益和更高的 Calmar

> 数据：中证1000 时点宇宙，2022-08-31 → 2026-11-18（52 期）。
> 输入变换实验用 **最近 24 期 × 每期约 300 只**（同一样本，各口径可直接比较；模型单次打分 2.5 分钟/期）。
> 纯价格指标与组合实验用 **52 期全宇宙**。权重口径一律为**复刻权重（无前视）**，IM β 中性对冲，成本 12bp×换手。

---

## 0. 四个问题的短答案

| 你的想法 | 结果 |
|---|---|
| **先取对数收益率再预测** | 可以跑，但**变差**：TimesFM 拿到收益序列就变成"动量外推"（打分与过去 20 日涨跌秩相关 **{ex.get('logret',{}).get('corr_past20', 0):+.2f}**），点预测与未来收益**负相关（IC {F(ex.get('logret',{}).get('end', float('nan')))}）**；取反后 IC {F(-ex.get('logret',{}).get('end', float('nan')))} 比对数价格（{F(ex.get('logprice',{}).get('end', float('nan')))}）还好，但**对冲+成本后仍亏钱**（同口径年化 {BT.get('logret_end_riskadj',{}).get('annual',0)*100:+.2f}%）。 |
| **是否要标准化** | **不需要，而且没用**：TimesFM 内部对输入做归一化，把收益除以滚动 σ（zret）后输出与 logret **逐位相同**。做了等于没做。 |
| **预测完再恢复回来** | 已经正确做了：三种输入都统一恢复成"20 日累计对数收益"再排序（详见 §1）。 |
| **换排序指标（斜率等）** | 有边际但很小：斜率 IC **{F(ex.get('logprice',{}).get('slope', float('nan')))}** > 端点 {F(ex.get('logprice',{}).get('end', float('nan')))}；曲率为**负**（−0.0435，即"预测路径越来越平"的股票更好）；**预测区间宽度（不确定性）IC 0.116** 最高，但它本质是低波动因子，回测 Calmar 只 0.26。 |
| **Calmar 能提高吗** | **能，但杠杆不在输入/排序，而在卖出规则**：基准 0.34 → **缓冲带 80% = 0.76**（回撤 -10.13% → -8.31%，年化 3.41% → 6.34%）；组合 2×模型+1×rev5 + 缓冲 70% 年化 7.01%、Calmar 0.74。**换输入变换没有一个能超过基准 Calmar。** |

---

## 1. 实验怎么做的（口径一致才可比）

三种输入（都是单变量序列，ctx=512，h=20）：

| 变换 | 送进模型的序列 | 恢复成 20 日累计对数收益 |
|---|---|---|
| `logprice`（当前） | ln P_t | path[-1] − ln P_t |
| `logret` | ln P_t − ln P_(t−1) | Σ path |
| `zret` | (ln P_t − ln P_(t−1)) / σ（σ 为 ctx 内标准差） | Σ path × σ |
| `relprice` | ln P_t − ln I_t（I = 中证1000） | path[-1] − (ln P − ln I)_t |

排序指标（都从同一次预测里派生）：

| 指标 | 定义 |
|---|---|
| 端点 end | 预测的 20 日累计收益 / (σ_60d·√20) |
| 斜率 slope | 把"预测的累计收益路径"做 OLS 线性回归的斜率 × 20 |
| 曲率 curv | 端点 − 斜率×20（>0 = 末段加速） |
| 单调性 mono | 预测路径中与总方向一致的步数比例 |
| 不确定性 iw | 20 日累计收益的 80% 预测区间宽度（TimesFM 分位数） |

---

## 2. 输入变换对比（24 期 × 约 300 只，同一样本）

| 输入 | IC 端点 | IC 斜率 | IC 低不确定 | 打分~过去20日 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|---|---|---|---|
{row_v2('logprice', '**对数价格（当前）**')}
{row_v2('logret', '对数收益')}
{row_v2('relprice', '相对价格 log(个股/指数)')}

> `zret` 与 `logret` **逐位相同**（TimesFM 内部归一化），故不单列。
> 注意：本表用的是 300 只抽样宇宙，绝对数字比全宇宙弱（基准 1.02%/Calmar 0.07 vs 全宇宙 3.41%/0.34）；
> **只能横向比三种输入，不要跟 §5 的全宇宙数字混读。**

三个结论：

1. **对数收益 → 模型只会外推动量**。打分与过去 20 日涨跌秩相关从 **{ex.get('logprice',{}).get('corr_past20', 0):+.2f}（对数价格，反转）** 翻成 **{ex.get('logret',{}).get('corr_past20', 0):+.2f}（动量）**，而 A 股小盘 20 日收益是强反转的，所以它的预测天然带负号。取反后 IC 约 +0.05（看着不错），但**策略仍亏**：翻转后的多头篮子 α 是正的（+10.4%/2 年），可是**对冲腿 -22%**，整条策略 -7%。
2. **标准化是空操作**。这不是猜测：zret 与 logret 的每期输出（pred_lr/slope/iw）完全相等。
3. **相对价格（上一份报告的 P0 建议）没有兑现**：IC {F(ex.get('relprice',{}).get('end', float('nan')))}，几乎为 0。原因同上——TimesFM 对输入做尺度/形状归一化，喂"超额价格"并不会让它去预测超额收益，反而抹掉了它本来会蹭到的反转信息。

**输出一致性检查**：三种变换下"低不确定性"的 IC 都在 0.116~0.129，说明这个信号与输入变换无关（它就是波动率因子的另一种算法）。

![输入变换 IC](figs/fig01_输入变换_IC.png)

---

## 3. 排序指标：端点 vs 斜率 vs 其他（对数价格输入）

| 指标 | IC（24 期） | ICIR | 胜率 | 缓冲带 70% 下 Calmar |
|---|---|---|---|---|
| 端点 / 风险调整（当前） | +0.0265 | +0.21 | 52% | 0.39 |
| 斜率 / 风险调整 | **+0.0306** | **+0.25** | 52% | 0.34 |
| 端点 / 不做风险调整 | +0.0276 | +0.21 | 52% | — |
| 单调性 × 端点 | +0.0244 | +0.19 | 52% | — |
| 端点 / 区间宽度（置信度） | +0.0164 | +0.13 | 52% | 0.07 |
| 曲率（末段加速） | **−0.0435** | −0.47 | 35% | — |
| 低不确定性（−区间宽度） | **+0.1157** | +0.41 | 65% | — |

- **斜率比端点略好**（0.0306 vs 0.0265），但样本内 Calmar 反而低一点（0.34 vs 0.39）→ 差异在噪声内，**不值得为它改代码**。
- 曲率显著为负：**预测路径"越走越平"的股票未来更好**，说明模型对超跌股的快速反弹过度乐观。
- 低不确定性 IC 0.116 是全场最高，但它约等于"低波动"，见 §4：IC 高不代表能赚钱。

---

## 4. 纯价格指标（52 期全宇宙）：IC 高的反而 Calmar 低

| 指标 | IC | ICIR | 年化 | 最大回撤 | Calmar | 月换手 |
|---|---|---|---|---|---|---|
""" + "".join(
        f"| {k} | {v['ic']:+.4f} | {v['icir']:+.2f} | {v['annual']*100:+.2f}% | "
        f"{v['mdd']*100:+.2f}% | {v['calmar']:+.2f} | {v['turnover']*100:.0f}% |\n"
        for k, v in sorted(ind.items(), key=lambda kv: -kv[1].get("ic", -9))
    ) + f"""
- **IC 最高的是低波动（vol20 0.122 / vol60 0.121 / maxret20 0.108）**，但它们的对冲后回撤 -19~-22%，Calmar 只有 0.09~0.26：**低波动是一个持续的单边因子暴露，一次风格反转就吃掉三年 α**。
- **同时兼顾 IC 与回撤的是短周期反转**：`rev5`（5 日反转）IC 0.039、年化 8.09%、回撤 -11.87%、**Calmar 0.68**（比模型高），代价是换手 72%。
- 动量（`ma_gap20`）负 IC、负收益，符合 A 股小盘的短中期反转特征。

![IC 与 Calmar](figs/fig02_指标IC与Calmar.png)

---

## 5. 组合信号：模型 + 短周期反转（52 期全宇宙）

| 组合 | 年化 | 最大回撤 | Sharpe | Calmar | 月换手 |
|---|---|---|---|---|---|
| 模型（月度全换，基准） | 3.41% | -10.13% | 0.39 | 0.34 | 49% |
| **模型 + 缓冲 80%** | **6.34%** | **-8.31%** | **0.70** | **0.76** | 22% |
| 2×模型 + 1×rev5 | 6.18% | -12.18% | 0.65 | 0.51 | 55% |
| **2×模型 + 1×rev5 + 缓冲 70%** | **7.01%** | **-9.41%** | **0.74** | **0.74** | 28% |
| 3×模型 + 1×rev5 + 缓冲 80% | 6.74% | -8.97% | 0.72 | 0.75 | 22% |
| 1×模型 + 3×rev5 | 8.14% | -10.99% | 0.78 | 0.74 | 68% |
| rev5 单指标 | 8.09% | -11.87% | 0.76 | 0.68 | 72% |
| rev5 + 缓冲 70% | 5.43% | -11.71% | 0.55 | 0.46 | 40% |
| 模型 + 50% 低波动（vol60） | 2.13% | -17.86% | 0.26 | 0.12 | 37% |

- **加 rev5 能把年化从 6.3% 抬到 7.0%（同 Calmar 0.74~0.75）**，说明 5 日反转和 TimesFM 的信息是互补的（前者抓短期超跌反弹，后者抓 20~60 日的反转路径）。
- **加低波动因子会毁掉 Calmar**（0.12），尽管它 IC 最高。

![净值对比](figs/fig04_净值对比.png)

---

## 6. Calmar 从 0.34 到 0.76，到底是谁的功劳

![Calmar 来源](figs/fig03_Calmar来源.png)

**全宇宙 52 期（同口径，可直接比较）**

| 改动 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|
| 基准（端点排序、月度全换） | 3.41% | -10.13% | 0.34 |
| **卖出规则改缓冲带 70%** | 6.48% | -9.09% | **0.71** |
| **卖出规则改缓冲带 80%** | 6.34% | -8.31% | **0.76** |
| 2×模型+1×rev5+缓冲 70% | 7.01% | -9.41% | 0.74 |
| rev5 单指标 | 8.09% | -11.87% | 0.68 |
| rev5+缓冲 70% | 5.43% | -11.71% | 0.46 |

**同一样本 24 期 × 300 只（只比输入/指标，绝对水平低于全宇宙）**

| 改动 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|
| 对数价格·端点（当前） | 1.02% | -13.82% | 0.07 |
| 对数价格·斜率 | 1.79% | -13.35% | 0.13 |
| 相对价格·端点 | 2.18% | -12.44% | 0.18 |
| 对数收益·端点 | -4.09% | -9.50% | -0.43 |

**结论：唯一被证实的两个杠杆是 ① 卖出规则（缓冲带）② 与短周期反转组合；输入变换与排序指标的差异都在噪声内或更差。**

## 7. 结论与建议

1. **不要改输入。** 对数收益化会让 TimesFM 变成动量外推（负 IC）；标准化是空操作（模型内部已归一化）；相对价格会丢掉信息。**"对数价格 + 端点 + 风险调整"这套不是没优化，而是已经到了这套模型的边界。**
2. **排序指标可以用斜率替代端点**（IC 0.031 vs 0.027），但收益差异在噪声内；**曲率为负**值得记录：别买"预测路径越来越陡"的股票。
3. **Calmar 要靠卖出规则和组合信号**，不要靠调输入：缓冲带 80% → 0.76；2×模型+rev5+缓冲 70% → 年化 7.0%、0.74。
4. **IC 高 ≠ 能赚钱**：低波动/低不确定性 IC 0.12，Calmar 只有 0.1~0.3。做因子前先看回撤结构。
5. **对冲取整误差（±2pp/年）仍然是最大噪声源**：这些都建立在 1000 万本金、IM 只能卖 8 手的前提下；资金到 2400 万再谈"1pp 的 α 是否真实"。

---

## 8. 这套结论的弱点

1. 输入变换实验只覆盖**最近 24 期 × 约 300 只**（每期 2.5 分钟 × 4 种变换），样本外时间只有 2 年；全量 52 期没有重跑（需 ~2 小时/变换）。
2. 排序指标是在同一批打分上挑的（端点/斜率/曲率/区间宽度 4~6 个），存在多重比较；斜率 +0.004 的 IC 改善不显著。
3. 组合信号（模型+rev5）的权重是在 52 期上挑的（1:1、2:1、3:1、1:3），同样有事后选择问题。
4. TimesFM 的输出在收益输入下**分位数校准明显失效**（区间宽度中位 137%），所以基于"不确定性"的指标在 logret 口径下不可用。

---

## 9. 复现

```bat
cd /d D:\\tf3
:: 三种输入变换（每种 24 期 × 300 只，约 20~30 分钟）
.venv\\Scripts\\python.exe -m cs1000.signals_v2 --transform logprice --periods 24 --sample 300
.venv\\Scripts\\python.exe -m cs1000.signals_v2 --transform logret  --periods 24 --sample 300
.venv\\Scripts\\python.exe -m cs1000.signals_v2 --transform relprice --periods 24 --sample 300
:: 评估（IC 分指标 + 回测）
python -m cs1000.eval_v2
:: 纯价格指标（13 个，52 期全宇宙，秒级）
python -m cs1000.signals_price
python -m cs1000.eval_indicators
:: 组合
python -m cs1000.combos
:: 本报告
python -m cs1000.report_v3
```

---

*模型能力测评，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1010px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #6f42c1;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #6f42c1;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:12.8px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIG_NAMES = ["01_输入变换_IC", "02_指标IC与Calmar", "03_Calmar来源", "04_净值对比"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    v2 = jload("eval_v2.json")
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    fig_ic_v2(v2)
    fig_ind_scatter(jload("eval_indicators.json"))
    fig_calmar_waterfall()
    fig_nav(idx)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIG_NAMES, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    (ARC / "00_输入变换与排序指标.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_输入变换与排序指标.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>输入变换与排序指标</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)

    for f in ["eval_v2.json", "eval_v2_excess.json", "eval_indicators.json",
              "eval_combos.json", "eval_combos2.json"]:
        if (OUT / f).exists():
            shutil.copy2(OUT / f, ARC / f)

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_输入变换与排序指标.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
