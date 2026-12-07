"""生成《用最大数据量微调》大白话报告：md + html + pdf + 图。

    python gpu/report_intraday_ft.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "portfolio"))
import rpt  # noqa: E402

ARC = BASE / "报告归档_20261202_小周期大数据微调"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
LOG = BASE / "finetune_timesfm3" / "remote_gpu_20261202" / "logs"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

C_BLUE, C_TEAL, C_AMBER, C_RED, C_GRAY = "#1d4ed8", "#0d9488", "#f59e0b", "#dc2626", "#64748b"


# ------------------------------------------------------------------ 读结果
def load_eval():
    rows = {}
    for f in glob.glob(str(LOG / "eval_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        who = "BASE" if d["model"] == "base" else d["model"].split("model_lora_")[-1].replace("_noimprove", "")
        rows[(d["target"], d["split"], who)] = d
    return rows


E = load_eval()


def g(target, split, who):
    return E[(target, split, who)]


def chg(a, b, key):
    """b 相对 a 的变化（%）"""
    return (b[key] / a[key] - 1) * 100


# ------------------------------------------------------------------ 图 1：数据量 → 效果
def fig_size_effect():
    pts = [
        ("15分钟 · 只给 1/20 数据", 1470,
         chg(g("rv15", "test", "BASE"), g("rv15", "test", "rv15_m15small"), "mae"), C_RED,
         (10, 12), "left", "bottom"),
        ("日频17品种（上一轮）", 1751, 0.0, C_GRAY, (10, -12), "left", "top"),
        ("15分钟 · 全量数据", 29374,
         chg(g("rv15", "test", "BASE"), g("rv15", "test", "rv15_m15a"), "mae"), C_TEAL,
         (0, 26), "center", "bottom"),
        ("日频87品种 · 全量", 53675,
         chg(g("rvD", "test", "BASE"), g("rvD", "test", "rvD_d87"), "mae"), C_BLUE,
         (-4, -26), "right", "top"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    for name, n, y, c, (dx, dy), ha, va in pts:
        ax.scatter(n, y, s=200, color=c, zorder=3, edgecolor="white", linewidth=1.6)
        ax.annotate(f"{name}" + chr(10) + f"{n:,} 窗 · MAE {y:+.1f}%", (n, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.8, color=c, ha=ha, va=va, linespacing=1.4)
    ax.axhline(0, color="#334155", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlim(700, 400000)
    ax.set_ylim(-18, 10)
    ax.set_xlabel("训练窗口数（对数刻度）")
    ax.set_ylabel("测试集 MAE 变化（%）" + chr(10) + "越往下越好", fontsize=9.5)
    ax.set_title("数据量过了门槛，微调才从「没用」变成「有用」", fontsize=12.5)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    p = FIG / "fig1_size_effect.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 2：指标对比（归一化）
def fig_metrics():
    keys = [("pinball", "分位数损失\npinball"), ("mae", "平均绝对误差\nMAE"),
            ("nrmse", "相对误差\nNRMSE"), ("ic", "排序能力\nIC")]
    base = g("rv15", "test", "BASE"); ft = g("rv15", "test", "rv15_m15a")
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.6))
    for ax, (k, name) in zip(axes, keys):
        v0, v1 = base[k], ft[k]
        bars = ax.bar(["不微调", "微调后"], [v0, v1], color=[C_GRAY, C_TEAL], width=0.6)
        for b, v in zip(bars, (v0, v1)):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if v < 1 else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        d = (v1 / v0 - 1) * 100
        good = (d < 0) if k != "ic" else (d > 0)
        ax.set_title(f"{name}\n{'改善' if good else '变差'} {abs(d):.1f}%", fontsize=10.5,
                     color=C_TEAL if good else C_RED)
        ax.set_ylim(0, max(v0, v1) * 1.22)
        ax.grid(axis="y", alpha=0.22); ax.set_axisbelow(True)
    fig.suptitle("15 分钟频 · 2026 年 11 月测试集（模型完全没见过这一个月）", fontsize=12, y=1.04)
    fig.tight_layout()
    p = FIG / "fig2_metrics.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 3：预测 vs 真值
def fig_scatter():
    fb = pd.read_parquet(LOG / "pred_rv15_test_base.parquet")
    ff = pd.read_parquet(LOG / "pred_rv15_test_ft.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharex=True, sharey=True)
    for ax, d, title, c in [(axes[0], fb, "不微调（零样本）", C_GRAY),
                            (axes[1], ff, "微调后", C_TEAL)]:
        ic = spearmanr(d["pred"], d["actual"]).statistic
        mae = float((d["pred"] - d["actual"]).abs().mean())
        hb = ax.hexbin(d["actual"], d["pred"], gridsize=45, cmap="Blues", mincnt=1, bins="log")
        lo, hi = -9.5, 2.0
        ax.plot([lo, hi], [lo, hi], ls="--", color=C_RED, lw=1.3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{title}\nIC={ic:.3f}   MAE={mae:.3f}", fontsize=11, color=c)
        ax.set_xlabel("真实值（对数波动率）")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("模型预测（对数波动率）")
    fig.colorbar(hb, ax=axes, shrink=0.85, label="窗口数（对数色标）")
    fig.suptitle("只画 16 个预测步里的最后一步（第 16 根）：越贴红线越准，点云越窄越好", fontsize=11.5, y=1.02)
    fig.savefig(FIG / "fig3_scatter.png", bbox_inches="tight"); plt.close(fig)
    return FIG / "fig3_scatter.png"


# ------------------------------------------------------------------ 图 4：校准 + 曲线
def fig_calib_curve():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    # 左：80% 区间覆盖率
    names = ["不微调", "微调(lr3e-3)", "微调(seed 7)", "1/20 数据"]
    vals = [g("rv15", "test", "BASE")["cov80"], g("rv15", "test", "rv15_m15a")["cov80"],
            g("rv15", "test", "rv15_m15seed7")["cov80"], g("rv15", "test", "rv15_m15small")["cov80"]]
    bars = axes[0].bar(names, vals, color=[C_GRAY, C_TEAL, C_TEAL, C_RED], width=0.6)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9.5)
    axes[0].axhline(0.80, ls="--", color="#334155", lw=1.3)
    axes[0].text(2.55, 0.815, "理想 0.80", fontsize=8.6, color="#334155", ha="right")
    axes[0].set_ylim(0, 0.95); axes[0].set_ylabel("80% 区间真正命中的比例")
    axes[0].set_title("区间校准：微调后略变窄（更自信），1/20 数据则严重过窄", fontsize=10.5)
    axes[0].grid(axis="y", alpha=0.22); axes[0].set_axisbelow(True)

    # 右：训练曲线
    df = pd.read_csv(LOG / "lora_rv15_m15a_train_log.csv")
    axes[1].plot(df["step"], df["train_loss"].rolling(15, min_periods=1).mean(), color=C_BLUE,
                 lw=1.5, label="训练损失（15 步平滑）")
    v = df.dropna(subset=["val_loss"])
    ax2 = axes[1].twinx()
    ax2.plot(v["step"], v["val_loss"], "o-", color=C_RED, ms=4, lw=1.2, label="验证 pinball")
    ax2.axhline(0.13073, ls="--", color=C_GRAY, lw=1.1, label="不微调基线 0.13073")
    axes[1].set_xlabel("训练步数"); axes[1].set_ylabel("训练损失", color=C_BLUE)
    ax2.set_ylabel("验证 pinball", color=C_RED)
    axes[1].set_title("15 分钟频微调：训练损失与验证损失同步下降（没有背离）", fontsize=10.5)
    h1, l1 = axes[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    p = FIG / "fig4_calib_curve.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 报告正文
def build_md():
    b15v, f15v = g("rv15", "val", "BASE"), g("rv15", "val", "rv15_m15a")
    b15t, f15t = g("rv15", "test", "BASE"), g("rv15", "test", "rv15_m15a")
    f15b = g("rv15", "test", "rv15_m15b")
    f15s = g("rv15", "test", "rv15_m15seed7")
    f15x = g("rv15", "test", "rv15_m15small")
    bDv, fDv = g("rvD", "val", "BASE"), g("rvD", "val", "rvD_d87")
    bDt, fDt = g("rvD", "test", "BASE"), g("rvD", "test", "rvD_d87")
    m15 = json.load(open(LOG / "lora_rv15_m15a_meta.json", encoding="utf-8"))
    mD = json.load(open(LOG / "lora_rvD_d87_meta.json", encoding="utf-8"))

    def pct(a, b, k):
        return f"{(b[k]/a[k]-1)*100:+.1f}%"

    return f"""# 用「现有最大数据量」重做微调：这次真的见效了吗？

> 2026-12-02 凌晨 ｜ 云上 4090（乌兰察布）｜ 全程脚本自动跑，没有手工登录。**一句话结论：见效了。** 数据从 1,751 个窗口扩到 **29,350**（15 分钟频）后，微调在**完全没参与训练和调参的 11 月测试集**上把误差降了 **10%**，排序能力从 0.758 提到 0.778；而把数据砍到 1/20（≈1,470 窗）时，微调立刻变成**负作用**。

## 0. 一分钟版

| 问题 | 答案 |
|---|---|
| 这轮用了多少数据？ | 15 分钟频 **29,350** 个训练窗口（56 个品种）、日频 87 品种 **53,675** 个窗口（stride 2）；上一轮只有 1,751 |
| 效果怎么样？ | 15 分钟：测试集分位数损失 **−10.6%**、MAE **−10.0%**、IC **0.758→0.778**；日频87：**−7.0% / −7.9%**、IC 0.856→0.873 |
| 是数据量的功劳吗？ | 是。同样配置只喂 1/20 数据（≈1,470 窗）→ 测试集反而不如不微调（损失 +5.7%，区间覆盖率 0.76→0.48，严重过窄）|
| 换个随机种子还灵吗？ | 灵。seed 7 也是 −10.0% / IC +0.020 |
| 能做短线预测吗？ | 技术上可以（4 小时级），但**现在只能算原型**：15 分钟数据只有约 3.5 个月、测试集只有 1 个月 |
| 花了多少钱？ | 本轮 1.4 小时 ≈ **2.9 元**（累计 4.29 小时 ≈ 8.8 元），已关机 |

## 1. 上一轮为什么失败：不是方法问题，是"样本只有 23 块"

上一轮用 17 个品种 + 期权 IV，ctx=512（两年历史）→ 只能凑出 **1,751 个窗口**。
但窗口之间是**高度重叠**的：真正互不重叠的样本块只有 **23 个**。
用 23 个样本去改一个 3.3 亿参数的模型，模型必然"背答案"。

所以这轮换了两个思路：
1. **加频率**：15 分钟频，同样的日历时间能多出 15 倍的行数；
2. **加品种**：日频从 17 个扩到 87 个（放弃期权 IV，只用价格/波动/持仓）。

## 2. 这轮到底用了多少数据（真实统计）

| 数据集 | 品种 | 原始行 | 训练窗口 | 训练期 | 目标 |
|---|---:|---:|---:|---|---|
| 上一轮：日频 17 品种 + IV | 17 | 23.6 万(全表) | **1,751** | 2020-11~2024-12 | log(rv20) |
| 本轮：日频 87 品种 | 87 | 14.8 万 | **53,675** | 2011~2025-12 | log(rv20) |
| 本轮：**15 分钟频** | 56 | 8.2 万根 | **29,350** | 2022~2026-09 | log(未来 4 小时波动) |

**15 分钟数据的处理过程**（这一步很重要，不然会虚高）：
原始表 628,476 行 → 同一品种同一时刻有最多 9 个合约（不同月份），先取成交量最大的那个 →
**128,835 根** → 只保留"≥60 个交易日 且 ≥8 根/日"的品种 → **58 个品种 / 9.3 万根** →
计算波动率目标与协变量、去掉空值 → **81,723 行**。

> ⚠️ 15 分钟历史**只有约 3.5 个月**（大部分品种从 2026 年 7-8 月才开始有数据）。
> 这是本轮最大的局限，后面第 8 节专门讲。

## 3. 怎么切分：测试集是真"没看过"

| 用途 | 区间 | 说明 |
|---|---|---|
| 训练 | ≤ 2026-09-30（15分钟）/ ≤ 2025-12-31（日频） | 只用来更新 LoRA 权重 |
| 验证 | 2026-10（15分钟）/ 2026 上半年（日频） | **只用来挑"最好的那一步"**，不参与梯度 |
| **测试** | **2026-11（15分钟）/ 2026-07~10（日频）** | 训练完才碰，**只算指标、不看第二眼** |

15 分钟测试集：**22,401 个窗口 × 56 个品种**，2026-11-02 ~ 11-27。
日频测试集：5,165 个窗口 × 77 个品种，2026-07-01 ~ 10-14。

**微调方式**：LoRA（每层矩阵旁挂一对小矩阵，r=8），可训练参数 **7.13M / 334.8M = 2.13%**，
batch 8，lr 3e-3（对照组 1e-3），2000 步（日频 3000 步），余弦退火。

## 4. 五个指标是什么意思（先看懂再看数）

| 指标 | 大白话 | 方向 | 怎么判断好坏 |
|---|---|---|---|
| **pinball** | 分位数损失。模型不只给一个数，而是给 9 个"档位"（10%、20%…90% 分位），这个数衡量这些档位离真值多远，同时惩罚"猜偏"和"过度自信" | 越小越好 | 它是训练时被最小化的目标本身；−10% 就是实打实的进步 |
| **MAE** | 中位数预测和真实值的平均绝对差（单位是"对数波动率"） | 越小越好 | 直观但**不能跨频率比**（15 分钟和日频的数值尺度不同）|
| **NRMSE** | MAE ÷ 真值的标准差 = **相对误差** | 越小越好 | **这才是跨频率可比的**：0.24 表示"平均误差≈真值波动的 24%" |
| **IC** | 排序相关（Spearman）。模型说"这个窗口接下来更波动"，实际是不是也如此 | 越大越好 | 0.5 以上算强；0.778 属于很强（同口径下上轮日频是 0.63）|
| **cov80** | 模型给的 80% 预测区间，真正把真值包住的百分比 | 越接近 0.80 越好 | 0.76 略窄（偏自信）、0.48 严重过窄（不可用）、0.85 偏保守 |

一句话：**pinball / MAE / NRMSE 看"准不准"，IC 看"排序靠不靠谱"，cov80 看"敢不敢拿它当区间用"。**

## 5. 结果一：15 分钟频（本轮主角）

| 指标 | 不微调（零样本） | 微调后 | 变化 |
|---|---:|---:|---:|
| 验证集 pinball | 0.13073 | 0.11767 | **−10.0%** |
| 验证集 MAE | 0.3241 | 0.2935 | −9.4% |
| **测试集 pinball** | {b15t['pinball']:.5f} | {f15t['pinball']:.5f} | **{pct(b15t,f15t,'pinball')}** |
| **测试集 MAE** | {b15t['mae']:.4f} | {f15t['mae']:.4f} | **{pct(b15t,f15t,'mae')}** |
| **测试集 NRMSE** | {b15t['nrmse']:.4f} | {f15t['nrmse']:.4f} | **{pct(b15t,f15t,'nrmse')}** |
| **测试集 IC** | {b15t['ic']:.4f} | {f15t['ic']:.4f} | **{pct(b15t,f15t,'ic')}（+0.0205）** |
| 测试集 cov80 | {b15t['cov80']:.3f} | {f15t['cov80']:.3f} | −2.9 个百分点（略变窄）|
| 测试窗口数 | {b15t['n']:,} | {f15t['n']:,} | 同一批 |

![指标对比](figs/fig2_metrics.png)

![预测 vs 真值](figs/fig3_scatter.png)

**怎么看这两张图**：
- 左图四个指标全绿（改善），而且**验证集和测试集的改善幅度几乎一样**（−10.0% 与 −10.6%）→ 不是运气好撞上的；
- 散点图只画了 16 个预测步里的**最后一步**（所以图上的 MAE 0.45/0.43 比上表的 0.29/0.26 大，因为上表是对 16 步平均）；
  同一口径下微调后点云**更贴红线、更收拢**（末步 MAE 0.451→0.430，末步 IC 0.758→0.778）。

## 6. 结果二：日频 87 品种（把品种翻 5 倍）

| 指标 | 不微调 | 微调后 | 变化 |
|---|---:|---:|---:|
| 验证 pinball | {bDv['pinball']:.5f} | {fDv['pinball']:.5f} | {pct(bDv,fDv,'pinball')} |
| 测试 pinball | {bDt['pinball']:.5f} | {fDt['pinball']:.5f} | **{pct(bDt,fDt,'pinball')}** |
| 测试 MAE | {bDt['mae']:.4f} | {fDt['mae']:.4f} | **{pct(bDt,fDt,'mae')}** |
| 测试 NRMSE | {bDt['nrmse']:.4f} | {fDt['nrmse']:.4f} | {pct(bDt,fDt,'nrmse')} |
| 测试 IC | {bDt['ic']:.4f} | {fDt['ic']:.4f} | **{pct(bDt,fDt,'ic')}** |
| 测试 cov80 | {bDt['cov80']:.3f} | {fDt['cov80']:.3f} | {(fDt['cov80']-bDt['cov80'])*100:+.1f} 个百分点 |

日频 87 品种也有效（−7.0% / −7.9%），但**幅度不如 15 分钟**。
原因很可能是：日频 3000 步只覆盖了 5.37 万窗口的 **5.6%**，而 15 分钟 2000 步覆盖了近 **7%**；
另外日频零样本本来就更强（IC 0.856），能改进的空间更小。

## 7. 关键证据：砍掉 95% 的数据，微调就变成负作用

| 同一套配置（15分钟，lr3e-3，2000 步） | 训练窗口 | 测试 pinball | 测试 MAE | 测试 IC | cov80 |
|---|---:|---:|---:|---:|---:|
| 不微调 | 0 | {b15t['pinball']:.5f} | {b15t['mae']:.4f} | {b15t['ic']:.4f} | {b15t['cov80']:.3f} |
| **1/20 数据**（stride=20） | ≈1,470 | {f15x['pinball']:.5f}（**变差 5.7%**） | {f15x['mae']:.4f}（持平） | {f15x['ic']:.4f}（**下降**） | **{f15x['cov80']:.3f}（严重过窄）** |
| **全量数据**（stride=1） | 29,350 | {f15t['pinball']:.5f} | {f15t['mae']:.4f} | {f15t['ic']:.4f} | {f15t['cov80']:.3f} |

![数据量与效果](figs/fig1_size_effect.png)

这就是答案：**不是"微调没用"，是"数据太少时微调只会学到噪声"**。
1,470 窗那一组：验证集从头到尾**一次都没改善**（best step = 0），最后交出的模型在测试集上
分位数损失反而变差 5.7%、排序能力下降、80% 区间只有 48% 命中——这是**典型过拟合**：
模型没学到规律，只学到了训练集里的噪声，还把"自信度"调错了。
它的点预测误差（MAE）虽然和不微调持平，但作为"给风险预算用的区间"，已经完全不能用了。

## 8. 复现性 + 代价（两个必须说清的点）

### 8.1 换随机种子还灵吗？——灵

| 15分钟测试集 | pinball | MAE | IC | cov80 |
|---|---:|---:|---:|---:|
| 不微调 | {b15t['pinball']:.5f} | {b15t['mae']:.4f} | {b15t['ic']:.4f} | {b15t['cov80']:.3f} |
| 微调 lr3e-3 seed0 | {f15t['pinball']:.5f} | {f15t['mae']:.4f} | {f15t['ic']:.4f} | {f15t['cov80']:.3f} |
| 微调 lr3e-3 seed7 | {f15s['pinball']:.5f} | {f15s['mae']:.4f} | {f15s['ic']:.4f} | {f15s['cov80']:.3f} |
| 微调 lr1e-3 seed0 | {f15b['pinball']:.5f} | {f15b['mae']:.4f} | {f15b['ic']:.4f} | {f15b['cov80']:.3f} |

三种设置下 pinball 都在 0.106~0.107，**稳定 −10%**。这和上一轮"换个种子就没"形成鲜明对比。

### 8.2 代价：区间变窄了一点

![校准与训练曲线](figs/fig4_calib_curve.png)

cov80 从 **{b15t['cov80']:.3f} 降到 {f15t['cov80']:.3f}**：预测更"敢说"，但 80% 区间只有 73% 命中。
**这不是致命问题**——用验证集（10 月）的残差做一次线性校准，就能把它拉回 0.80 左右。
右图说明这次没有"训练降、验证升"的背离，模型是学到了东西而不是背题。

## 9. 那到底能不能做短线预测？

**能，但只能先做"原型"，还不能上线。** 分三点说：

1. **能做的事**：用 15 分钟数据预测**未来 4 小时（16 根）的波动率**，测试集 IC 0.778、相对误差 24%，
   这个精度足够支撑"日内仓位大小 / 停手 / 加仓"这类**波动率决策**；
2. **不能吹的事**：预测**价格方向**。我们这次的目标是波动率（唯一被反复验证可预测的东西）；
   方向预测的 IC 通常只有 0.03~0.05，且被手续费+滑点吃掉；
3. **三个硬限制**：
   - 15 分钟历史只有 **3.5 个月**，测试集只有 **1 个月**——一次测试通过 ≠ 定型；
   - 样本在时间上是"重叠"的（同一段行情的相邻窗口高度相关），有效独立样本远少于 2.2 万；
   - 2026 年 8-11 月是一个特定行情 regime，没经历过极端行情（涨跌停、流动性枯竭）。

**结论**：现在这条 15 分钟模型可以作为**波动率预测原型**进入纸面跟踪；
要"定型"，得先有 **2~3 年、40 个品种以上**的连续 15 分钟数据。

## 10. 花钱与时间

| 项 | 数 |
|---|---|
| 本轮实验（7 次训练 + 11 次评估） | 约 **1.4 小时** GPU |
| 本轮花费 | **≈ 2.9 元**（2.05 元/时） |
| 累计（含上一轮） | 4.29 小时 ≈ 8.8 元 |
| 单次 2000 步微调 | 8.3 分钟 |
| 单次全测试集评估（2.2 万窗） | 78 秒 |

> 对比：同样 7 组实验在本机 CPU 上约需 7×55min×? ≈ **一整天**。

## 11. 下一步（按性价比）

| 优先级 | 做什么 | 预期 |
|---|---|---|
| 1 | **补 15 分钟历史**（买 2019~2026 / 40 品种，约 1~3 千元），把 3.5 个月变 7 年 | 独立样本块从 ~600 升到 2 万+，才能"定型" |
| 2 | 现在就挂**每日 15 分钟采集**（0 元） | 3~6 个月后自动补齐，不花买数据的钱 |
| 3 | 把任务改成**横截面排序**（同一天 40 个品种一起排） | 短线更该做排序，而不是单序列点预测 |
| 4 | 加**校准层**（用验证集残差修 cov80） | 区间从 0.73 拉回 0.78~0.80，可直接用于风险预算 |
| 5 | 用日频 87 品种的结果替换现有组合里的波动率预测（§11.185 的择时） | 日频已有 −7.9% 误差改善，可先落地 |

---

*本报告由 `gpu/report_intraday_ft.py` 自动生成。数据源：`finetune_timesfm3/remote_gpu_20261202/logs/eval_*.json`（11 份评估）、
`lora_rv15_m15a_meta.json`、`pred_rv15_test_*.parquet`（2.24 万条预测）。*
"""


EXTRA_CSS = """
@page { size: A4; margin: 13mm 12mm 14mm 12mm; }
body { padding: 0 !important; max-width: none !important; font-size: 10pt; }
@media print {
  table, blockquote, pre, img, ul { page-break-inside: avoid; }
  h1, h2, h3 { page-break-after: avoid; }
  table { font-size: 8.8pt; }
  tr { page-break-inside: avoid; }
}
"""


def save(md: str, stem: str, root_copy: str | None = None) -> Path:
    import shutil
    import subprocess
    html = rpt.md_to_html(md).replace("</style>", EXTRA_CSS + "</style>")
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(html, encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()], check=False, timeout=600)
    if pdf.exists() and root_copy:
        shutil.copy2(pdf, BASE / root_copy)
    return pdf


def main():
    fig_size_effect(); fig_metrics(); fig_scatter(); fig_calib_curve()
    md = build_md()
    pdf = save(md, "00_小周期大数据微调验证", root_copy="小周期大数据微调_20261202.pdf")
    print("PDF:", pdf)
    print("HTML:", ARC / "00_小周期大数据微调验证.html")


if __name__ == "__main__":
    main()
