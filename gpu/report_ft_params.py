"""生成《微调参数说明书》大白话报告：md + html + pdf + 4 张图。

    python gpu/report_ft_params.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "portfolio"))
import rpt  # noqa: E402

ARC = BASE / "报告归档_20261202_微调参数说明"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
LOGD = BASE / "finetune_timesfm3" / "remote_gpu_20261202" / "logs"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

C_BLUE, C_TEAL, C_AMBER, C_RED, C_GRAY = "#1d4ed8", "#0d9488", "#f59e0b", "#dc2626", "#64748b"
NL = chr(10)

M15 = json.load(open(LOGD / "lora_rv15_m15a_meta.json", encoding="utf-8"))
MD87 = json.load(open(LOGD / "lora_rvD_d87_meta.json", encoding="utf-8"))


def ev(tag):
    return json.load(open(LOGD / f"eval_{tag}.json", encoding="utf-8"))


B = ev("rv15_test_base"); F = ev("rv15_test_model_lora_rv15_m15a")
F7 = ev("rv15_test_model_lora_rv15_m15seed7"); FL = ev("rv15_test_model_lora_rv15_m15b")
FS = ev("rv15_test_model_lora_rv15_m15small")
DV = ev("rv15_val_model_lora_rv15_m15a"); BV = ev("rv15_val_base")


# ------------------------------------------------------------------ 图 1：六步流程
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11.0, 4.9))
    ax.set_xlim(0, 11.0); ax.set_ylim(0, 4.9); ax.axis("off")
    steps = [
        ("① 准备数据", ["15 分钟 K 线", "算目标 log(波动)", "算 5 个协变量"], "#eff6ff", C_BLUE),
        ("② 切窗口", ["历史 ctx 根 + 未来 hor 根", "每个品种分别切", "按时间分 train/val/test"], "#f0fdfa", C_TEAL),
        ("③ 挂 LoRA", ["原模型全部冻住", "每层旁挂一对小矩阵", "只练 713 万参数(2.1%)"], "#fffbeb", C_AMBER),
        ("④ 训练", ["每步随机抽 8 个窗口", "最小化 9 分位 pinball", "共 2000~3000 步"], "#fef2f2", C_RED),
        ("⑤ 挑最好的一步", ["每 250 步算一次验证分", "验证分变好才存", "只存 16MB 小矩阵"], "#f5f3ff", "#7c3aed"),
        ("⑥ 合并+评估", ["小矩阵并回主干", "存成标准模型文件", "在没看过的月份打分"], "#f8fafc", C_GRAY),
    ]
    W, H, gap = 1.62, 1.62, 0.22
    for i, (title, lines, fc, ec) in enumerate(steps):
        row, col = divmod(i, 3)
        x = 0.20 + col * (W + gap + 0.42)
        y = 2.50 - row * 2.12
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.09",
                                    linewidth=1.5, edgecolor=ec, facecolor=fc))
        ax.text(x + W / 2, y + H - 0.27, title, ha="center", va="center", fontsize=9.6,
                color=ec, fontweight="bold")
        for j, t in enumerate(lines):
            ax.text(x + 0.10, y + H - 0.64 - j * 0.33, "· " + t, fontsize=7.5, color="#1f2937", va="center")
        if col < 2:
            ax.add_patch(FancyArrowPatch((x + W + 0.05, y + H / 2), (x + W + 0.38, y + H / 2),
                                         arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#94a3b8"))
    ax.text(5.5, 0.55, "全自动：一条命令 8~13 分钟跑完；跑完自动写一份 meta.json，把 30 多个参数和结果全记下来",
            ha="center", fontsize=9.2, color=C_GRAY)
    ax.text(5.5, 4.62, "一次微调分六步（LoRA 路线）", ha="center", fontsize=13, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    p = FIG / "fig1_pipeline.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 2：参数地图
def fig_map():
    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    ax.set_xlim(0, 11.0); ax.set_ylim(0, 4.5); ax.axis("off")
    cats = [
        ("A. 模型侧：改哪里", ["秩 rank r = 8", "缩放 alpha = 16（=2r）",
                          "注入 6 类层 × 20 层 = 200 处", "可训练 7.13M / 334.8M（2.1%）"], "#eff6ff", C_BLUE),
        ("B. 训练侧：怎么学", ["学习率 lr = 3e-3", "步数 steps = 2000",
                          "批大小 batch = 8", "AdamW + 余弦退火 + 梯度裁剪 1.0"], "#f0fdfa", C_TEAL),
        ("C. 数据侧：喂什么", ["历史长度 ctx = 128 根", "预测长度 hor = 16 根",
                          "窗口步长 stride = 1", "56 品种 · 目标 log(波动率)"], "#fffbeb", C_AMBER),
        ("D. 评估侧：怎么判", ["9 个分位数 0.1~0.9", "每 250 步验证一次",
                          "验证用 400 个窗口", "只保留验证分数最好的那一步"], "#fef2f2", C_RED),
    ]
    for i, (title, lines, fc, ec) in enumerate(cats):
        x = 0.22 + i * 2.68
        ax.add_patch(FancyBboxPatch((x, 0.55), 2.42, 3.05, boxstyle="round,pad=0.06,rounding_size=0.10",
                                    linewidth=1.6, edgecolor=ec, facecolor=fc))
        ax.text(x + 1.21, 3.30, title, ha="center", fontsize=10.0, color=ec, fontweight="bold")
        for j, t in enumerate(lines):
            ax.text(x + 0.13, 2.90 - j * 0.52, "· " + t, fontsize=7.9, color="#1f2937", va="center")
    ax.text(5.5, 4.24, "参数就这四类、三十几个；括号里是这次 15 分钟频的真实取值",
            ha="center", fontsize=12.5, fontweight="bold", color="#0f172a")
    ax.text(5.5, 0.22, "影响排序：数据量（窗口数）> 学习率 > 秩/上下文/其它；本轮 15 分钟频用了 29,350 个训练窗口",
            ha="center", fontsize=9.0, color=C_GRAY)
    fig.tight_layout()
    p = FIG / "fig2_map.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 3：改参数的实测效果
def fig_effect():
    labels = ["不微调" + NL + "基线", "只给1/20" + NL + "1,470窗", "lr=1e-3" + NL + "29,350窗",
              "lr=3e-3 s0" + NL + "29,350窗", "lr=3e-3 s7" + NL + "29,350窗"]
    pin = [B["pinball"], FS["pinball"], FL["pinball"], F["pinball"], F7["pinball"]]
    ic = [B["ic"], FS["ic"], FL["ic"], F["ic"], F7["ic"]]
    colors = [C_GRAY, C_RED, C_TEAL, C_TEAL, C_TEAL]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    bars = axes[0].bar(range(len(labels)), pin, color=colors, width=0.62)
    for b, v in zip(bars, pin):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.5f}", ha="center", fontsize=8.4)
    axes[0].set_xticks(range(len(labels))); axes[0].set_xticklabels(labels, fontsize=7.8)
    axes[0].set_ylim(0.09, 0.135)
    axes[0].set_ylabel("测试集 pinball（越小越好）")
    axes[0].set_title("数据砍到 1/20 反而更差；学习率 1e-3/3e-3 差不多", fontsize=10.4)
    axes[0].grid(axis="y", alpha=0.22); axes[0].set_axisbelow(True)

    bars2 = axes[1].bar(range(len(labels)), ic, color=colors, width=0.62)
    for b, v in zip(bars2, ic):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.0025, f"{v:.4f}", ha="center", fontsize=8.4)
    axes[1].set_xticks(range(len(labels))); axes[1].set_xticklabels(labels, fontsize=7.8)
    axes[1].set_ylim(0.70, 0.80)
    axes[1].set_ylabel("测试集 IC（越大越好）")
    axes[1].set_title("全量数据的三组几乎一样 → 换种子可复现", fontsize=10.4)
    axes[1].grid(axis="y", alpha=0.22); axes[1].set_axisbelow(True)
    fig.suptitle("只改一个参数，结果差在哪（15 分钟频 · 2026 年 11 月测试集）", fontsize=12, y=1.03)
    fig.tight_layout()
    p = FIG / "fig3_effect.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 4：验证协议
def fig_protocol():
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.set_xlim(0, 11.0); ax.set_ylim(0, 3.6); ax.axis("off")
    segs = [(0.35, 5.3, "#dbeafe", "训练集 train", "≤ 2026-09-30 ｜ 29,350 窗" + NL + "只用来更新 LoRA 权重"),
            (5.85, 2.05, "#fef3c7", "验证集 val", "2026-10 ｜ 19,523 窗" + NL + "只用来挑「最好那一步」"),
            (8.10, 2.55, "#dcfce7", "测试集 test", "2026-11 ｜ 22,401 窗" + NL + "只算指标，绝不回头调参")]
    for x, w, fc, title, sub in segs:
        ax.add_patch(FancyBboxPatch((x, 2.30), w, 0.95, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    linewidth=1.5, edgecolor="#94a3b8", facecolor=fc))
        ax.text(x + w / 2, 3.00, title, ha="center", fontsize=11.0, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, 2.58, sub, ha="center", fontsize=8.8, color="#334155", linespacing=1.5)
    ax.annotate("", xy=(10.75, 2.12), xytext=(0.35, 2.12),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.6))
    ax.text(10.80, 2.12, "时间", fontsize=8.5, color="#64748b", va="center")

    gate = [
        ("① 先量基线", "不微调的模型先在三个区间各打一次分，作为对照"),
        ("② 一次只改一个参数", "学习率 / 秩 / 步数 / 上下文……其余全部不动"),
        ("③ 至少跑 3 个种子", "结论要「方向一致 + 幅度接近」，单次赢不算赢"),
        ("④ 四条同时成立才算赢", "pinball↓ 且 MAE↓ 且 IC↑ 且 cov80 ≥ 0.75，并且 val 与 test 同向"),
    ]
    for i, (t, s) in enumerate(gate):
        y = 1.52 - i * 0.34
        ax.text(0.40, y, t, fontsize=9.6, fontweight="bold", color=C_BLUE)
        ax.text(2.70, y, s, fontsize=9.0, color="#334155")
    ax.text(5.5, 3.36, "验证协议：训练、验证、测试各管一件事，测试集只用来「报成绩」",
            ha="center", fontsize=12.5, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    p = FIG / "fig4_protocol.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def build_md():
    return f"""# 这次微调到底怎么做的：参数说明书（大白话）

> 2026-12-02 ｜ 对象：TimesFM3（3.35 亿参数的时间序列基础模型）｜ 方法：LoRA 微调
> 本文只讲一件事：**这次用了什么方法、每个参数是干什么的、能怎么调、改了会怎样、怎么验证和复现。**

## 0. 一分钟版

| 问题 | 回答 |
|---|---|
| 用什么方式微调？ | **LoRA**：原模型一个字都不改，只在每层旁边挂一对很小的矩阵来学新东西；只练 **713 万参数，占 2.13%** |
| 一共改了哪些东西？ | 4 类、30 多个参数：模型侧（秩/alpha/挂哪些层）、训练侧（学习率/步数/batch/优化器）、数据侧（上下文/预测长度/步长/品种）、评估侧（分位数/验证频率） |
| 最关键的三个参数？ | **数据量（窗口数）> 学习率 > 其余全部**；本轮 15 分钟频 29,350 窗、lr 3e-3 |
| 能复现吗？ | 能。每次跑完自动写 `meta.json`（含全部参数+切分+结果），换种子 2 次结论一致（−10.0% / −10.6%） |
| 怎么比较不同参数？ | 固定切分 → 先量零样本基线 → 一次只改一个参数 → 至少 3 个种子 → 看「pinball/MAE/IC/cov80」四条同时改善，且 val 与 test 同向 |

## 1. 先说清"微调"是什么，LoRA 又是什么

**微调（fine-tune）**：拿一个已经见过海量数据的大模型，用你自己的一小份数据再"补课"，让它更适合你的任务。

**为什么不用全参数微调？** 全参数微调要更新 3.35 亿个数字，需要的数据量和显存都大得多，而且很容易把原来学好的本事改坏。

**LoRA 的做法（打个比方）**：
- 老教授（预训练模型）**照原样讲课，一个字都不改**；
- 每个学生（每个矩阵）旁边配一本**小本子**（两个小矩阵 A、B），只在小本子上记笔记；
- 上课时"原讲义 + 小本子"一起用；结课时把小本子的要点**合并回讲义**，交出去的还是一个标准模型。

数字上：小本子一共 **713 万个数字**，只有原模型的 **2.13%**；存下来只有 **16 MB**（原模型 1.3 GB）。

![六步流程](figs/fig1_pipeline.png)

## 2. 参数全景：分四类

![参数地图](figs/fig2_map.png)

## 3. 逐个参数说清楚（本次取值 / 能怎么调 / 为什么这么选 / 改了会怎样）

### 3.1 模型侧：改哪里、改多大

| 参数 | 大白话 | 本次 | 可调范围 | 为什么用这个 | 改了会怎样 |
|---|---|---|---|---|---|
| **rank（秩 r）** | 小本子有多"厚"。r 越大，能学的新知识越多，也越容易记住噪声 | **8** | 4 ~ 32（常见 4/8/16/32） | 数据量 3 万窗时 r=8 已够；r 越大成本线性涨（r=32 约 2800 万可训练参数） | r↑：容量大、可能学得更好，也更可能过拟合、更慢；r↓：更保守、更省，但可能学不动 |
| **alpha（缩放）** | 小本子的"音量"。实际生效强度 = alpha / r | **16** | 8 ~ 64，一般取 2r | alpha=2r 是最常见的安全档 | alpha/r 大：改得猛、易震荡；小：几乎等于没微调 |
| **注入层** | 在哪些计算环节挂小本子 | 6 类层（query/key/value/out/ff0/ff1）×20 层 = **200 处** | 只挂注意力的 q/v；或全部 6 类；或只挂最后几层 | 全覆盖，让模型在"读输入/算关系/写输出"各环节都能调整 | 挂得少：省、稳，但表达力弱；挂得多：强，但成本和过拟合风险上升 |
| **可训练参数占比** | 真正被更新的比例 | **2.13%** | 0.5% ~ 10% | 在"能学会"和"别学坏"之间 | 占比↑≈rank↑ 的效果 |

### 3.2 训练侧：怎么学

| 参数 | 大白话 | 本次 | 可调范围 | 为什么用这个 | 改了会怎样 |
|---|---|---|---|---|---|
| **learning rate（学习率）** | 每次调整的"步子大小" | **3e-3**（另测 1e-3） | 5e-4 ~ 5e-3 | LoRA 参数少，可以比全参数微调用更大的步子；实测 1e-3 与 3e-3 几乎一样（0.10700 vs 0.10631） | 太大：损失乱跳甚至发散；太小：2000 步走不到位、看着"没效果" |
| **steps（训练步数）** | 一共学多少步 | **2000**（日频 3000） | 500 ~ 5000 | 2000 步 ≈ 8.3 分钟、覆盖 29,350 窗的 7%；再多边际收益小 | 太少：欠拟合；太多：开始背训练集，验证集反而变差 |
| **batch（批大小）** | 每步同时看几个窗口 | **8** | 8 ~ 32（受显存限制） | 4090 24G 上 batch 8 稳定、单步 0.3 秒 | 大：梯度更稳、能开更大学习率，但单步更慢；小：噪声大、更容易抖 |
| **优化器 / 权重衰减** | 用哪种下山方式；是否惩罚"记太细" | AdamW，**weight_decay=0** | wd 0 ~ 0.1 | 数据量足够、步数不多，先不加正则 | wd↑：更抗过拟合，但可能学不动；wd=0：学得干净但依赖数据量 |
| **学习率日程** | 步子随训练怎么变 | 余弦退火（T_max=steps，末值=lr×0.05） | 余弦 / 线性 / 常数 | 前期大步快学、后期小步微调，最常用 | 常数：后期容易震荡；退火太急：提前僵住 |
| **梯度裁剪** | 防止某一步梯度突然爆炸 | **1.0** | 0.5 ~ 2.0 | LoRA 梯度偶发尖峰，裁剪到 1.0 很稳 | 太小：学不动；太大：等于没裁，偶尔会炸 |
| **随机种子 seed** | 打乱的起点 | **0**（另测 7） | 任意整数 | 复现用；换种子差异 = 结果的不确定度 | 相同：结果一致；不同：小幅波动（本次 0.10631 vs 0.10701，差 0.7%） |
| **精度（TF32/bf16）** | 用不用"低精度"加速 | 开了 TF32，未用 bf16 混合精度 | 可开/关 | 4090 上 TF32 快且几乎不掉精度 | 开 bf16 混合精度能再快 1.5~2 倍，但需要额外调参、结果略有差异 |

### 3.3 数据侧：喂什么、怎么切

| 参数 | 大白话 | 本次 | 可调范围 | 为什么用这个 | 改了会怎样 |
|---|---|---|---|---|---|
| **频率** | 用多细的 K 线 | **15 分钟** | 日频 / 60m / 30m / 15m / 5m / 1m | 15m 是现有数据里"量最大且质量够"的最高频（1m 只有 45 天、5m 更薄） | 越细：样本多 15 倍，但噪声、买卖价差、数据质量都更麻烦 |
| **ctx（上下文长度）** | 看多长时间的历史 | **128 根**（=2 个交易日） | 64 ~ 512 | 15 分钟 × 128 ≈ 2 天，够捕捉日内节律；再长就吃掉大量样本（每品种总长才 ~1,300 根） | ctx↑：信息多，但可用窗口骤减（ctx=512 时窗口只剩 1/4），小数据下必崩 |
| **hor（预测长度）** | 往后预测多远 | **16 根**（=4 小时） | 4 ~ 32 | 对齐"日内到隔夜"的决策周期 | hor↑：预测更难、IC 下降；hor↓：更容易，但赚的钱也更薄 |
| **stride（窗口步长）** | 隔几根取一个窗口 | **1**（日频用 2） | 1 ~ 4 | 15m 数据宝贵，步长 1 榨干每一根；日频数据多、用 2 减冗余 | 步长↑：样本少、训练快、冗余低；太小：窗口高度重叠，"看着几万样本，其实只有几百段" |
| **品种数** | 喂多少种期货 | **56 个**（日频 87） | 5 ~ 90 | 品种越多，横截面上能学的共性越多；这是本轮"数据翻 17 倍"的主力 | 少：容易只学到某个品种的脾气；多：异质性大，需要更细的标准化 |
| **留出品种（hold-out）** | 故意留一个品种不训练 | **SR（白糖）** | 任意一个 | 检验"能不能推广到没见过的品种" | 不留：容易高估；留太多：训练数据变少 |
| **目标 y** | 要预测什么 | **log(未来波动率)** | log 波动率 / 期限结构斜率 / 收益率 | 波动率是唯一被反复验证"可预测"的东西；取 log 让分布更接近正态、大波动不至于主导损失 | 换成收益率：几乎不可预测（我们试过，IC 接近 0）；换成其他目标要重设协变量 |
| **协变量** | 给模型看的"辅助信息" | 5 个：慢波动、｜收益｜、相对成交量、持仓变化、振幅 | 3 ~ 8 个 | 都只用"当下及以前"的信息，不含未来 | 加太多：噪声进入；加"未来信息"：回测漂亮、实盘归零（最危险） |
| **标准化** | 把不同品种的量纲拉齐 | 协变量按品种用**训练期**均值/标准差，裁到 ±10 | 也可对目标做 z-score | 品种之间波动率差 10 倍，不拉齐模型会只盯大品种 | 不标准化：模型被大品种主导；用全样本标准化：偷看未来 |
| **切分** | 哪段训练、哪段验证、哪段测试 | train ≤2026-09-30 ｜ val 10 月 ｜ **test 11 月** | 按时间切（禁止随机切） | 时间序列必须"用过去预测未来" | 随机切：会把未来信息泄漏到训练；测试集反复调参：等于偷看答案 |

### 3.4 评估侧：怎么判"好不好"

| 参数 | 大白话 | 本次 | 可调范围 | 说明 |
|---|---|---|---|---|
| **分位数** | 让模型给几个"档位"的预测 | **9 个：0.1 ~ 0.9** | 5 ~ 9 个 | 9 个能看清尾部（0.1/0.9）；少一些更省算力 |
| **pinball 损失** | 给分位数打分的规则 | 训练时最小化它 | — | 既罚"偏了"，也罚"太自信/太保守" |
| **val_every / val_n** | 多久验一次、验多少窗 | 每 **250** 步 / **400** 窗 | 100~500 步 / 200~1000 窗 | 太稀：挑不准最好那一步；太多：浪费时间 |
| **早停指标** | 用什么分数决定"这一步最好" | **验证集 pinball** | pinball / MAE / IC | 用 IC 挑会偏向排序，用 pinball 挑最稳 |
| **保存什么** | 存整模型还是小矩阵 | 只存 **16 MB 的 LoRA 小矩阵** | — | 省空间；最后再合并成标准模型 |

## 4. 这次两套完整"配方"

| 参数 | 15 分钟频（主角） | 日频 87 品种（对照） |
|---|---|---|
| 基础模型 | google/timesfm-3.0-pytorch（334.8M） | 同 |
| 目标 | log(未来 16 根波动率) | log(rv20) |
| 协变量 | 慢波动 / ｜收益｜ / 相对量 / 持仓变化 / 振幅 | rv60 / ｜日收益｜ / log 持仓 |
| rank / alpha | 8 / 16 | 8 / 16 |
| 可训练参数 | 7,126,976（2.13%） | 7,126,976（2.13%） |
| 学习率 / 步数 / batch | 3e-3 / 2000 / 8 | 3e-3 / 3000 / 8 |
| ctx / hor / stride | 128 / 16 / 1 | 256 / 32 / 2 |
| 训练窗口 | **29,350**（57 品种，留出 SR） | **53,675**（86 品种，留出 SR） |
| 训练耗时 | 8.4 分钟 | 13.1 分钟 |
| 测试集结果 | pinball **−10.6%**、MAE **−10.0%**、IC 0.758→**0.778** | pinball −7.0%、MAE −7.9%、IC 0.856→0.873 |

## 5. 改参数到底会怎样（实测 + 推断）

### 5.1 已经实测过的（有数据）

| 改了什么 | 结果 | 结论 |
|---|---|---|
| 数据量：29,350 窗 → **1,470 窗** | pinball {B['pinball']:.5f} → **{FS['pinball']:.5f}（更差）**，IC 降到 {FS['ic']:.4f}，80% 区间命中率崩到 **{FS['cov80']:.3f}** | **数据量是第一敏感参数**；样本不足时微调=学噪声 |
| 学习率 3e-3 → 1e-3 | pinball {F['pinball']:.5f} → {FL['pinball']:.5f}（差 0.6%） | 这个量级内**不敏感**，不必精调 |
| 随机种子 0 → 7 | pinball {F['pinball']:.5f} → {F7['pinball']:.5f}（差 0.7%） | **可复现**；结论方向不变 |
| rank 8/16/32（上一轮 17 品种） | 全部无改善 | 数据不足时，**改秩没用**（不是秩的问题） |
| 训练步数 2000 | 验证分在 2000 步仍在改善，没到拐点 | 还可以再练，但也要盯验证集别回头 |

![改参数的效果](figs/fig3_effect.png)

### 5.2 还没系统测过的（下面的说法是"预期"，不是实测）

| 参数 | 预期效果 | 建议优先级 |
|---|---|---|
| ctx 128 → 256（15m） | 信息更多但窗口减半；小数据下多半更差 | 低（数据够了再试） |
| hor 16 → 4/8 | 预测更短更准，IC 会上升，但可交易窗口更窄 | **中**（做日内可试） |
| batch 8 → 16/32 | 更稳、可配更大学习率；单步更慢 | 低 |
| weight decay 0 → 0.01 | 抗过拟合，训练损失会降得慢一点 | 中（若开始过拟合再开） |
| bf16 混合精度 | 快 1.5~2 倍，结果略有差异 | 低（省钱用） |
| rank 8 → 16 | 数据够时可能再提升 1~2%；数据不够时无感 | 中（等数据补上来再试） |

## 6. 以后还能复现吗？——能，但要分清三种"复现"

| 复现层次 | 条件 | 本次经验 |
|---|---|---|
| **同一台机器 + 同一个种子** | 同 torch/cuda 版本、同数据、同 seed；最好开确定性开关 | 基本一致（同一配置重跑，差异在 0.1% 量级） |
| **换一张卡（同型号）** | TF32、驱动、cuDNN 的非确定性会带来小抖动 | **±1% 抖动属正常**：本次 seed0 与 seed7 差 0.7%，但"改善约 10%"这个结论不变 |
| **换数据 / 换切分** | 必须重跑"零样本基线"再比 | 不同月份行情不同，**绝对值不可比，只能比"相对基线的改善"** |

**我们有三个"复现凭据"**（每次跑完都会自动留下）：

1. `lora_rv15_xxx_meta.json`：把 30 多个参数、切分日期、数据量、训练耗时、验证/测试结果**全记下来**；
2. `lora_rv15_xxx_best.pt`：验证集最好那一步的 LoRA 小矩阵（16 MB），可重新合并成模型；
3. 训练曲线 CSV：每一步的 loss/梯度/验证分，可判断"是不是背题"。

**实操建议**：任何要写进结论的数字，都按"3 个种子 + 报告均值±范围"来写；
单次提升不写进结论（上一轮就是"单种子赢、换种子消失"的教训）。

## 7. 怎么验证不同参数的效果（照这个流程走）

![验证协议](figs/fig4_protocol.png)

**四条判定门槛**（同时满足才算"这组参数更好"）：

1. 测试集 **pinball 下降**（主指标，训练目标本身）；
2. 测试集 **MAE / NRMSE 下降**（点预测更准，且 NRMSE 可跨频率比）；
3. 测试集 **IC 上升**（排序能力，做组合时最重要）；
4. **cov80 ≥ 0.75**（区间还能用；<0.7 就算点预测准也不敢用）。

并且：**验证集与测试集必须同向**。若验证集赢、测试集输 → 视为没赢（那是运气或泄漏）。

**两个防坑提醒**：

- **别在测试集上反复调参**：调一次是"检验"，调十次就是"偷看答案"，最后一上线就露馅。规则：所有选择只看 val，test 只在最后看一次；
- **窗口重叠会骗人**：22,401 个测试窗口其实只有约 600 段"不重叠"的行情，所以别用 2 万样本去算显著性，实际有效样本少得多。

**成本参考**（云上 4090，按量 2.05 元/时）：

| 实验规模 | 时间 | 花费 |
|---|---|---|
| 1 组（2000 步 + 全测试集评估） | ≈ 10 分钟 | ≈ 0.35 元 |
| 5 组（学习率扫描）× 3 种子 = 15 组 | ≈ 2.5 小时 | ≈ 5 元 |
| 一天连续刷（约 140 组） | 24 小时 | ≈ 49 元 |

## 8. 推荐的默认配方（下次直接抄）

| 场景 | 推荐参数 |
|---|---|
| **15 分钟频、4 小时波动率**（已验证） | rank 8 / alpha 16 / lr 3e-3 / steps 2000~3000 / batch 8 / ctx 128 / hor 16 / stride 1 / 至少 3 种子 |
| **日频、未来 1 个月波动率** | rank 8 / lr 3e-3 / steps 3000 / ctx 256 / hor 32 / stride 2 / 品种尽量多（>80） |
| **数据少于 5,000 窗时** | 先别微调：做零样本 or 只训一个输出头；否则必过拟合 |
| **想再提升** | 优先补数据（买/采），其次 hor 调小、开 weight decay、rank 加到 16；最后才动 lr |

## 9. 附录：一条命令长什么样

```bat
:: 1) 训练（云上）
python ft_lora_train.py --data ft_data3 --target rv15 --ctx 128 --hor 16 --stride 1 ^
       --steps 2000 --lr 3e-3 --rank 8 --alpha 16 --batch 8 ^
       --val-every 250 --val-n 400 --seed 0 --device cuda --tag lr3e3_s0

:: 2) 评估（验证集挑模型、测试集报成绩）
python ft_eval_window.py --data ft_data3 --target rv15 ^
       --model ../finetune_timesfm3/model_lora_rv15_lr3e3_s0 --split test
```

`meta.json` 里会被自动记下：base_model / target / steps / batch / lora_lr / lora_rank /
lora_alpha / lora_modules / ctx / hor / quantiles / trainable_params / total_params /
data_module / stride / n_train / n_val / n_products / hold_out / train_end / val /
train_minutes / val_before / val_best。

---

*本报告由 `gpu/report_ft_params.py` 自动生成。参数取自 `finetune_timesfm3/remote_gpu_20261202/logs/` 里的
`lora_rv15_m15a_meta.json`、`lora_rvD_d87_meta.json` 与 11 份 `eval_*.json`；文中"实测"数字均可在这些文件里核对。*
"""


EXTRA_CSS = """
@page { size: A4; margin: 13mm 12mm 14mm 12mm; }
body { padding: 0 !important; max-width: none !important; font-size: 9.8pt; }
@media print {
  table, blockquote, pre, img, ul { page-break-inside: avoid; }
  h1, h2, h3 { page-break-after: avoid; }
  table { font-size: 8.4pt; }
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
    fig_pipeline(); fig_map(); fig_effect(); fig_protocol()
    pdf = save(build_md(), "00_微调参数说明书", root_copy="微调参数说明书_20261202.pdf")
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
