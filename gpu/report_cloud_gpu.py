"""生成《云 GPU 微调 TimesFM3》大白话报告：md + html + pdf + 图。

    python gpu/report_cloud_gpu.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "portfolio"))
import rpt  # noqa: E402

ARC = BASE / "报告归档_20261202_云GPU微调"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)
LOG = BASE / "finetune_timesfm3" / "remote_gpu_20261201" / "logs"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

C_BLUE, C_TEAL, C_AMBER, C_RED, C_GRAY = "#1d4ed8", "#0d9488", "#f59e0b", "#dc2626", "#64748b"


# ------------------------------------------------------------------ 图 1：结构
def fig_arch():
    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    ax.set_xlim(0, 11.4); ax.set_ylim(0, 5.2); ax.axis("off")

    W, Y0, H = 2.30, 1.55, 2.35
    boxes = [
        (0.22, "① 你的笔记本", ["pi / agent（我）", "gpu/*.py 遥控脚本", "代码 + 25MB 数据", "只负责出报告"],
         "#eff6ff", C_BLUE),
        (3.02, "② 优云桌面端", ["自带 compshare CLI", "保管 API 公钥/私钥", "自动取密码、开关机", "（我们不碰密码）"],
         "#f0fdfa", C_TEAL),
        (5.82, "③ 云上 4090", ["Ubuntu + 独立 venv", "torch2.8 + timesfm3", "1.3G 权重（镜像 3 秒）", "训练 0.3 秒/步"],
         "#fffbeb", C_AMBER),
        (8.62, "④ 结果回家", ["11 份 meta.json", "训练曲线 CSV", "最优 LoRA 16MB", "写进本地报告"],
         "#f8fafc", C_GRAY),
    ]
    for x, title, lines, fc, ec in boxes:
        ax.add_patch(FancyBboxPatch((x, Y0), W, H, boxstyle="round,pad=0.06,rounding_size=0.10",
                                    linewidth=1.6, edgecolor=ec, facecolor=fc))
        ax.text(x + W / 2, Y0 + H - 0.32, title, ha="center", va="center", fontsize=11,
                color=ec, fontweight="bold")
        for i, t in enumerate(lines):
            ax.text(x + 0.16, Y0 + H - 0.78 - i * 0.40, "· " + t, fontsize=8.6,
                    color="#1f2937", va="center")

    arrows = [(0.22 + W, "SSH"), (3.02 + W, "ssh / cp"), (5.82 + W, "回传")]
    for x0, label in arrows:
        ax.add_patch(FancyArrowPatch((x0 + 0.06, 2.62), (x0 + 0.44, 2.62), arrowstyle="-|>",
                                     mutation_scale=15, linewidth=1.8, color="#94a3b8"))
        ax.text(x0 + 0.25, 2.62, label, ha="center", va="center", rotation=90,
                fontsize=7.4, color="#475569")

    ax.text(5.7, 1.05, "整条链路由脚本自动完成：建机 → 装环境 → 传数据 → 冒烟 → 网格 → 回传 → 关机",
            ha="center", fontsize=9.5, color=C_GRAY)
    ax.text(5.7, 4.62, "一次「借算力」的完整结构：本机只发号施令，重活都在云上",
            ha="center", fontsize=13, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    p = FIG / "fig1_arch.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 2：速度
def fig_speed():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    d1 = {"本机 CPU": 11.0, "云上 4090": 0.3}
    d2 = {"本机 CPU": 55.0, "云上 4090": 1.8}
    for ax, d, title, unit, color in [
            (axes[0], d1, "每一步训练要多久（秒）", "秒", C_GRAY),
            (axes[1], d2, "一次 300 步实验要多久（分钟）", "分钟", C_AMBER)]:
        bars = ax.bar(list(d), list(d.values()), color=[C_GRAY, color], width=0.55)
        for b, v in zip(bars, d.values()):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v}{unit}", ha="center", fontsize=11,
                    fontweight="bold")
        ax.set_title(title, fontsize=11.5)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(d.values()) * 1.25)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].text(1, 6.2, "36 倍", ha="center", fontsize=13, color=C_RED, fontweight="bold")
    axes[1].text(1, 28, "30 倍", ha="center", fontsize=13, color=C_RED, fontweight="bold")
    fig.suptitle("同一份代码、同一份数据：换成显卡后快 30 倍以上", fontsize=12.5, y=1.02)
    fig.tight_layout()
    p = FIG / "fig2_speed.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 3：11 组实验
def fig_grid():
    rows = [
        ("rv  r8  lr1e-3", 0.0, ""), ("rv  r16 lr1e-3", 0.0, ""),
        ("rv  r8  lr2e-3", 0.0, ""), ("rv  r8  lr4e-3", 0.0, ""),
        ("rv  r8  lr5e-3", 0.0, ""), ("rv  r32 lr3e-3", 0.0, ""),
        ("rv  r8  lr3e-3  seed1", 0.0, ""), ("rv  r8  lr3e-3  seed2", -0.0088, ""),
        ("rv  r8  lr3e-3  seed3", 0.0, ""), ("slope r8 lr1e-3", 0.0, ""),
        ("rv  r8  lr3e-3（首轮）", -0.0099, "★"),
    ]
    rows.sort(key=lambda r: r[1])
    labels = [r[0] + ("  " + r[2] if r[2] else "") for r in rows]
    vals = [r[1] * 1000 for r in rows]   # 换成千分位（‰），好看也好念
    colors = [C_TEAL if v < -0.5 else "#cbd5e1" for v in vals]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    for b, v in zip(bars, vals):
        txt = f"{v:+.1f}‰" if v != 0 else "0（完全没动）"
        ax.text(v - 0.25 if v < 0 else 0.15, b.get_y() + b.get_height() / 2, txt,
                va="center", ha="right" if v < 0 else "left", fontsize=8.6, color="#334155")
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_xlabel("验证集 MAE 相对基线的变化（‰，越往左越好；基线 0.2645，9 组完全没动）")
    ax.set_title("11 组微调实验：只有 2 组有微小改善，且换随机种子就消失", fontsize=12)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    ax.set_xlim(-12.5, 4.5)
    fig.tight_layout()
    p = FIG / "fig3_grid.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 4：曲线
def fig_curve():
    f = LOG / "lora_rv_s1201_2346_2_train_log.csv"
    df = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    ax.plot(df["step"], df["train_loss"].rolling(9, min_periods=1).mean(), color=C_BLUE, lw=1.6,
            label="训练损失（9 步滑动平均）")
    ax.scatter(df["step"], df["train_loss"], s=6, color=C_BLUE, alpha=0.28)
    v = df.dropna(subset=["val_loss"])
    ax2 = ax.twinx()
    ax2.plot(v["step"], v["val_loss"], "o-", color=C_RED, lw=1.3, ms=4, label="验证 pinball（越小越好）")
    ax2.axhline(0.10612, ls="--", color=C_GRAY, lw=1.2, label="未微调基线 0.10612")
    ax2.set_ylim(min(v["val_loss"].min(), 0.1045) - 0.001, v["val_loss"].max() + 0.002)
    best = v.loc[v["val_loss"].idxmin()]
    ax2.annotate(f"最好 {best['val_loss']:.5f} @第{int(best['step'])}步",
                 (best["step"], best["val_loss"]), textcoords="offset points", xytext=(18, 26),
                 fontsize=9, color=C_RED, arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.9))
    ax.set_xlabel("训练步数"); ax.set_ylabel("训练损失", color=C_BLUE)
    ax2.set_ylabel("验证 pinball", color=C_RED)
    ax.set_title("唯一「有提升」的那组：验证集只在第 80 步短暂摸到低点，之后又回到基线附近", fontsize=11.5)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    p = FIG / "fig4_curve.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 报告正文
def build_md(f1, f2, f3, f4) -> str:
    metas = sorted(LOG.glob("*_meta.json"))
    n_run = len(metas)
    return f"""# 借云上的显卡，给 TimesFM3 做微调：一次完整实录（大白话版）

> 日期：2026-12-01 深夜 ｜ 机器：优云智算 RTX 4090（乌兰察布）｜ 全程由 agent 自动操作，没有手工登录过一次
> 结论先说：**管道全部打通，速度快 30 倍以上；但模型本身没有因为微调变好——瓶颈是数据量，不是算力。**

## 0. 一分钟版

| 问题 | 答案 |
|---|---|
| 干成了什么？ | 一条命令就能「开机 → 装环境 → 传数据 → 训练 → 收结果 → 关机」的全自动流水线 |
| 快了多少？ | 每步训练 **11 秒 → 0.3 秒（36 倍）**；一次 300 步实验 **55 分钟 → 1.8 分钟** |
| 有效果吗？ | **没有稳定效果**：11 组实验里只有 1 组小幅改善（MAE 0.2645→0.2546），换成别的随机种子 3 次里有 2 次消失 |
| 为什么没效果？ | 数据太少：17 个期货品种、1751 个训练样本，模型有 3.3 亿参数，喂不饱 |
| 花了多少钱？ | 2.91 小时 × 2.05 元/时 = **约 6 元**，已关机（磁盘保留，下次秒开） |

## 1. 为什么要上云：自家的电脑算不动

我们的模型 TimesFM3 有 **3.348 亿个参数**。训练时每走一步，都要拿一批数据在全部参数上算一遍乘法和加法。

- **CPU**：就像一个数学很好的教授，一次只能算几道题 → 实测 **11 秒/步**；
- **显卡（GPU）**：像几千个小学生同时做题，每人只做最简单的加减 → 实测 **0.3 秒/步**。

我们笔记本**没有独立显卡**（PyTorch 装的是 CPU 版，`torch.cuda.is_available()` 是 `False`）。
所以问题不是"不会调参"，而是"试一次要等一小时"，一天试不了几组。**上云买的就是"试得快"。**

## 2. 整体结构：一张图看懂谁在干活

![一次借算力的完整结构](figs/fig1_arch.png)

四个零件，各干一件事：

| 零件 | 通俗说法 | 具体是什么 |
|---|---|---|
| ① 你的笔记本 | 指挥部 | 写代码、跑 `gpu/*.py` 脚本、出报告；**不干重活** |
| ② 优云智算桌面端 | 钥匙串 | 里面自带官方 `compshare` 命令行工具，保管 API 公私钥，负责拿机器密码、开关机 |
| ③ 云上 4090 | 工地 | Ubuntu + 独立 Python 环境（torch 2.8 cu128 + timesfm3）+ 1.3G 模型权重，真正训练的地方 |
| ④ 结果回传 | 快递 | 训练日志、指标 JSON、16MB 的最优 LoRA 权重拉回本地 |

**为什么用"桌面端自带的命令行"当钥匙？** 因为优云把凭据设计在 agent 够不着的地方，
只有它自己的 CLI 能用；我们只要把公钥/私钥交给 CLI（`gpu/compshare.key` 两行），
它就会自己调接口拿实例密码、自己开机关机——**我们根本不需要知道你机器的 SSH 密码**。

## 3. 原理：三个必须懂的点

### 3.1 遥控（SSH）——一条加密的电话线

云端机器就是一台 Linux 电脑。我们通过 **SSH** 连它：这条线上的每个字都加密，
可以执行命令、可以传文件（SFTP/SCP）。脚本里 `gpu/remote.py` 就是这个"电话机"。

### 3.2 LoRA 微调——不动老教授，只给他一个小本子

直接改 3.3 亿个参数太贵、也容易把原来学好的本事改坏。**LoRA** 的做法是：

- 原模型**全部冻住**，一个字都不改；
- 在每一层的矩阵旁边挂一对**很小的矩阵**（我们用 r=8，一共只练 **713 万参数，占 2.1%**）；
- 训练时只更新这对小矩阵；训练完把它们的贡献**加回**原权重，存成一个"看上去和原模型一样"的新模型。

打个比方：老教授（预训练模型）照原样讲课，学生（LoRA）在旁边记一小本笔记，
最后把笔记的重点贴到讲义上——**成本低、风险小**。

### 3.3 版本必须对上——插头和插座

这次踩的最大的坑：`pip install torch` 从清华源装到的是 **CUDA 13.0** 版本，
而云机器的显卡驱动只支持到 **CUDA 12.8**，于是 `torch.cuda.is_available()` 直接 `False`，报
*"The NVIDIA driver on your system is too old"*。

- **CUDA**：显卡的"语言版本"；**驱动**：机器上装的那把锁，决定最高能说哪个版本；
- 解决办法：装 `torch==2.8.0`（cu128 版），一把就通。

这就是**"插头 13 号、插座 12 号"**——不是模型问题，是版本配错。

### 3.4 长任务必须放后台——电话线一断，活就没了

SSH 是一条"电话线"：**挂了电话，前台正在干的活会被挂断信号（SIGHUP）杀掉**。
所以所有训练都这样起：

```
setsid nohup ./do_smoke.sh > smoke.log 2>&1 &
```

`nohup` 的意思是"忽略挂断信号"，`setsid` 把它扔到独立进程组，`> log` 把输出写进文件。
于是我们随时可以断线，回头 `tail -f 日志` 看进度。

## 4. 一步步做了什么（12 步，含踩坑）

| # | 动作 | 关键命令 | 结果 / 坑 |
|---|---|---|---|
| 1 | 找钥匙 | `compshare --json doctor` | 起初 `Credentials: FAIL`，填公钥/私钥后 `Success` |
| 2 | 看我的机器 | `instance list` | 0 台（你是新用户） |
| 3 | 找有货的卡 | `instance search --gpu 4090 --available` | 只有**乌兰察布**有货，上海/华北当时无库存 |
| 4 | 问价（免费） | `instance price` | 4090 按量 **2.05 元/时**，竞价 1.31 |
| 5 | 试算（免费） | `instance create --dry-run` | 参数校验通过，看到完整配置与价格 |
| 6 | **真的建** | `instance create --yes --wait` | 2 分钟起机，IP `117.50.34.171` |
| 7 | 体检 | `gpu/probe.py` | 4090 24G / 驱动 570.153.02 / 16 核 / 44G 可用 |
| 8 | 传代码+数据 | `gpu/push.py sync` | 12 个文件（含 25MB 两张表） |
| 9 | 装环境 | `gpu/push.py setup` | 坑①镜像没 pip（自动 apt 装）；坑②torch 版本错（换 cu128）；坑③中文日志把 CLI 弄崩（强制 UTF-8）；坑④脚本换行是 Windows 的 CRLF（统一成 LF） |
| 10 | 冒烟 2 步 | `--steps 2 --smoke --device cuda` | 通过，loss `0.08281`（本机 CPU 是 `0.08280`，完全一致）|
| 11 | 刷网格 | `gpu/push.py sweep` | 11 组 × 300 步，共 30 分钟 |
| 12 | 收摊 | `gpu/push.py fetch` + `cscli.py stop` | 日志回传，实例 Stopped（磁盘保留）|

## 5. 结果一：速度（这部分是实打实的收获）

![速度对比](figs/fig2_speed.png)

- 每步 **11 秒 → 0.3 秒**，30~36 倍；
- 300 步一轮（含验证、合并、存盘）**55 分钟 → 1.8 分钟**；
- 11 组实验 **一天 → 半小时**。

**关键验收**：两边第一步的 loss 分别是 `0.08281` 和 `0.08280`，几乎一模一样
→ 说明云端算的是同一个东西，结果可以互相比较（不是"快但算错了"）。

## 6. 结果二：模型有没有变好？——没有，而且是"噪声级"

我们试了 11 种组合：目标（波动率 rv / 期限结构斜率 slope）、LoRA 秩（8/16/32）、
学习率（1e-3/2e-3/3e-3/4e-3/5e-3）、随机种子（1/2/3）。

**基线（不微调）**：pinball 0.10612、MAE 0.2645、IC 0.630。

![11 组实验](figs/fig3_grid.png)

| 现象 | 数字 |
|---|---|
| 唯一"有提升"的组 | rv + r8 + lr3e-3：MAE 0.2645 → **0.2546**，IC 0.630 → **0.680**（第 80 步） |
| 相邻学习率 2e-3 / 4e-3 / 5e-3 | 全部无提升 |
| 只改秩 r32 | 无提升 |
| 目标换 slope | 无提升 |
| 换 3 个随机种子复跑同一配置 | **3 个里 2 个完全没提升**，1 个只有 0.0006 的改善 |

![loss 曲线](figs/fig4_curve.png)

**怎么看这张图**：训练损失（蓝线）一直在降，说明模型"在学"；
但验证指标（红点）只在第 80 步短暂摸到 0.10513，随后又回到基线以上。
**训练集在进步、验证集不进步 = 在背题（过拟合），不是学到了规律。**

### 为什么会这样（三个原因）

1. **样本太少**：17 个品种 × 约 7 年 ≈ **1751 个训练窗**；模型有 3.3 亿参数。
   相当于给 300 多亿参数的"老教授"看 1751 道题，他早就会了，你的笔记只会记噪音；
2. **验证集太小**：只 865 个窗、验证只用 120 个样本，一次"提升 0.001"很容易是随机；
3. **同一份数据里微调本来就难**：这和我们之前在本地得到的结论一致（§11.176），
   不是这次换云就变了——**换算力不会变出数据**。

## 7. 花了多少钱（按量计费明细）

| 项 | 数 |
|---|---|
| 单价 | 2.05 元/小时（原价 2.15） |
| 在线时长 | 2.91 小时（含踩坑重装 torch 的时间，占了约 1 小时）|
| 合计 | **约 6.0 元** |
| 现状 | 已 `stop`；磁盘 60G 保留（环境、venv、权重都在），`instance start` 秒开，不用重装 |

> 省钱要点：这类活**按量最划算**（日付 45 元、月付 1230 元）；
> 跑完立刻 `stop`，只在开机时收费。下次做实验前先把脚本准备好，开机后一次跑完。

## 8. 下次怎么用（三条命令起步）

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe gpu\\cscli.py start uhost-1ydjkhb2s0vd    :: 开机（环境都在，秒开）
.venv\\Scripts\\python.exe gpu\\probe.py                              :: 确认显卡/网络正常
.venv\\Scripts\\python.exe gpu\\push.py sync                          :: 如果代码改了就重传
.venv\\Scripts\\python.exe gpu\\push.py sweep                         :: 网格（改 push.py 里的 DEFAULT_GRID）
.venv\\Scripts\\python.exe gpu\\push.py fetch                         :: 收结果
.venv\\Scripts\\python.exe gpu\\cscli.py stop uhost-1ydjkhb2s0vd      :: 关机
```

**规矩**：上机先跑 `--steps 2 --smoke`；单种子提升不算提升，至少 3 个种子同方向才写结论。

## 9. 下一步：真正该做的不是继续调 LoRA

算力已经不是瓶颈（36 倍提速，半小时跑 11 组）。**瓶颈是样本量**，所以按性价比排序：

| 优先级 | 做什么 | 为什么 |
|---|---|---|
| 1 | **扩品种**：17 → 40+ 个期货/期权标的 | 训练窗 1751 → 4000+，直接解决"背题" |
| 2 | **扩频**：加入 15 分钟/1 小时频 | 同样时间跨度内样本数 ×5~×20 |
| 3 | 若还想验 3e-3 | 10 个种子 × 300 步 ≈ 10 分钟（约 0.4 元），取平均看是否真的有效 |
| 4 | 全参数微调 | 24G 显存够（bf16 + 梯度检查点），但数据不足时只会更快地过拟合 |
| 5 | 别急着买包月 | 按量 + 现成环境，一天实验的成本就是几块钱 |

## 10. 风险与提醒

- **凭据安全**：那对 AccessKey 在聊天记录里出现过，建议到控制台**轮换一次**，
  新的一对写进 `gpu\\compshare.key`（两行：公钥/私钥）即可；
- **计费**：实例现在 Stopped 只收存储费（几十 GB × 每天几毛）；彻底不用可以 `delete`（不可恢复）；
- **口径不变**：train ≤2024-12-31 / val 2025 / SR 全程留出，云端只换算力，结果与本地可比；
- **本报告只是工程实录**，微调效果本身是不显著的，不要据此认为"模型被升级了"。

---

本报告由 `gpu/report_cloud_gpu.py` 自动生成；数据源：`finetune_timesfm3/remote_gpu_20261201/logs/`（{n_run} 份 meta）+ 优云 CLI 返回的实例信息。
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
    import subprocess
    html = rpt.md_to_html(md).replace("</style>", EXTRA_CSS + "</style>")
    ARC.mkdir(parents=True, exist_ok=True)
    (ARC / f"{stem}.md").write_text(md, encoding="utf-8")
    hp = ARC / f"{stem}.html"
    hp.write_text(html, encoding="utf-8")
    pdf = ARC / f"{stem}.pdf"
    if rpt.EDGE:
        subprocess.run([rpt.EDGE, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=600)
    if pdf.exists() and root_copy:
        import shutil
        shutil.copy2(pdf, BASE / root_copy)
    return pdf


def main():
    p1, p2, p3, p4 = fig_arch(), fig_speed(), fig_grid(), fig_curve()
    md = build_md(p1.name, p2.name, p3.name, p4.name)
    pdf = save(md, "00_云GPU微调实录", root_copy="云GPU微调实录_20261202.pdf")
    print("PDF:", pdf)
    print("HTML:", ARC / "00_云GPU微调实录.html")


if __name__ == "__main__":
    main()
