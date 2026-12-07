"""生成《数据/模型/调用/参数与验证》大白话报告。

    python gpu/report_assets_calling.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "portfolio"))
import rpt  # noqa: E402

ARC = BASE / "报告归档_20261202_数据模型与调用"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

C_BLUE, C_TEAL, C_AMBER, C_RED, C_GRAY = "#1d4ed8", "#0d9488", "#f59e0b", "#dc2626", "#64748b"
NL = chr(10)


# ------------------------------------------------------------------ 图 1：数据与模型怎么流动
def fig_flow():
    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    ax.set_xlim(0, 11.0); ax.set_ylim(0, 5.0); ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.25, 2.55), 2.35, 2.05, boxstyle="round,pad=0.06,rounding_size=0.10",
                                linewidth=1.6, edgecolor=C_BLUE, facecolor="#eff6ff"))
    ax.text(1.42, 4.30, "① 你的笔记本", ha="center", fontsize=10.5, color=C_BLUE, fontweight="bold")
    for i, t in enumerate(["代码 60 KB", "3 张数据表 35.6 MB", "基础模型也已缓存 1.3 GB", "6 个 LoRA 小矩阵 16.5 MB×6"]):
        ax.text(0.40, 3.92 - i * 0.34, "· " + t, fontsize=8.0, color="#1f2937")

    ax.add_patch(FancyBboxPatch((4.20, 3.35), 2.60, 1.25, boxstyle="round,pad=0.06,rounding_size=0.10",
                                linewidth=1.6, edgecolor=C_GRAY, facecolor="#f8fafc"))
    ax.text(5.50, 4.35, "② hf-mirror.com", ha="center", fontsize=10.2, color=C_GRAY, fontweight="bold")
    ax.text(5.50, 3.95, "TimesFM3 基础模型仓库" + NL + "（334.8M 参数）", ha="center", fontsize=8.2, color="#334155")
    ax.text(5.50, 3.58, "1.3 GB，云端 3 秒下完", ha="center", fontsize=8.6, color=C_TEAL, fontweight="bold")

    ax.add_patch(FancyBboxPatch((7.95, 1.55), 2.85, 3.05, boxstyle="round,pad=0.06,rounding_size=0.10",
                                linewidth=1.7, edgecolor=C_AMBER, facecolor="#fffbeb"))
    ax.text(9.37, 4.35, "③ 云上 4090（已关机）", ha="center", fontsize=10.5, color=C_AMBER, fontweight="bold")
    for i, t in enumerate(["Ubuntu + venv 5.8 GB", "数据表 /home/ubuntu/tf3/db", "模型缓存 hf_cache 1.3 GB",
                           "LoRA 小矩阵 logs/*_best.pt", "合并后的模型 model_lora_*"]):
        ax.text(8.10, 3.98 - i * 0.42, "· " + t, fontsize=8.0, color="#1f2937")
    ax.text(9.37, 1.78, "磁盘 60 GB 保留中", ha="center", fontsize=8.6, color=C_RED, fontweight="bold")

    arrows = [
        ((2.62, 3.55), (4.02, 3.55), "上传数据 35.6 MB", 3.78, C_BLUE),
        ((6.85, 4.05), (7.85, 4.05), "下载模型", 4.05, C_GRAY),
        ((7.85, 2.35), (2.65, 2.35), "拉回日志+小矩阵 97 MB", 2.55, C_TEAL),
    ]
    for (x0, y0), (x1, y1), label, ty, c in arrows:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15,
                                     lw=1.8, color=c))
        ax.text((x0 + x1) / 2, ty + 0.16, label, ha="center", fontsize=8.4, color=c)

    ax.text(5.5, 0.95, "① → ③：只上传 35.6 MB 数据（不是整个数据库 4.2 GB）" + NL +
            "② → ③：基础模型是云端自己从镜像站下的，不是你上传的" + NL +
            "③ → ①：训练完只把 97 MB 日志和小矩阵拉回来；1.3 GB 的合并模型留在云端",
            ha="center", fontsize=8.8, color="#334155", linespacing=1.7)
    ax.text(5.5, 4.80, "一次微调里，东西是怎么流动的", ha="center", fontsize=13, fontweight="bold",
            color="#0f172a")
    fig.tight_layout()
    p = FIG / "fig1_flow.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 2：模型存哪、多大
def fig_storage():
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    kinds = ["LoRA 小矩阵" + NL + "(logs/*_best.pt)", "合并后的完整模型" + NL + "(model_lora_*)",
             "基础模型缓存" + NL + "(hf_cache)", "3 张数据表"]
    sizes = [16.5, 1300, 1300, 35.6]
    colors = [C_TEAL, C_AMBER, C_GRAY, C_BLUE]
    bars = ax.barh(kinds, sizes, color=colors, height=0.62)
    ax.set_xscale("log")
    ax.set_xlim(5, 4000)
    for b, v in zip(bars, sizes):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2,
                f"{v/1000:.1f} GB" if v > 1000 else f"{v:.1f} MB", va="center", fontsize=8.8)
    ax.set_xlabel("大小（对数刻度）")
    ax.set_title("一个训练产物有 4 种形态，别搞混：16 MB 的「小本子」≠ 1.3 GB 的完整模型", fontsize=10.2)
    ax.grid(axis="x", alpha=0.22); ax.set_axisbelow(True)

    ax2 = axes[1]
    ax2.axis("off")
    ax2.text(0.02, 0.94, "现在它们分别在哪", fontsize=11, fontweight="bold", color="#0f172a")
    rows = [
        ("云端磁盘（保留中）", "6 个 model_lora_* 合并模型（约 8 GB）+ 全部 logs", C_AMBER),
        ("你自己电脑", "6 个 *_best.pt 小矩阵（16.5 MB×6）+ 97 MB 日志/曲线", C_TEAL),
        ("你电脑上的旧模型", "11-29 那轮 4 个合并模型（各 1.3 GB）", C_GRAY),
    ]
    for i, (t, s, c) in enumerate(rows):
        y = 0.78 - i * 0.24
        ax2.text(0.02, y, "● " + t, fontsize=9.2, color=c, fontweight="bold")
        ax2.text(0.04, y - 0.075, s, fontsize=8.2, color="#334155")
    ax2.text(0.02, 0.04, "实例现在是 Stopped：磁盘不丢，随时 start 就能再取；" + NL +
             "彻底不用才 delete（会连模型一起删）", fontsize=8.2, color=C_RED)
    fig.tight_layout()
    p = FIG / "fig2_storage.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 3：参数扫描优先级
def fig_priority():
    pts = [
        ("数据量（窗口数）", 3.0, 9.2, 420, C_RED, (12, 8)),
        ("预测长度 hor", 1.2, 6.0, 260, C_AMBER, (-104, 4)),
        ("学习率 lr", 1.0, 4.2, 240, C_TEAL, (-78, 10)),
        ("上下文 ctx", 1.4, 4.8, 240, C_TEAL, (14, -10)),
        ("正则 weight decay", 0.8, 3.0, 180, C_GRAY, (10, -16)),
        ("秩 rank", 1.6, 2.4, 200, C_GRAY, (16, 2)),
        ("batch / 精度", 0.9, 1.6, 160, C_GRAY, (-34, -26)),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for name, x, y, s, c, (dx, dy) in pts:
        ax.scatter(x, y, s=s, color=c, alpha=0.85, edgecolor="white", linewidth=1.4, zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=9, color=c)
    ax.set_xlim(0.3, 4.2); ax.set_ylim(0, 11)
    ax.set_xlabel("试一次的成本（时间/钱，越右越贵）")
    ax.set_ylabel("对结果的影响（实测+经验，越上越大）")
    ax.set_title("先动哪个参数：数据量在左上角（影响最大、成本最低）", fontsize=12)
    ax.grid(alpha=0.22); ax.set_axisbelow(True)
    ax.text(0.45, 9.9, "↑ 优先级最高", fontsize=8.6, color=C_RED)
    fig.tight_layout()
    p = FIG / "fig3_priority.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


# ------------------------------------------------------------------ 图 4：验证好 ≠ 一定赚钱
def fig_funnel():
    fig, ax = plt.subplots(figsize=(10.6, 4.2))
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 4.2); ax.axis("off")
    layers = [
        (0.35, 9.9, "#dcfce7", "第 1 层：同一个指标、同一段时间", "是。pinball 降 10.6% = 这个任务上确实更准（同口径可比）"),
        (0.95, 8.7, "#dbeafe", "第 2 层：换个指标还准吗", "大部分情况是。本轮 MAE −10.0%、NRMSE −10.0%、IC +0.021 同向改善"),
        (1.55, 7.5, "#fef3c7", "第 3 层：换个时间段 / 换批品种", "大概率是，但幅度会变。必须看「没参与训练的那段」；本轮测试集单独验证过"),
        (2.15, 6.3, "#fee2e2", "第 4 层：真金白银能不能赚", "不一定！还要方向预测、手续费+滑点、容量、执行延迟，以及行情换 regime"),
    ]
    for i, (x, w, fc, title, sub) in enumerate(layers):
        y = 2.95 - i * 0.72
        ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.03,rounding_size=0.06",
                                    linewidth=1.3, edgecolor="#94a3b8", facecolor=fc))
        ax.text(x + 0.16, y + 0.44, title, fontsize=9.6, fontweight="bold", color="#0f172a")
        ax.text(x + 0.16, y + 0.17, sub, fontsize=8.1, color="#334155")
    ax.text(5.3, 3.95, "「验证效果好」到底等于什么：从实验室到真钱，要过四道关", ha="center",
            fontsize=12.5, fontweight="bold", color="#0f172a")
    ax.text(5.3, 0.25, "这次我们只走完了第 1~3 层：模型更准了，但还没证明能赚钱（那是下一阶段的事）",
            ha="center", fontsize=9.0, color=C_RED)
    fig.tight_layout()
    p = FIG / "fig4_funnel.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def build_md():
    return f"""# 数据和模型在哪、怎么调用、还要不要调参（大白话版）

> 2026-12-02 ｜ 对应本轮 15 分钟频微调 ｜ 所有数字都能在 `finetune_timesfm3/remote_gpu_20261202/logs/` 里核对

## 0. 先一口气回答你的六个问题

| 你的问题 | 一句话回答 |
|---|---|
| 数据是我传到云上的吗？ | 是。但只传了 **3 张表、35.6 MB**，不是整个数据库（本地库 374 MB 表 + 4.2 GB 原始缓存都没动） |
| TimesFM3 是我上传的吗？ | **不是**。云上自己从 hf-mirror 镜像站下载（1.3 GB，3 秒下完），存在云端 `hf_cache/` |
| 微调完的模型存哪？ | 三个地方：云端磁盘（合并后 1.3 GB/个）、云端 `logs/*_best.pt`（16.5 MB）、**你电脑上已有 6 个 16.5 MB 小矩阵** |
| 怎么调用？ | 三段代码（见第 4 节）：`TimesFM3Evaluator(ModelConfig(checkpoint_path=目录))` 或 `TimesFM3Forecaster.from_pretrained(目录)` |
| 还要不要换参数再试？ | 要。但**先加数据、再调参数**：数据量影响最大（实测），学习率几乎不敏感（实测）|
| 验证效果好 = 预测更准吗？ | 第 1~3 层是（同指标、换指标、换时间段）；**第 4 层"能不能赚钱"不一定**，还要算成本和方向 |

![数据与模型怎么流动](figs/fig1_flow.png)

## 1. 数据：只上传了 35.6 MB

每次微调前，脚本 `gpu/push.py sync` 会把这些东西推上去：

| 内容 | 大小 | 云端位置 |
|---|---:|---|
| `futures_15m.parquet`（15 分钟 K 线） | 9.9 MB | `/home/ubuntu/tf3/db/tables/` |
| `vrp_daily.parquet`（期权/波动率日频） | 20.4 MB | 同上 |
| `main_close.parquet`（主力连续日频） | 5.3 MB | 同上 |
| 10 段 Python 代码 | 约 60 KB | `/home/ubuntu/tf3/finetune_timesfm3/code/` |

**没上传的**：`db/raw`（4.2 GB 原始缓存）、`options_daily`（252 MB）、其它 30 多张表、以及你电脑上的 `.venv`。
原因很简单：微调只需要"能算出目标+协变量的那几张表"，传多了既慢又没意义。
35.6 MB 在 5.7 MB/s 的带宽下大约 **6 秒**传完。

## 2. 基础模型：不是我传的，是云端自己下的

云端执行 `gpu/push.py setup` 时，脚本会让云端**从 `hf-mirror.com` 下载** `google/timesfm-3.0-pytorch`：

- 大小 **1.3 GB**，走国内镜像 **3 秒**下完（实测）；
- 存在云端 `/home/ubuntu/tf3/hf_cache/`（HuggingFace 缓存目录）；
- 你电脑上也有一份同样的 1.3 GB 缓存（`D:\\tf3\\hf_cache`，之前本地训练时下的）。

> 所以"模型有没有上传"的答案是：**没有上传，是各自下载**。这样云端每次开新机器都只花几秒，不用从你这传 1.3 GB 上去。

## 3. 微调完的模型存在哪

![一个产物的四种形态](figs/fig2_storage.png)

一次微调会产生**两种形态**的模型文件，很多人会搞混：

| 形态 | 文件 | 大小 | 是什么 | 在哪 |
|---|---|---|---:|---|---|
| **LoRA 小矩阵** | `logs/lora_rv15_m15a_best.pt` | **16.5 MB** | 只存"小本子"（7.13M 参数），不含原模型 | 云端 + **你电脑上已有 6 个** |
| **合并后的完整模型** | `model_lora_rv15_m15a/` | **1.3 GB** | 小矩阵已经并回主干，可直接 `from_pretrained` | 云端磁盘；你电脑上另外合成了一份 `model_local_rv15_m15a`（1.3 GB）|

**云端磁盘上现在有什么**（实例已 `stop`，磁盘保留 60 GB，随时可 `start` 取回）：
- `finetune_timesfm3/model_lora_rv15_m15a`、`m15b`、`m15seed7`、`m15small_noimprove`、`model_lora_rvD_d87`（各约 1.3 GB）
- 上一轮的 `model_lora_rv_*` 若干（各 1.3 GB）
- 全部训练日志、曲线、评估 JSON、预测 parquet

**你电脑上现在有什么**：
- `finetune_timesfm3/remote_gpu_20261202/logs/`：**6 个 16.5 MB 的 `*_best.pt`** + 全部 meta/曲线/预测（共 97 MB）
- 上一轮本地训练留下的 4 个合并模型（`model_lora_rv` 等，各 1.3 GB）
- **本地合并出的 15 分钟模型**：`finetune_timesfm3/model_local_rv15_m15a`（1.3 GB，可直接调用）

## 4. 怎么调用（三段代码，抄就能用）

### 4.1 直接调用"合并后的完整模型"（最简单）

```python
from timesfm3 import ModelConfig, TimesFM3Evaluator
import numpy as np

# 1) 加载（把目录换成你的模型路径；云端路径 /home/ubuntu/tf3/finetune_timesfm3/model_lora_rv15_m15a）
ev  = TimesFM3Evaluator(ModelConfig(checkpoint_path=r"D:\\tf3\\finetune_timesfm3\\model_lora_rv15_m15a",
                                    device="cpu", cache_dir=r"D:\\tf3\\hf_cache"))
net = ev.model

# 2) 推理：x = 历史 128 根（已标准化），cov = 5 个协变量 × 128 根
x   = np.zeros((1, 128), dtype="float32")      # 换成你的真实序列
cov = np.zeros((1, 5, 128), dtype="float32")   # 换成你的真实协变量
import torch
out = net.decode(target=torch.from_numpy(x).unsqueeze(1),
                 horizon=16,
                 past_only_covariates=torch.from_numpy(cov))
# out 形状 [1, 1, 9, 16]：9 个分位数（0.1~0.9）× 未来 16 根
median = out[0, 0, 4]      # 中位数预测（未来波动率，log 尺度）
lo, hi = out[0, 0, 0], out[0, 0, 8]   # 10% / 90% 分位 → 80% 区间
```

### 4.2 用 Forecaster 接口（一次预测多条）

```python
from timesfm3 import TimesFM3Forecaster
fc = TimesFM3Forecaster.from_pretrained(r"D:\\...\\model_lora_rv15_m15a", device="cpu")
res = list(fc.predict_batch([x[0]], horizon=16, past_only_covariates=[cov[0]], return_quantiles=True))
r = res[0]
print(r.forecast[:5])   # 中位数路径
print(r.quantiles[:5])  # 每步的分位数
```

### 4.3 想在你电脑上用到"合并模型"怎么办

二选一（都在云端 **Stopped** 状态就能做第 1 步）：

```bat
:: ① 先把机器开起来，再把 1.3 GB 模型拉回来（约 4 分钟）
.venv\\Scripts\\python.exe gpu\\cscli.py start uhost-1ydjkhb2s0vd
.venv\\Scripts\\python.exe gpu\\cscli.py get uhost-1ydjkhb2s0vd ^
   :/home/ubuntu/tf3/finetune_timesfm3/model_lora_rv15_m15a ./model_lora_rv15_m15a
.venv\\Scripts\\python.exe gpu\\cscli.py stop uhost-1ydjkhb2s0vd
```

```bat
:: ② 或者：用你本地已有的 16.5 MB 小矩阵 + 1.3 GB 基础模型，在本地 2 分钟合并（0 元）
.venv\Scripts\python.exe gpu\merge_lora.py ^
   --best finetune_timesfm3
emote_gpu_20261202\logs\lora_rv15_m15a_best.pt ^
   --meta finetune_timesfm3
emote_gpu_20261202\logs\lora_rv15_m15a_meta.json ^
   --out  finetune_timesfm3\model_local_rv15_m15a
```

**这条已经替你跑过了**：本地已生成 `finetune_timesfm3\model_local_rv15_m15a`（1.3 GB），
并做了 320 个测试窗口的抽检，确认"确实是微调后的模型"：

| 本地抽检（320 窗，CPU） | 不微调 | 本地合并模型 |
|---|---:|---:|
| pinball | 0.14104 | **0.11610（−17.7%）** |
| MAE | 0.34129 | **0.28215（−17.3%）** |
| IC | 0.353 | **0.464** |
| 80% 区间命中 | 0.755 | 0.677 |

（数值和云端全量评估不同，是因为只抽了 320 个窗口、且 CPU 精度略有差异；**方向与幅度一致**，
说明"16.5 MB 小矩阵 + 基础模型"能完整复现微调效果。）

## 5. 还要不要再换参数微调？——要，但顺序很重要

![参数优先级](figs/fig3_priority.png)

### 5.1 已经知道的（实测，不用再试）

| 参数 | 实测结论 | 建议 |
|---|---|---|
| **数据量** | 29,350 窗 → 1,470 窗：pinball 0.11891 → **0.12574（更差）**，区间命中率崩到 0.479 | **优先级第 1**：先加数据 |
| 学习率 | 3e-3 vs 1e-3：0.10631 vs 0.10700（差 0.6%） | 不用精调，3e-3 直接用 |
| 随机种子 | seed0 vs seed7：差 0.7% | 用 3 个种子报"均值±范围" |
| 秩 rank（旧数据） | r8/16/32 全无改善 | 数据不足时改秩=白改 |

### 5.2 还值得试的（按性价比排序）

| 顺序 | 试什么 | 为什么 | 成本 |
|---|---|---|---|
| 1 | **补数据**（买/采 15 分钟历史，3.5 个月 → 2~3 年） | 唯一被证明是第一敏感的参数 | 钱：1~3 千元；或等 3~6 个月自采 |
| 2 | **hor 16 → 8 / 4**（预测 2 小时 / 1 小时） | 预测越短越准，日内更实用 | 每组 10 分钟 ≈0.35 元 |
| 3 | **rank 8 → 16**（数据补上来之后） | 容量增加，可能再赚 1~2% | 每组 12 分钟 ≈0.4 元 |
| 4 | weight decay 0 → 0.01 | 抗过拟合，通常能小幅改善 cov80 | 每组 10 分钟 |
| 5 | 混合精度 bf16 | 快 1.5~2 倍，省钱 | 每组 6 分钟 |

**不建议**盲目大网格搜索：30 个参数全排列是天文数字，而且我们已经知道**数据量 > 学习率 > 其它**。
推荐"阶梯式"：先把数据补到 5 万窗以上 → 再扫 hor（3 档）× rank（2 档）× 3 种子 = 18 组 ≈ 3 小时 ≈ 6 元。

## 6. "验证效果好"到底意味着什么？——四层理解

![验证好≠一定赚钱](figs/fig4_funnel.png)

| 层次 | 问题 | 这次的情况 |
|---|---|---|
| **第 1 层** | 同一个指标、同一段时间，是不是更准？ | **是**。pinball 0.11891 → 0.10631（−10.6%），同口径完全可比 |
| **第 2 层** | 换个指标还准吗？ | **大部分是**。MAE −10.0%、NRMSE −10.0%、IC 0.758→0.778 同向改善（四条门槛全过）|
| **第 3 层** | 换时间段、换品种还准吗？ | **大概率是**。这次专门留了没参与训练/调参的 11 月做测试；但仍只有 1 个月、56 品种 |
| **第 4 层** | 真金白银能赚吗？ | **不确定**。要另外解决：方向预测、手续费+滑点（15 分钟频一年来回几十次，成本不小）、容量、执行延迟、行情换风格 |

### 6.1 三个容易误解的点

1. **"pinball 变好" ≠ "每个预测都更准"**：它是平均意义上的改善，个别品种/个别时段可能变差；
2. **"区间变准"有个代价**：这次 80% 区间的命中率从 0.761 掉到 0.732——模型更"敢说"了，但稍微偏自信，需要一次校准；
3. **"波动率预测更准" ≠ "方向预测更准"**：我们预测的是"接下来 4 小时会有多波动"，不是"涨还是跌"。方向仍然要靠另做一套。

### 6.2 那这份模型现在能拿来干什么

- ✅ **仓位管理**：波动大→减仓，波动小→加仓（不需要方向判断）；
- ✅ **风险预算**：用 80% 区间给每条腿设止损/保证金缓冲；
- ✅ **过滤信号**：波动预测突然抬升时，暂停动量类策略；
- ❌ 直接当"买卖信号"用（还没验证方向能力，也没算成本）。

## 7. 一次完整的云上微调，成本与时间清单

| 步骤 | 内容 | 时间 | 花费 |
|---|---|---|---:|
| 上传 | 3 张表 35.6 MB + 代码 | 约 10 秒 | 0 |
| 装环境 | 首次：venv + torch 2.8 + timesfm + 1.3 GB 权重 | 约 25 分钟（只在第一次）| ≈0.9 元 |
| 训练 | 2000 步（15 分钟频） | 8.4 分钟 | ≈0.3 元 |
| 评估 | 全测试集 22,401 窗 | 78 秒 | ≈0.05 元 |
| 拉回 | logs + 16.5 MB × N 个小矩阵 | 约 1 分钟 | 0 |
| 关机 | 实例 stop，磁盘保留 | — | 磁盘费每天几毛 |

> 结论：**一次完整实验 ≈ 10 分钟 ≈ 0.35 元**（环境装好后）。真正贵的是"数据"，不是"算力"。

## 8. 下一步建议（一句话版）

1. **先把 16.5 MB 的小矩阵在本地合成可用模型**（20 分钟、0 元）→ 你现在就能自己调用；
2. **补数据**（买 15 分钟历史或每日采集）—— 这是唯一能真正抬高上限的动作；
3. 数据补到 5 万窗以上后，再按"hor × rank × 3 种子"扫 18 组（≈6 元）；
4. 想让模型"能赚钱"，下一步该做的是**方向/排序任务 + 成本模型**，而不是继续调 LoRA 参数。

---

*本报告由 `gpu/report_assets_calling.py` 自动生成。数据来源：`gpu/`（遥控脚本）、
`finetune_timesfm3/remote_gpu_20261202/logs/`（6 个 `*_best.pt`、11 份评估 JSON）、
优云 CLI 返回的实例状态（Stopped，磁盘 60 GB）。*
"""


EXTRA_CSS = """
@page { size: A4; margin: 13mm 12mm 14mm 12mm; }
body { padding: 0 !important; max-width: none !important; font-size: 9.9pt; }
@media print {
  table, blockquote, pre, img, ul { page-break-inside: avoid; }
  h1, h2, h3 { page-break-after: avoid; }
  table { font-size: 8.6pt; }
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
    fig_flow(); fig_storage(); fig_priority(); fig_funnel()
    pdf = save(build_md(), "00_数据模型与调用说明", root_copy="数据模型与调用说明_20261202.pdf")
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
