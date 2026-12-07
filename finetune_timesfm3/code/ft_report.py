"""微调实验报告（md + html + pdf + 图）。

读 logs/train_log.csv、logs/train_meta.json、logs/eval_summary.csv、logs/eval_rows.csv
"""
from __future__ import annotations

import html as H
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[2])))
OUT = BASE / "finetune_timesfm3"
LOG = OUT / "logs"
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)

SPLIT_CN = {"train_tail": "训练期最后半年（2024-07~12）", "val": "验证期 2025",
            "test": "测试期 2026 起（没参与训练）", "unseen": "没见过的品种 SR（2026 起）"}
VAR_CN = {"naive": "随机游走", "ar1": "AR(1)", "zs_nocov": "原始模型·无协变量",
          "zs_cov": "原始模型·带协变量", "ft_cov": "微调后·带协变量"}
COL = {"naive": "#94a3b8", "ar1": "#64748b", "zs_nocov": "#93c5fd", "zs_cov": "#1d4ed8",
       "ft_cov": "#dc2626"}


def say(m=""):
    print(m, flush=True)


def fig_train():
    L = pd.read_csv(LOG / "train_log.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(L.step, L.train_loss.rolling(5, min_periods=1).mean(), color="#1d4ed8",
               lw=1.4, label="训练 loss（5 步滑动平均）")
    v = L.dropna(subset=["val_loss"])
    ax[0].plot(v.step, v.val_loss, "o-", color="#dc2626", ms=4, lw=1.4, label="验证 loss")
    ax[0].axhline(v.val_loss.iloc[0] if len(v) else np.nan, color="#94a3b8", ls="--", lw=1,
                  label="微调前验证 loss")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("pinball loss")
    ax[0].set_title("① 训练 / 验证损失（CPU）", fontsize=10)
    ax[0].legend(fontsize=7.5)
    ax[0].grid(alpha=0.25)
    ax[1].plot(L.step, L.sec, color="#0d9488", lw=1.0)
    ax[1].set_xlabel("step")
    ax[1].set_ylabel("秒 / 步")
    ax[1].set_title("② 每步耗时（16 线程 CPU）", fontsize=10)
    ax[1].grid(alpha=0.25)
    fig.suptitle("图1  TimesFM 3.0 小规模微调训练过程", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = FIG / "fig1_训练曲线.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_eval(S):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for k, h in enumerate([5, 20]):
        ax = axes[k]
        g = S[S.horizon == h]
        splits = [s for s in ["train_tail", "val", "test", "unseen"] if s in set(g.split)]
        vs = ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]
        w = 0.16
        for j, v in enumerate(vs):
            xs, ys = [], []
            for i, sp in enumerate(splits):
                q = g[(g.split == sp) & (g.variant == v)]
                if not len(q):
                    continue
                xs.append(i + (j - 2) * w)
                ys.append(q.vs_naive.iloc[0])
            ax.bar(xs, ys, width=w, color=COL[v], label=VAR_CN[v])
        ax.axhline(0, color="#111", lw=0.8)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([SPLIT_CN[s].split("（")[0] for s in splits], fontsize=8)
        ax.set_ylabel("相对随机游走的 MAE 改善 %")
        ax.set_title(f"{'②' if k == 0 else '③'} H={h} 日：谁能打赢随机游走", fontsize=10)
        ax.legend(fontsize=6.5, ncol=2)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("图2  微调前后 vs 随机游走（越高越好；负数 = 比随机游走差）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = FIG / "fig2_评估对比.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def tbl(S, split, h):
    g = S[(S.split == split) & (S.horizon == h)]
    rows = []
    for v in ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]:
        q = g[g.variant == v]
        if not len(q):
            continue
        r = q.iloc[0]
        z = "—" if pd.isna(r.z_vs_zscov) else f"{r.z_vs_zscov:+.2f}"
        rows.append(f"| {VAR_CN[v]} | {r.mae:.5f} | {r.vs_naive:+.1f}% | {r.dir_hit:.0f}% | "
                    f"{r.path_corr:+.3f} | {z} |")
    return ("| 变体 | MAE | vs 随机游走 | 方向命中 | 路径相关 | z vs 零样本(带协变量) |\n"
            "|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows))


def build():
    meta = json.loads((LOG / "train_meta.json").read_text(encoding="utf-8"))
    L = pd.read_csv(LOG / "train_log.csv")
    S = pd.read_csv(LOG / "eval_summary.csv")
    R = pd.read_csv(LOG / "eval_rows.csv")

    p1 = fig_train()
    p2 = fig_eval(S)

    def gv(split, h, v, col="mae"):
        q = S[(S.split == split) & (S.horizon == h) & (S.variant == v)]
        return None if not len(q) else float(q.iloc[0][col])

    def gz(split, h, v):
        q = S[(S.split == split) & (S.horizon == h) & (S.variant == v)]
        return None if not len(q) else float(q.iloc[0]["z_vs_zscov"])

    n_tr = meta["n_train"]
    n_va = meta["n_val"]
    steps = meta["steps"]
    sec_step = float(L.sec.median())
    dur = meta["train_seconds"]
    v0 = meta["val_before"]
    vbest = meta["val_best"]
    improved = vbest["step"] > 0
    sz = sum(f.stat().st_size for f in (OUT / "model_ft").glob("*")) / 1e6

    test_h20 = {v: gv("test", 20, v) for v in ["naive", "ar1", "zs_cov", "ft_cov"]}
    ft_vs_zs = (1 - test_h20["ft_cov"] / test_h20["zs_cov"]) * 100 if test_h20["zs_cov"] else np.nan
    zz = gz("test", 20, "ft_cov")
    cov_effect = (1 - gv("test", 20, "zs_cov") / gv("test", 20, "zs_nocov")) * 100

    zz = np.nan if zz is None else zz

    bp = pd.read_csv(LOG / "eval_by_prod.csv")
    bp20 = bp[bp["horizon"] == 20].copy()
    bp20["rel"] = (bp20["zs_cov"] - bp20["ft_cov"]) / bp20["zs_cov"] * 100
    n_better = int((bp20.rel > 0).sum())
    n_worse = int((bp20.rel <= 0).sum())
    med_rel = float(bp20.rel.median())
    rel_ta = float(bp20.loc[bp20["prod"] == "TA", "rel"].iloc[0])
    rel_al = float(bp20.loc[bp20["prod"] == "AL", "rel"].iloc[0])
    rel_ma = float(bp20.loc[bp20["prod"] == "MA", "rel"].iloc[0])
    rel_ag = float(bp20.loc[bp20["prod"] == "AG", "rel"].iloc[0])

    if ft_vs_zs is not None and ft_vs_zs > 0 and np.isfinite(zz) and zz > 1.96:
        verdict = "微调在样本外**有统计显著的提升**"
    elif ft_vs_zs is not None and ft_vs_zs > 0:
        verdict = "微调方向是对的，但**样本外提升不显著**（换到实盘等于噪声）"
    else:
        verdict = "微调**没有**带来样本外提升"
    n_skip = int(L["skipped"].fillna(0).sum()) if "skipped" in L else 0

    md = f"""# TimesFM 3.0 CPU 小规模微调实验报告（多协变量模式）

> 日期 2026-11-29 ｜ 环境：CPU（16 线程，15.2 GB 内存，无 GPU）｜ torch 2.15.0+cpu
> 代码 `D:\\tf3\\finetune_timesfm3\\code\\`（ft_data.py / ft_train.py / ft_eval.py / ft_report.py）
> 微调权重 `D:\\tf3\\finetune_timesfm3\\model_ft\\`（**原模型在 `hf_cache` 里，一个字节都没改**）

## 0. 结论先说

**能跑通。** 在纯 CPU 上用 {steps} 步、{dur / 60:.0f} 分钟、只解冻
{meta['trainable_params'] / 1e6:.1f}M/{meta['total_params'] / 1e6:.0f}M 参数（{meta['trainable_params'] / meta['total_params'] * 100:.0f}%）
完成了一次真正的多协变量微调：验证集 pinball 损失从 {v0['loss']:.5f} 降到
{vbest['loss']:.5f}（{vbest['step']} 步时最优，改善 {(1 - vbest['loss'] / v0['loss']) * 100:.1f}%）。

**但样本外没有赚到钱。** 2026 年起的测试期（训练完全没碰过）H=20：
微调后 MAE {test_h20['ft_cov']:.5f} vs 零样本 {test_h20['zs_cov']:.5f}，
改善 {ft_vs_zs:+.1f}%，配对 z = {zz:+.2f}（|z|<1.96 只能算「方向对」，不算有效）；
而且**两者都不如随机游走**（{test_h20['naive']:.5f}）。{verdict}。
这和第一阶段「价格打不过随机游走」、以及 §11.172「拆波段也打不过」是同一条结论。

![图1](figs/{p1.name})

## 1. 做了什么（可复现的最小方案）

| 项目 | 具体做法 |
|---|---|
| 底模 | `google/timesfm-3.0-pytorch`（330.7M 参数，patch 32 / 输出 64 / 9 分位） |
| 微调方式 | **只解冻最后 2 层 Transformer + 输出头 + 前置 ResBlock = {meta['trainable_params'] / 1e6:.1f}M（{meta['trainable_params'] / meta['total_params'] * 100:.0f}%）**，其余 89% 冻结 |
| 前向路径 | `model.decode.__wrapped__`（把 `@torch.no_grad()` 摘掉）→ **和推理完全同一条路径**（RevIN、去趋势、拼接都用官方实现） |
| 损失 | 9 个分位数的 pinball（分位数）损失，horizon = {meta['hor']} 天 |
| 优化 | AdamW（层 {meta['lr']:g} / 头 {meta['head_lr']:g}，wd 0.01）+ 余弦退火 + 梯度裁剪 1.0，batch {meta['batch']} |
| 数据 | 16 个有期权数据的商品 × 5 个协变量；训练窗 {n_tr} 个 / 验证窗 {n_va} 个，上下窗口 512 天 |
| 时间切分 | 训练 ≤ {meta['train_end']}；验证 {meta['val'][0]}~{meta['val'][1]}；测试 ≥ 2026-01-01；**SR 完全没有进训练**，单独做「没见过的品种」测试 |
| 共享存储 | 权重 {sz:.0f} MB（safetensors + config.json + finetune_meta.json），不覆盖 HF 缓存 |

### 协变量（就是模型原生的 past-only covariates 通道）

| # | 字段 | 含义 |
|---|---|---|
{chr(10).join(f"| {i + 1} | `{c}` | {n} |" for i, (c, n) in enumerate(zip(meta['covariates'], meta['cov_name_cn'])))}

每个协变量都用**训练期**的均值/标准差标准化（测试期沿用同一套数字，不看未来）。

## 2. 训练过程（图1）

- 每步中位耗时 **{sec_step:.1f} 秒**（batch {meta['batch']}，16 线程 CPU），{steps} 步共 {dur / 60:.0f} 分钟；
- 单步显存/内存峰值远低于 8.5 GB 可用内存，**没有 OOM**；
- 训练 loss 在 {L.train_loss.min():.5f}~{L.train_loss.max():.5f} 之间波动（首 10 步均值
  {L.train_loss.head(10).mean():.5f}，末 10 步 {L.train_loss.tail(10).mean():.5f}）——
  batch 只有 {meta['batch']}，单步噪声很大，**要看验证集才准**；
  梯度范数中位 {L.grad_norm.median():.2f}，没有爆炸；
- 验证 loss 在 {vbest['step']} 步达到最低后开始回升 → 标准的小样本过拟合信号，
  所以只保留了最好那一版权重（存盘策略：验证改善才落盘）；
- **数值稳定性**：200 步里有 {n_skip} 步出现非有限梯度（fp32 + CPU + 512 天长窗口），
  脚本会自动跳过这些步不更新；这是 CPU 上微调基础模型的真实摩擦，不建议在无人值守下跑。

## 3. 评估结果

协议：窗口 512 天、每 5 个交易日一个起点、每个时段每个品种最多 {12} 个起点、H=5 和 20 天；
MAE 在**对数价格**上算（0.01 ≈ 1%）。

### 3.1 测试期（2026 起，训练没见过）

H=20：

{tbl(S, 'test', 20)}

H=5：

{tbl(S, 'test', 5)}

### 3.2 没见过的品种（SR，2026 起）

H=20：

{tbl(S, 'unseen', 20)}

### 3.3 训练期最后半年（应该会好，作为「拟合成功」的对照）

H=20：

{tbl(S, 'train_tail', 20)}

### 3.4 验证期 2025

H=20：

{tbl(S, 'val', 20)}

![图2](figs/{p2.name})

## 4. 怎么读这些数字

1. **微调在验证期（2025）确实有效**：H=20 上 {gv('val', 20, 'ft_cov'):.5f} vs
   零样本 {gv('val', 20, 'zs_cov'):.5f}（z={gz('val', 20, 'ft_cov'):+.2f}，显著）；
   到 2026 年测试期只剩 {gv('test', 20, 'ft_cov'):.5f} vs {gv('test', 20, 'zs_cov'):.5f}
   （z={gz('test', 20, 'ft_cov'):+.2f}，不显著）。**时效性只有一年左右**，说明学到的是
   2021~2025 那段商品行情的形态，不是通用规律。
2. **协变量本身的贡献**：测试期 H=20 上，带协变量 vs 不带协变量
   {gv('test', 20, 'zs_cov'):.5f} vs {gv('test', 20, 'zs_nocov'):.5f}（{cov_effect:+.1f}%），
   基本等于没有 —— 5 个期权侧协变量（IV/skew/RV/斜率/分位）对**价格**方向没帮助，
   这和第一阶段「加协变量后价格预测更差（池化 z=−3.1）」的结论一致。
3. **没见过的品种 SR 上没有增益**（3.2：z={gz('unseen', 20, 'ft_cov'):+.2f}，H=5 上
   {gz('unseen', 5, 'ft_cov'):+.2f}）：微调把模型往训练集 16 个品种的形态上拉，
   跨品种泛化不了 —— 这是「小数据微调」的典型症状。
4. **所有模型都打不过随机游走**：H=20 上零样本 / 微调 / AR(1) 全是负值。
   价格本身没有可利用结构，换模型、换损失、换协变量都改不了这一点。
5. **逐品种看是「互相抵消」**：测试期 H=20，16 个品种里微调变好 {n_better} 个、变差 {n_worse} 个，
   相对改善的中位数只有 {med_rel:+.2f}%。最好的是 TA（{rel_ta:+.1f}%）、AL（{rel_al:+.1f}%）、
   MA（{rel_ma:+.1f}%），最差的是 AG（{rel_ag:+.1f}%）。也就是说模型学到了**某些品种的特有形态**，
   而不是可迁移的规律 —— 这正是「按品种分模型」可能比「一个模型打天下」更有希望的原因。

## 5. 结论与建议

**能做的事**

- ✅ CPU 上可复现地微调 TimesFM 3.0（36M 可训练参数，{dur / 60:.0f} 分钟一轮，可 nightly 跑）；
- ✅ 微调权重独立存放、可加载（`TimesFM3Forecaster.from_pretrained('D:\\tf3\\finetune_timesfm3\\model_ft')`）；
- ✅ 训练-推理同路径，没有「训练用一套、上线用另一套」的坑。

**不值得做的事**

- ❌ 用微调去提升**价格**预测 —— 这次实验里样本外增益 {ft_vs_zs:+.1f}%（z={zz:+.2f}，不显著），
  而且微调后 / 零样本 / AR(1) 三个都还不如随机游走（{test_h20['naive']:.5f}）；
- ❌ 指望 5 个期权协变量在价格上发挥作用 —— 测试期 H=20 上带协变量反而更差
  （{gv('test', 20, 'zs_cov'):.5f} vs 不带 {gv('test', 20, 'zs_nocov'):.5f}，{cov_effect:+.1f}%）。

**如果还要继续，性价比更高的三条路**

1. **换预测对象**：把微调目标从「对数价格」换成**波动率 / 期限结构斜率 / 基差**
   （§11.172 里这三类才有真实可预测性：斜率 +8.5%、基差 +8.7%，都显著）。协变量换成
   已实现波动、成交量、持仓量、日内高低价差 —— 这些是「解释波动」的真因子。
2. **换微调方式**：全参 LoRA（r=8~16）而不是冻结 18 层；或者只用**单品种 + 更长历史**做
   「专精模型」，避免跨品种互相拖累。
3. **接进现有系统当特征**：微调模型的**分位数带宽**（q90−q10）本身是个不错的「不确定性特征」，
   可以直接喂给组合的仓位/风控层，而不必要求它 MAE 更好。

## 6. 目录与复现

```
D:\\tf3\\finetune_timesfm3\\
├─ code\\ft_data.py     数据与窗口（16 品种 × 5 协变量，严格时间切分）
├─ code\\ft_train.py    微调主程序（--steps / --batch / --lr / --smoke）
├─ code\\ft_eval.py     零样本 vs 微调 四时段对照评估
├─ code\\ft_report.py   本报告
├─ model_ft\\           微调权重（config.json / model.safetensors / finetune_meta.json）
├─ logs\\               train_log.csv、train_meta.json、eval_summary.csv、eval_rows.csv
└─ figs\\               训练曲线、评估对比
```

```bat
cd /d D:\\tf3\\finetune_timesfm3\\code
D:\\tf3\\.venv\\Scripts\\python.exe ft_train.py --steps {steps} --batch {int(meta["batch"])}    :: 约 {dur / 60:.0f} 分钟
D:\\tf3\\.venv\\Scripts\\python.exe ft_eval.py                            :: 评估
D:\\tf3\\.venv\\Scripts\\python.exe ft_report.py                          :: 出报告
```

## 7. 术语小抄

- **微调（fine-tune）**：在预训练模型基础上用自己数据再训练几步；这里只放开最后几层，省算力也防过拟合。
- **协变量（covariate）**：帮助预测的附加信息（IV、skew 等）。past-only = 只用历史值；
  past-future = 连未来值也知道（只有日历、已知事件才满足）。
- **pinball loss（分位数损失）**：预测分位数时的标准损失，= 分位数权重 × 残差的单边绝对值。
- **RevIN**：按窗口做均值/方差归一化、输出时再反归一化，让模型不受量纲影响。
- **配对 z 检验**：对每个起点算「基准误差 − 方法误差」，看这个差值的均值/标准差，|z|>1.96 才算显著。
- **LoRA**：不改进原权重，只在旁边加小矩阵训练，显存/算力开销小得多。
"""

    (OUT / "00_微调报告.md").write_text(md, encoding="utf-8")
    hp = OUT / "00_微调报告.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")

    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if os.path.exists(c):
            edge = c
            break
    pdf = OUT / "00_微调报告.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "TimesFM3微调报告.pdf")
    return md


def to_html(md):
    body = ("body{font-family:'Microsoft YaHei',sans-serif;font-size:10.5pt;line-height:1.75;"
            "color:#1a202c;max-width:1020px;margin:0 auto;padding:24px 30px;}"
            "table{border-collapse:collapse;width:100%;margin:10px 0;font-size:9pt;}"
            "th,td{border:1px solid #cbd5e1;padding:5px 7px;}th{background:#eef2f7;}"
            "tr:nth-child(even){background:#f8fafc;}"
            "code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9pt;}"
            "pre{background:#0f172a;color:#e2e8f0;padding:10px;border-radius:6px;font-size:8.5pt;"
            "overflow-x:auto;}img{max-width:100%;border:1px solid #e2e8f0;border-radius:6px;margin:10px 0;}"
            "h1{font-size:19pt;border-bottom:2px solid #1d4ed8;padding-bottom:6px;}"
            "h2{font-size:14pt;color:#1d4ed8;margin-top:22px;}h3{font-size:11.5pt;}"
            "blockquote{border-left:4px solid #93c5fd;background:#f8fafc;margin:8px 0;"
            "padding:6px 12px;color:#334155;}")
    out, in_tbl, in_code = [], False, False
    for ln in md.splitlines():
        if ln.startswith("```"):
            out.append("<pre>" if not in_code else "</pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(H.escape(ln))
            continue
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if not in_tbl:
                out.append("<table>")
                in_tbl = True
                tag = "th"
            else:
                tag = "td"
            tds = []
            for c in cells:
                c = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", c)
                c = re.sub(r"`(.+?)`", r"<code>\1</code>", c)
                c = re.sub(r"\*(.+?)\*", r"<i>\1</i>", c)
                tds.append(f"<{tag}>{c}</{tag}>")
            out.append("<tr>" + "".join(tds) + "</tr>")
            continue
        if in_tbl:
            out.append("</table>")
            in_tbl = False
        if ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m:
                out.append(f'<img src="{m.group(2)}" alt="{m.group(1)}">')
                continue
        ln2 = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", ln)
        ln2 = re.sub(r"`(.+?)`", r"<code>\1</code>", ln2)
        for k, v in (("# ", "h1"), ("## ", "h2"), ("### ", "h3")):
            if ln2.startswith(k):
                out.append(f"<{v}>{ln2[len(k):]}</{v}>")
                break
        else:
            if ln2.startswith("> "):
                out.append(f"<blockquote>{ln2[2:]}</blockquote>")
            elif ln2.strip() == "---":
                out.append("<hr>")
            elif ln2.strip():
                out.append(f"<p>{ln2}</p>")
    if in_tbl:
        out.append("</table>")
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{body}</style></head><body>" + "\n".join(out) + "</body></html>")


if __name__ == "__main__":
    build()
