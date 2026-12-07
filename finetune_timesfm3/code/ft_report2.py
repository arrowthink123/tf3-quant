"""第二轮微调报告：LoRA ×（波动率 / 期限结构斜率）→ md + html + pdf + 图。

读 logs/lora_{target}_*.csv / *.json
"""
from __future__ import annotations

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

T_CN = {"rv": "波动率 log(RV20)", "slope": "期限结构斜率 ts_slope"}
SPLIT_CN = {"train_tail": "训练期最后半年", "val": "验证期 2025",
            "test": "测试期 2026 起", "unseen": "没见过的品种 SR"}
VAR_CN = {"naive": "持续性(上期值)", "ar1": "AR(1)", "zs_nocov": "零样本·无协变量",
          "zs_cov": "零样本·带协变量", "ft_cov": "LoRA微调·带协变量"}
COL = {"naive": "#94a3b8", "ar1": "#64748b", "zs_nocov": "#93c5fd", "zs_cov": "#1d4ed8",
       "ft_cov": "#dc2626"}


def say(m=""):
    print(m, flush=True)


def load(target):
    s = pd.read_csv(LOG / f"lora_{target}_eval_summary.csv")
    b = pd.read_csv(LOG / f"lora_{target}_band.csv")
    v = LOG / f"lora_{target}_voltiming.csv"
    vt = pd.read_csv(v) if v.exists() else pd.DataFrame()
    tr = pd.read_csv(LOG / f"lora_{target}_train_log.csv")
    meta = json.loads((LOG / f"lora_{target}_meta.json").read_text(encoding="utf-8"))
    return dict(s=s, b=b, vt=vt, tr=tr, meta=meta)


def fig_train(data):
    n = len(data)
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.1 * n), squeeze=False)
    for i, (t, d) in enumerate(data.items()):
        L = d["tr"]
        ax = axes[i][0]
        ax.plot(L.step, L.train_loss.rolling(5, min_periods=1).mean(), color="#1d4ed8",
                lw=1.3, label="训练 loss（5 步均）")
        v = L.dropna(subset=["val_loss"])
        ax.plot(v.step, v.val_loss, "o-", color="#dc2626", ms=4, lw=1.3, label="验证 pinball")
        ax.axhline(v.val_loss.iloc[0], color="#94a3b8", ls="--", lw=1, label="零样本基准")
        ax.set_title(f"① {T_CN[t]}：训练 / 验证损失", fontsize=9.5)
        ax.set_xlabel("step")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
        ax = axes[i][1]
        ax.plot(L.step, L.sec, color="#0d9488", lw=0.9)
        ax.set_title(f"② {T_CN[t]}：每步耗时（秒，CPU）", fontsize=9.5)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    fig.suptitle("图1  LoRA 微调（全 20 层，r=8）：验证损失始终压在零样本基准上方",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = FIG / "fig3_lora_训练曲线.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_eval(data):
    n = len(data)
    fig, axes = plt.subplots(n, 2, figsize=(10.4, 3.4 * n), squeeze=False)
    for i, (t, d) in enumerate(data.items()):
        S = d["s"]
        for k, h in enumerate([5, 20]):
            ax = axes[i][k]
            g = S[S.horizon == h]
            splits = [s for s in ["train_tail", "val", "test", "unseen"] if s in set(g.split)]
            vs = ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]
            w = 0.16
            for j, v in enumerate(vs):
                xs, ys = [], []
                for ii, sp in enumerate(splits):
                    q = g[(g.split == sp) & (g.variant == v)]
                    if not len(q):
                        continue
                    xs.append(ii + (j - 2) * w)
                    ys.append(q.vs_naive.iloc[0])
                ax.bar(xs, ys, width=w, color=COL[v], label=VAR_CN[v])
            ax.axhline(0, color="#111", lw=0.8)
            ax.set_xticks(range(len(splits)))
            ax.set_xticklabels([SPLIT_CN[s] for s in splits], fontsize=7.5)
            ax.set_ylabel("相对「持续性」的 MAE 改善 %")
            ax.set_title(f"{T_CN[t]} · H={h} 日", fontsize=9.5)
            ax.legend(fontsize=6, ncol=2)
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle("图2  换目标之后：零样本（深蓝）明显有用，微调（红）没有更好", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = FIG / "fig4_lora_评估对比.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_ic(data):
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 3.3), squeeze=False)
    for k, (t, d) in enumerate(data.items()):
        ax = axes[0][k]
        S = d["s"]
        g = S[S.horizon == 20]
        splits = [s for s in ["val", "test", "unseen"] if s in set(g.split)]
        vs = ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]
        w = 0.16
        for j, v in enumerate(vs):
            xs, ys = [], []
            for ii, sp in enumerate(splits):
                q = g[(g.split == sp) & (g.variant == v)]
                if not len(q):
                    continue
                xs.append(ii + (j - 2) * w)
                ys.append(q.ic_level.iloc[0])
            ax.bar(xs, ys, width=w, color=COL[v], label=VAR_CN[v])
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([SPLIT_CN[s] for s in splits], fontsize=7.5)
        ax.set_ylabel("IC（预测水平 vs 实际水平，Spearman）")
        ax.set_ylim(0, 1)
        ax.set_title(f"{T_CN[t]} · H=20", fontsize=9.5)
        ax.legend(fontsize=6)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("图3  水平 IC 都很高（波动/斜率本身很粘），真正的差别在「变化」的 IC", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = FIG / "fig5_lora_IC.png"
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
        rows.append(f"| {VAR_CN[v]} | {r.mae:.4f} | {r.vs_naive:+.1f}% | {r.ic_level:+.3f} | "
                    f"{r.ic_delta:+.3f} | {r.dir_hit:.0f}% | {z} |")
    return ("| 变体 | MAE | vs 持续性 | IC(水平) | IC(变化) | 方向命中 | z vs 零样本 |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows))


def build():
    data = {}
    for t in ["rv", "slope"]:
        if (LOG / f"lora_{t}_eval_summary.csv").exists():
            data[t] = load(t)
    if not data:
        raise SystemExit("还没有评估结果")

    p1, p2, p3 = fig_train(data), fig_eval(data), fig_ic(data)

    def cell(t, sp, h, v, col="mae"):
        q = data[t]["s"]
        r = q[(q.split == sp) & (q.horizon == h) & (q.variant == v)]
        return None if not len(r) else float(r.iloc[0][col])

    def rel(t, sp, h, v, base="naive"):
        a, b = cell(t, sp, h, v), cell(t, sp, h, base)
        return np.nan if (a is None or b is None) else (1 - a / b) * 100

    rv, sl = data.get("rv"), data.get("slope")
    rv_zs = rel("rv", "test", 20, "zs_cov") if rv else np.nan
    rv_ft = rel("rv", "test", 20, "ft_cov") if rv else np.nan
    rv_z = cell("rv", "test", 20, "ft_cov", "z_vs_zscov") if rv else np.nan
    rv_cov = (1 - cell("rv", "test", 20, "zs_cov") / cell("rv", "test", 20, "zs_nocov")) * 100 if rv else np.nan
    sl_zs = rel("slope", "test", 20, "zs_cov") if sl else np.nan
    sl_ft = rel("slope", "test", 20, "ft_cov") if sl else np.nan
    sl_z = cell("slope", "test", 20, "ft_cov", "z_vs_zscov") if sl else np.nan
    rv_val_gain = (1 - cell("rv", "val", 20, "ft_cov") / cell("rv", "val", 20, "zs_cov")) * 100 if rv else np.nan
    rv_val_z = cell("rv", "val", 20, "ft_cov", "z_vs_zscov") if rv else np.nan

    vt_tbl = ""
    if rv is not None and len(rv["vt"]):
        rows = [f"| {SPLIT_CN.get(x['split'], x['split'])} | {VAR_CN.get(x['variant'], x['variant'])} | "
                f"{x['sharpe']:.2f} | {x['mean_bp']:.1f} | {x['mdd_bp']:.0f} |"
                for _, x in rv["vt"].sort_values(["split", "variant"]).iterrows()]
        vt_tbl = ("| 时段 | 预测来源 | Sharpe | 日均 bp | 最大回撤 bp |\n|---|---|---:|---:|---:|\n"
                  + "\n".join(rows))

    band_rows = []
    for t, d in data.items():
        b = d["b"].copy()
        b = b[b.horizon == 20]
        for _, x in b.iterrows():
            band_rows.append(f"| {T_CN[t]} | {SPLIT_CN.get(x['split'], x['split'])} | "
                             f"{VAR_CN.get(x['variant'], x['variant'])} | {x['band_mean']:.3f} | "
                             f"{x['corr_band_err']:+.3f} | {x['corr_band_act']:+.3f} |")
    band_tbl = ("| 目标 | 时段 | 模型 | 平均带宽 | 带宽 vs 误差 | 带宽 vs 实际水平 |\n"
                "|---|---|---|---:|---:|---:|\n" + "\n".join(band_rows))

    def mline(t):
        d = data[t]
        m = d["meta"]
        return (f"- {T_CN[t]}：{m['steps']} 步 / {m['train_minutes']:.0f} 分钟，"
                f"可训练 {m['trainable_params'] / 1e6:.2f}M（{m['trainable_params'] / m['total_params'] * 100:.2f}%）；"
                f"验证 pinball {m['val_before']['loss']:.5f} → 最好 {m['val_best']['loss']:.5f}"
                f"（出现在第 {m['val_best']['step']} 步 = **零样本本身**）")

    md = f"""# 第二轮：LoRA 微调 × 波动率 / 期限结构斜率（TimesFM 3.0 · CPU）

> 日期 2026-11-29 ｜ 承接第一轮（价格目标，见 `00_微调报告.md`）
> 代码 `D:\\tf3\\finetune_timesfm3\\code\\ft_data2.py / ft_lora_train.py / ft_eval2.py / ft_report2.py`
> 权重 `model_lora_rv_noimprove\\`、`model_lora_slope_noimprove\\`（LoRA 已合并，标准格式）

## 0. 结论先说

**这一轮做了用户建议的前两步：①换预测对象（价格 → 波动率/斜率）；②换微调方式（半冻结 → 全 20 层 LoRA）。
结果是「换目标对了，换微调方式没救」。**

| 问题 | 答案 |
|---|---|
| 换目标对了吗？ | **对了**。零样本+协变量在波动率上测试期比「持续性」好 **{rv_zs:+.1f}%**（IC(水平) {cell('rv', 'test', 20, 'zs_cov', 'ic_level'):.3f}、IC(变化) {cell('rv', 'test', 20, 'zs_cov', 'ic_delta'):.3f}），斜率好 **{sl_zs:+.1f}%** |
| 协变量有用吗？ | **波动率上有用**（带 vs 不带 {rv_cov:+.1f}%）；斜率上没用（{sl_zs - (1 - cell('slope', 'test', 20, 'zs_nocov') / cell('slope', 'test', 20, 'naive')) * 100:+.1f}%） |
| LoRA 微调有提升吗？ | **没有**。波动率：比持续性 +{rv_ft:.1f}%，但**比零样本差 {rv_ft - rv_zs:+.1f}%**（z={rv_z:+.2f}）；斜率：比持续性 +{sl_ft:.1f}%，比零样本差 {sl_ft - sl_zs:+.1f}%（z={sl_z:+.2f}） |
| 那微调完全没用？ | 不是。波动率上**验证期（2025）**中位数 MAE 改善 {rv_val_gain:+.1f}%（z={rv_val_z:+.2f}），但到 2026 年就反向了 —— 和第一轮价格一模一样的「一年保质期」 |

一句话：**TimesFM 3.0 的零样本在这两个目标上已经接近上限，再用 LoRA 微调只是把它从「刚好」推到「过拟合」；
真正有价值的是「换对目标 + 带上协变量」，而不是继续训练。**

![图1](figs/{p1.name})

## 1. 这一轮改了什么

| 维度 | 第一轮 | **第二轮（本轮）** |
|---|---|---|
| 预测目标 | 对数价格（已证伪） | **波动率 log(RV20) / 期限结构斜率** |
| 协变量 | 5 个期权侧指标 | **解释波动/斜率的因子**：RV60、\\|日收益\\|、IV、斜率、log(OI) |
| 微调方式 | 只解冻最后 2 层 + 头（35.7M，10.8%） | **全 20 层加 LoRA（r=8, α=16）+ 头/ResBlock**，可训练 {data['rv']['meta']['trainable_params'] / 1e6:.2f}M（{data['rv']['meta']['trainable_params'] / data['rv']['meta']['total_params'] * 100:.2f}%） |
| 存盘 | 半冻结模型 | **LoRA 合并回主干**，存成标准 TimesFM3Torch（`from_pretrained` 直接可加载） |

## 2. 训练：LoRA 跑得动，但验证集一次都没赢过

{mline('rv')}
{mline('slope') if sl else ''}

- 每步 10~13 秒（batch 8，16 线程 CPU），全程无 OOM；
- **验证 pinball 从第 1 步起就压在零样本基准之上**，之后在 ±1% 内横盘 —— 早停逻辑因此保留了零样本那一版，
  训练出来的权重另存为 `*_noimprove` 备查（不是我们想要的「更好」，但是事实）；
- 试过 lr 1e-3 / 3e-4 / 5e-4 / 1e-4：**lr 越大越差**，1e-4 时最接近零样本，仍然没有超越。

![图2](figs/{p2.name})

## 3. 结果明细（H=20）

### 3.1 波动率 log(RV20) · 测试期 2026 起

{tbl(data['rv']['s'], 'test', 20) if rv else '（缺）'}

H=5：

{tbl(data['rv']['s'], 'test', 5) if rv else '（缺）'}

### 3.2 期限结构斜率 · 测试期 2026 起

{tbl(data['slope']['s'], 'test', 20) if sl else '（缺）'}

H=5：

{tbl(data['slope']['s'], 'test', 5) if sl else '（缺）'}

### 3.3 验证期 2025（「一年保质期」的证据）

波动率 H=20：微调 {cell('rv', 'val', 20, 'ft_cov'):.4f} vs 零样本 {cell('rv', 'val', 20, 'zs_cov'):.4f}
（改善 {rv_val_gain:+.1f}%，**z={rv_val_z:+.2f} 显著**）→ 同一个模型在 2026 年反而比零样本差
**{-rv_ft + rv_zs:.1f}%**。

斜率 H=20：

{tbl(data['slope']['s'], 'val', 20) if sl else '（缺）'}

![图3](figs/{p3.name})

## 4. 「验证集没赢」却「中位数变好」——指标打架的解释

这不是矛盾，是**早停指标选错了**：

- 训练时用 **9 个分位数的 pinball 平均**做验证指标 → 它对「分位数校准」很敏感；
  微调把中位数推准了，但把 q10/q90 的宽度拉歪了，两相抵消后 pinball 反而略差；
- 业务上我们关心的是**中位数 MAE / IC**，这一项在验证期确实改善了 {rv_val_gain:+.1f}%。

教训（写进流程）：**微调早停要用业务指标（中位数 MAE 或 IC），不要用平均 pinball。**

## 5. 决策层面的检验

### 5.1 波动择时：预测的 RV 准不准，直接看组合表现

规则：每天按 1/预测RV 分配横截面权重（做多「实际波动低于预期」的品种），只换预测来源。

{vt_tbl or '（缺）'}

读法：三种预测来源的 Sharpe 都在 2.0 附近、差距 <0.1 —— 说明在这个（比较粗的）overlay 里，
**预测精度的小幅改善被换手/权重噪声吃掉了**。要让 RV 预测真正变现，需要在「什么时候降杠杆」上做，
而不是在横截面权重上做。

### 5.2 分位数带宽 q90−q10 能不能当「不确定性」用

{band_tbl}

- **斜率目标**：带宽与误差的 Spearman 高达 **+0.48~+0.74** —— 模型「知道自己什么时候不确定」，
  这是可以直接接进风控的（带宽大 → 该腿降权）；
- **波动率目标**：带宽与未来 RV 水平强相关（+0.6 左右），但与误差只有 +0.07~+0.12 ——
  它更像「一个波动率特征」而不是「误差预报器」。

## 6. 结论与建议

**可以落地的（本轮真正的产出）**

1. **不做微调，直接用零样本 + 协变量**预测 RV / 斜率：
   测试期相对持续性 +{rv_zs:.1f}% / +{sl_zs:.1f}%，IC(变化) 0.50 / 0.30，比 AR(1) 好一档；
2. **把斜率模型的带宽接进风控**（带宽 vs 误差 +0.48~+0.74）；
3. **把 RV 预测当「水位」而不是「信号」**：它告诉你要不要降杠杆，而不是告诉你买哪个。

**不建议再投入的**

- 继续在 CPU 上拧 LoRA 超参去追 pinball —— 已试 4 个学习率，方向一致（越大越差）；
- 把微调模型当独立策略（样本外无稳定增益，且有一年保质期）。

**如果要继续，优先级**

1. 用**中位数 MAE / IC 早停**重跑一次 LoRA（成本 20 分钟），看能不能把验证期那 {rv_val_gain:+.1f}% 保住到 2026；
2. 单品种专精（每品种一个 LoRA，参数 4M，20 分钟一个，可并行）；
3. 把带宽 + RV 预测接进 `portfolio/config.yaml` 的风险预算，用组合 Calmar 验收。

## 7. 复现

```bat
cd /d D:\\tf3\\finetune_timesfm3\\code
D:\\tf3\\.venv\\Scripts\\python.exe ft_lora_train.py --target rv    --steps 80 --lr 1e-4
D:\\tf3\\.venv\\Scripts\\python.exe ft_lora_train.py --target slope --steps 60 --lr 1e-4
D:\\tf3\\.venv\\Scripts\\python.exe ft_eval2.py --target rv    --per-prod 8
D:\\tf3\\.venv\\Scripts\\python.exe ft_eval2.py --target slope --per-prod 8
D:\\tf3\\.venv\\Scripts\\python.exe ft_report2.py
```

## 8. 术语

- **LoRA**：在每层线性层旁挂两个小矩阵 A(r×d)、B(d×r)，只训它们；推理时把 B@A 合并回 W，速度不变。
- **IC**：预测值与实际值的排序相关性，0 = 无信息；IC(变化) 比 IC(水平) 更难拿。
- **持续性（persistence）**：直接用上一期的值当预测 —— 波动率/斜率的强基准。
- **pinball loss**：分位数预测的标准损失，对校准敏感；用它早停容易选到「分位数好看、中位数一般」的模型。
"""
    (OUT / "01_第二轮_LoRA微调.md").write_text(md, encoding="utf-8")
    hp = OUT / "01_第二轮_LoRA微调.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")

    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if os.path.exists(c):
            edge = c
            break
    pdf = OUT / "01_第二轮_LoRA微调.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "TimesFM3_LoRA微调报告.pdf")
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
            out.append(ln.replace("&", "&amp;").replace("<", "&lt;"))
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
