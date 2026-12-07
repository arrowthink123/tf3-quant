"""大白话报告：第二轮微调（早停修正）+ 把预测接进组合（三个用法实测）→ md/html/pdf + 3 图。"""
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
FT = BASE / "finetune_timesfm3"
LOG = FT / "logs"
POUT = BASE / "portfolio" / "out"
FIG = FT / "figs"
FIG.mkdir(parents=True, exist_ok=True)

VAR_CN = {"naive": "上周期的值（最笨的预测）", "ar1": "AR(1)（简单自回归）",
          "zs_nocov": "原模型·不带协变量", "zs_cov": "原模型·带协变量",
          "ft_cov": "微调后·带协变量"}
SPLIT_CN = {"train_tail": "训练期末尾", "val": "2025 年", "test": "2026 年", "unseen": "没见过的品种"}
COL = {"naive": "#94a3b8", "ar1": "#64748b", "zs_nocov": "#93c5fd", "zs_cov": "#1d4ed8",
       "ft_cov": "#dc2626"}


def say(m=""):
    print(m, flush=True)


def fig_a(S):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, sp in enumerate(["val", "test"]):
        ax = axes[k]
        g = S[(S.split == sp) & (S.horizon == 20)]
        vs = ["naive", "ar1", "zs_nocov", "zs_cov", "ft_cov"]
        vals = [g[g.variant == v].vs_naive.iloc[0] for v in vs if len(g[g.variant == v])]
        names = [VAR_CN[v] for v in vs if len(g[g.variant == v])]
        b = ax.barh(range(len(vals)), vals, color=[COL[v] for v in vs if len(g[g.variant == v])])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(names, fontsize=8)
        ax.axvline(0, color="#111", lw=0.8)
        ax.set_xlabel("比「上周期的值」准多少 %（越高越好）")
        ax.set_title(f"{'① 2025 年（验证）' if sp == 'val' else '② 2026 年（真·样本外）'}"
                     f"：预测 20 天后的波动率", fontsize=9.5)
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(vals):
            ax.text(v + 0.2, i, f"{v:+.1f}%", va="center", fontsize=8)
    fig.suptitle("图1  改对「早停用什么指标」之后：2025 年微调确实更好，2026 年又反过来了", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = FIG / "fig6_大白话_A.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_b(eq, B):
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.5))
    a = ax[0]
    for k, c, lw in [("baseline", "#94a3b8", 1.4), ("B_带宽(k=0.8)", "#1d4ed8", 1.6)]:
        if k in eq.columns:
            a.plot(pd.to_datetime(eq.index), eq[k], color=c, lw=lw,
                   label={"baseline": "原组合（55/5/30/10）", "B_带宽(k=0.8)": "加上「看不懂就减套利」"}[k])
    a.set_title("① 净值曲线：谁更稳", fontsize=9.5)
    a.legend(fontsize=8)
    a.grid(alpha=0.25)

    a = ax[1]
    m = B.set_index("name")
    names = [n for n in ["baseline", "B_带宽(k=0.3)", "B_带宽降套利", "B_带宽(k=0.8)",
                         "A_RV仅卖方腿", "A_RV水位(全仓)"] if n in m.index]
    lab = {"baseline": "原组合", "B_带宽(k=0.3)": "带宽降套利 弱", "B_带宽降套利": "带宽降套利 中",
           "B_带宽(k=0.8)": "带宽降套利 强", "A_RV仅卖方腿": "波动预测降卖方",
           "A_RV水位(全仓)": "波动预测降全仓"}
    a.barh([lab[n] for n in names], [m.loc[n, "calmar"] for n in names],
           color=["#94a3b8"] + ["#1d4ed8" if n.startswith("B") else "#dc2626" for n in names[1:]])
    for i, n in enumerate(names):
        a.text(m.loc[n, "calmar"] + 0.01, i, f"{m.loc[n, 'calmar']:.2f}", va="center", fontsize=8)
    a.set_xlim(0, max(m.loc[names, "calmar"].max() * 1.2, 1.0))
    a.set_title("② Calmar（年化 ÷ 最大回撤，越高越好）", fontsize=9.5)
    a.set_xlabel("Calmar")
    a.grid(axis="x", alpha=0.25)
    fig.suptitle("图2  把「预测」接进组合：只有「看不懂就减套利仓位」这一条真的有用", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = FIG / "fig7_大白话_B.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_ic(IC):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    ax[0].plot(pd.to_datetime(IC.date), IC.ic_rv_absret, "-o", ms=3, lw=1.0, color="#1d4ed8")
    ax[0].axhline(0, color="#111", lw=0.8)
    ax[0].axhline(IC.ic_rv_absret.mean(), color="#dc2626", ls="--",
                  label=f"平均 {IC.ic_rv_absret.mean():+.2f}")
    ax[0].set_title("① 波动预测 vs 下月涨跌幅（绝对值）的相关", fontsize=9.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    ax[1].plot(pd.to_datetime(IC.date), IC.ic_slope_ret, "-o", ms=3, lw=1.0, color="#0d9488")
    ax[1].axhline(0, color="#111", lw=0.8)
    ax[1].axhline(IC.ic_slope_ret.mean(), color="#dc2626", ls="--",
                  label=f"平均 {IC.ic_slope_ret.mean():+.2f}")
    ax[1].set_title("② 斜率预测 vs 下月涨跌方向的相关", fontsize=9.5)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)
    fig.suptitle("图3  预测到底能预判什么：波动大小能预判，涨跌方向不能", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p = FIG / "fig8_大白话_IC.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def _scheme(CAL, target, name):
    for r in CAL[target]["schemes"]:
        if r["scheme"] == name:
            return r
    return dict(vs_raw=np.nan, z_vs_raw=np.nan, test_mae=np.nan, val_mae=np.nan)


def _calib_tbl(CAL, target):
    rows = []
    for r in CAL[target]["schemes"]:
        nm = {"raw": "不校准（原始）", "lin": "线性校准 y=a·ŷ+b", "shrink": "收缩到上期值",
              "lin+sh": "先收缩再线性", "roll_lin": "滚动线性（只用当日之前）"}[r["scheme"]]
        z = "—" if pd.isna(r["z_vs_raw"]) else f"{r['z_vs_raw']:+.2f}"
        vm = "—" if pd.isna(r["val_mae"]) else f"{r['val_mae']:.4f}"
        rows.append(f"| {nm} | {vm} | {r['test_mae']:.4f} | {r['vs_raw']:+.1f}% | {z} |")
    return "\n".join(rows)


def build():
    S = pd.read_csv(LOG / "lora_rv_eval_summary.csv")
    B = pd.read_csv(POUT / "tf_overlay.csv")
    eq = pd.read_csv(POUT / "tf_overlay_equity.csv", index_col=0)
    eq.index = pd.to_datetime(eq.index)
    IC = pd.read_csv(POUT / "tf_forecast_ic.csv")
    meta = json.loads((LOG / "lora_rv_meta.json").read_text(encoding="utf-8"))
    CAL = {}
    for t in ("rv", "slope"):
        f = LOG / f"calib_{t}.json"
        if f.exists():
            CAL[t] = json.loads(f.read_text(encoding="utf-8"))

    p1, p2, p3 = fig_a(S), fig_b(eq, B), fig_ic(IC)

    def g(sp, h, v, col):
        q = S[(S.split == sp) & (S.horizon == h) & (S.variant == v)]
        return np.nan if not len(q) else float(q.iloc[0][col])

    m = B.set_index("name")
    base_c, best_c = m.loc["baseline", "calmar"], m.loc["B_带宽(k=0.8)", "calmar"]
    base_dd, best_dd = m.loc["baseline", "mdd"], m.loc["B_带宽(k=0.8)", "mdd"]

    val_ft, val_zs = g("val", 20, "ft_cov", "mae"), g("val", 20, "zs_cov", "mae")
    test_ft, test_zs = g("test", 20, "ft_cov", "mae"), g("test", 20, "zs_cov", "mae")
    z_val, z_test = g("val", 20, "ft_cov", "z_vs_zscov"), g("test", 20, "ft_cov", "z_vs_zscov")

    md = f"""# 大白话报告：AI 预测模型「微调」和「接进组合」到底有没有用

> 2026-11-29 ｜ 对象：TimesFM 3.0（谷歌时序大模型，在本机 CPU 上跑）
> 这一轮做了两件事：**A. 换个标准重新微调**；**B. 把预测真的接进组合里试**

---

## 一句话结论

| 问题 | 答案 |
|---|---|
| 微调能提升预测吗？ | **2025 年能，2026 年不能。** 验证期准了 {(1 - val_ft / val_zs) * 100:.1f}%（统计显著），到了 2026 年反而差 {(test_ft / test_zs - 1) * 100:.1f}% |
| 之前说「早停指标用错了」，改对了吗？ | 改了，2025 年从 +3.7% 变成 **+{(1 - val_ft / val_zs) * 100:.1f}%**（更好），但 **2026 年照样不行** → 病根不在指标，在「样本外不认账」 |
| 那这些预测还有用吗？ | **有用，但不是用来猜涨跌。** 用三个真实用法测下来，只有一条真的提升了组合：**「模型越看不懂，套利腿就减仓」**，Calmar 从 {base_c:.2f} 提到 **{best_c:.2f}**，最大回撤从 {base_dd:.2f}% 收到 **{best_dd:.2f}%** |
| 斜率预测能当「跨期套利」信号吗？ | **不能。** 它和下一月涨跌的相关是 {IC.ic_slope_ret.mean():+.2f}（还偏负），拿它做多空反而亏 6.9%/年 |
| 波动预测能预判什么？ | **能预判「下个月会不会有大波动」**：相关 {IC.ic_rv_absret.mean():+.2f}，85% 的月份方向都对 |
| 不训练、只做「事后校准」能拿到那 4% 吗？ | **看目标**：斜率上能（+{_scheme(CAL, 'slope', 'lin')['vs_raw']:.1f}%，z=+{_scheme(CAL, 'slope', 'lin')['z_vs_raw']:.2f}，比微调还好）；波动率上不能（反而差 {abs(_scheme(CAL, 'rv', 'lin')['vs_raw']):.1f}%） |

**一句话：这套模型不能告诉你「买什么」，但能告诉你「什么时候别下重手」。**

---

## A. 重新微调：把「打分标准」换成业务指标

### 上次错在哪

上一轮微调用平均分位数损失（pinball）当打分标准，它对「分位数宽窄」很敏感。
结果出现怪事：中位数预测变准了，但总分数变差 → 早停逻辑把有用的一步丢掉了。

### 这次怎么做

| 项目 | 内容 |
|---|---|
| 预测对象 | 每个品种的 20 日波动率（对数） |
| 输入 | 512 天历史 + 5 个协变量（60 日波动、\|日收益\|、期权隐含波动率、期限结构斜率、持仓量） |
| 微调方式 | 全 20 层 LoRA（可训练 7.13M，占 2%） |
| **打分标准** | **改成「第 20 天的中位数预测误差」**（这才是业务上关心的） |
| 训练量 | 100 步、24 分钟、纯 CPU |

### 结果

![图1](figs/{p1.name})

| 时段 | 最笨的预测 | 原模型（带协变量） | 微调后 | 微调 vs 原模型 |
|---|---:|---:|---:|---|
| 2025 年（验证） | {g('val', 20, 'naive', 'mae'):.4f} | {val_zs:.4f} | **{val_ft:.4f}** | **准了 {(1 - val_ft / val_zs) * 100:+.1f}%（z={z_val:+.2f}，显著）** |
| 2026 年（样本外） | {g('test', 20, 'naive', 'mae'):.4f} | **{test_zs:.4f}** | {test_ft:.4f} | 差了 {(test_ft / test_zs - 1) * 100:.1f}%（z={z_test:+.2f}） |

**怎么读**：微调确实让模型「学会了 2020–2025 年那波行情的样子」，所以在 2025 年特别灵；
但行情一换（2026 年），学到的就变成了偏见，反而不如原来的通用模型。

> 这也解释了为什么「网上说微调有效」的案例多半只报验证期：**验证期是真的有效，只是保质期约一年。**

---

## B. 把预测接进组合：三个用法，一个有用

现在系统里有四条腿：期权卖方（55%）、商品趋势（5%）、期权套利（30%）、股票选股（10%）。
我们拿模型每月给出的「波动率预测 + 斜率预测 + 不确定区间」试了三种用法。

### 用法 1：波动预测高 → 全仓/卖方减仓

思路：模型说下个月要乱，就少下注。
结果：**没用，甚至略差**（Calmar {m.loc['A_RV水位(全仓)', 'calmar']:.2f} vs 原 {base_c:.2f}）。
原因：这份组合本身的波动只有 1.5%、杠杆很低，风险主要来自选股和套利，不是方向性波动。

### 用法 2：模型「看不懂」→ 套利腿减权（✅ 唯一有效）

思路：模型给斜率预测时，会附带一个区间（q90−q10）。**区间越宽 = 它越没把握**。
那就按「没把握程度」给套利腿打折。

![图2](figs/{p2.name})

| 方案 | 年化 | 波动 | 最大回撤 | Calmar |
|---|---:|---:|---:|---:|
| 原组合 | {m.loc['baseline', 'cagr']:.2f}% | {m.loc['baseline', 'vol']:.2f}% | {m.loc['baseline', 'mdd']:.2f}% | {base_c:.2f} |
| 弱档（k=0.3） | {m.loc['B_带宽(k=0.3)', 'cagr']:.2f}% | {m.loc['B_带宽(k=0.3)', 'vol']:.2f}% | {m.loc['B_带宽(k=0.3)', 'mdd']:.2f}% | {m.loc['B_带宽(k=0.3)', 'calmar']:.2f} |
| 中档（k=0.5） | {m.loc['B_带宽降套利', 'cagr']:.2f}% | {m.loc['B_带宽降套利', 'vol']:.2f}% | {m.loc['B_带宽降套利', 'mdd']:.2f}% | {m.loc['B_带宽降套利', 'calmar']:.2f} |
| **强档（k=0.8）** | {m.loc['B_带宽(k=0.8)', 'cagr']:.2f}% | {m.loc['B_带宽(k=0.8)', 'vol']:.2f}% | **{m.loc['B_带宽(k=0.8)', 'mdd']:.2f}%** | **{m.loc['B_带宽(k=0.8)', 'calmar']:.2f}** |

**每年少赚一点点（{m.loc['baseline', 'cagr'] - m.loc['B_带宽(k=0.8)', 'cagr']:.2f} 个百分点），但回撤明显变小，性价比反而更高。**
这条可以直接落地：写进 `portfolio/config.yaml` 的套利腿风险预算。

### 用法 3：斜率预测 → 做多近月、做空远月（❌ 不成立）

思路：斜率预测高的品种「近月贵」，做多它、做空斜率预测低的。
结果：**一年亏 6.9%**（Calmar −{abs(m.loc['C_斜率排序做carry(单独)', 'calmar']):.2f}）。

原因查清楚了（图3②）：**这个斜率是「期权隐含波动率的期限结构」，不是「期货跨月价差」**，
两者不是一回事。它和下一月期货涨跌的相关只有 {IC.ic_slope_ret.mean():+.2f} —— 拿它当跨期信号是用错了工具。

![图3](figs/{p3.name})

### 但有一个真正的价值：它知道「什么时候会乱」

| 预测 | 对什么有预测力 | 相关 | 方向对的比例 |
|---|---|---:|---:|
| 波动率预测 | 下个月涨跌幅的**绝对值**（会不会乱） | **{IC.ic_rv_absret.mean():+.2f}** | **{(IC.ic_rv_absret > 0).mean() * 100:.0f}%** |
| 斜率预测 | 下个月涨跌幅的**方向**（涨还是跌） | {IC.ic_slope_ret.mean():+.2f} | {(IC.ic_slope_ret > 0).mean() * 100:.0f}% |
| 斜率区间宽度 | 下个月涨跌幅的绝对值 | {IC.ic_band_absret.mean():+.2f} | — |

> 这就是「天气预报」和「算命」的区别：**能预报明天会不会下暴雨，不能预报明天涨不涨。**

---

## C. 补测：不训练，只在输出上做「事后校准」，能拿到那 4% 吗

思路：微调在 2025 年把预测推准了 4%。如果那只是「系统性偏差」，用**几行最小二乘**就能修掉，
成本几分钟、不碰模型、没有过拟合风险。四种校准**全部只用 2025 年拟合**，再拿到 2026 年考。

### C.1 波动率（log RV20，H=20）

| 方案 | 2025 年 MAE | 2026 年 MAE | 比原始 | 配对 z |
|---|---:|---:|---:|---:|
{_calib_tbl(CAL, 'rv')}

**结论：全部更差。** 原因很直白：2025 年模型平均**高估** 0.043，2026 年平均**低估** 0.024 ——
偏差的方向在两年之间**翻了个符号**，任何用 2025 拟合出来的修正，到了 2026 都是反向操作。
所以「微调在 2025 年的那 +4%」不是可修的偏差，而是**赶上了那一年的行情**。

### C.2 期限结构斜率（H=20）

| 方案 | 2025 年 MAE | 2026 年 MAE | 比原始 | 配对 z |
|---|---:|---:|---:|---:|
{_calib_tbl(CAL, 'slope')}

**结论：这次反过来 —— 校准有效**（线性校准 +{_scheme(CAL, 'slope', 'lin')['vs_raw']:.1f}%，z=+{_scheme(CAL, 'slope', 'lin')['z_vs_raw']:.2f}），
而且**比微调好**（微调在同一个测试集上反而差 1.5%）。
斜率的偏差是「稳定的偏移」，所以几行代码就能修掉，不需要训模型。

### C.3 附带发现：区间宽度可以校准

模型给的 90% 区间明显偏窄（2025 年真实命中率只有 {CAL['rv']['band']['cov_val_raw'] * 100:.0f}%），
乘一个系数后就正常了：

| 目标 | 校准前覆盖率（2025 / 2026） | 校准后（2025 / 2026） | 系数 c |
|---|---|---|---:|
| 波动率 | {CAL['rv']['band']['cov_val_raw'] * 100:.0f}% / {CAL['rv']['band']['cov_test_raw'] * 100:.0f}% | {CAL['rv']['band']['cov_val_cal'] * 100:.0f}% / {CAL['rv']['band']['cov_test_cal'] * 100:.0f}% | {CAL['rv']['band']['c_best']:.2f} |
| 斜率 | {CAL['slope']['band']['cov_val_raw'] * 100:.0f}% / {CAL['slope']['band']['cov_test_raw'] * 100:.0f}% | {CAL['slope']['band']['cov_val_cal'] * 100:.0f}% / {CAL['slope']['band']['cov_test_cal'] * 100:.0f}% | {CAL['slope']['band']['c_best']:.2f} |

**这是本轮最便宜的一条改进**：不训练，只把区间乘以 1.3~1.7，就能让「风险刻度」变得可信。

## D. 建议（按性价比排序）

1. **立刻可做**：把「带宽 → 套利腿降权」写进组合配置（k=0.5~0.8），影子账本并行 1 个月；
2. **值得做**：把波动率预测接到**杠杆开关**上（现在是 1.5x 杠杆 + 现金理财，波动预测高的时候降到 1.2x）；
3. **不要再做**：用斜率预测做方向/跨期（已证伪）；继续在 CPU 上拧微调超参（试了 5 个学习率，方向一致）；
4. **可选**：把微调当作「一年一换的本地化模型」，每年用最近 2 年数据重训一次（成本 24 分钟）；
5. **零成本**（C 节结论）：斜率直接用「零样本 + 线性校准」，省掉微调；区间宽度乘 1.3~1.7 再用。

## E. 文件在哪

```
D:\\tf3\\finetune_timesfm3\\02_大白话_微调与落地.pdf   ← 本报告
D:\\tf3\\finetune_timesfm3\\model_lora_rv\\            ← 用「中位数误差」早停训出来的模型
D:\\tf3\\portfolio\\tf_forecast_db.py                  ← 每月生成波动/斜率预测
D:\\tf3\\portfolio\\tf_overlay.py                      ← 三个用法的回测
D:\\tf3\\portfolio\\out\\tf_overlay.csv                ← 各方案年化/回撤/Calmar
D:\\tf3\\portfolio\\out\\tf_forecast_ic.csv            ← 预测力诊断
```

复现：

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.tf_forecast_db --start 2022-06-30
.venv\\Scripts\\python.exe -m portfolio.tf_overlay
.venv\\Scripts\\python.exe finetune_timesfm3\\code\\ft_plain_report.py
```

## F. 术语小抄（大白话）

- **微调**：拿已经会看走势的通用模型，用我们自己的数据再教它几十步。
- **LoRA**：不动原模型，只在每层旁边加两个小本子记「这次要改什么」，省算力。
- **早停**：训练时不停看验证集，变差就停下，取最好的那一版。
- **pinball 损失**：预测分位数时的打分方式，关心「区间画得准不准」。
- **Calmar**：一年赚多少 ÷ 最大回撤多少，衡量「赚得稳不稳」。
- **带宽（q90−q10）**：模型给出的 90% 把握区间有多宽，宽 = 它自己也没底。
- **IC**：预测值和实际值的排序相关性，0 = 瞎猜，0.3 = 相当有用。
"""

    (FT / "02_大白话_微调与落地.md").write_text(md, encoding="utf-8")
    hp = FT / "02_大白话_微调与落地.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")

    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if os.path.exists(c):
            edge = c
            break
    pdf = FT / "02_大白话_微调与落地.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "大白话_TF微调与落地.pdf")
    return md


def to_html(md):
    body = ("body{font-family:'Microsoft YaHei',sans-serif;font-size:11pt;line-height:1.85;"
            "color:#1a202c;max-width:1000px;margin:0 auto;padding:26px 32px;}"
            "table{border-collapse:collapse;width:100%;margin:12px 0;font-size:9.5pt;}"
            "th,td{border:1px solid #cbd5e1;padding:6px 8px;}th{background:#eef2f7;}"
            "tr:nth-child(even){background:#f8fafc;}"
            "code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:9.5pt;}"
            "pre{background:#0f172a;color:#e2e8f0;padding:10px;border-radius:6px;font-size:9pt;"
            "overflow-x:auto;}img{max-width:100%;border:1px solid #e2e8f0;border-radius:6px;margin:12px 0;}"
            "h1{font-size:20pt;border-bottom:2px solid #1d4ed8;padding-bottom:6px;}"
            "h2{font-size:15pt;color:#1d4ed8;margin-top:26px;}h3{font-size:12pt;}"
            "blockquote{border-left:4px solid #93c5fd;background:#f8fafc;margin:10px 0;"
            "padding:8px 14px;color:#334155;}")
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
