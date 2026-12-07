"""报告：还有哪些组合形式能继续提高 Calmar。

用法：python -m portfolio.report_combine5
产出：portfolio/out/figs5/*.png + 报告归档_20261119f_组合形式与Calmar/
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

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
FIG = OUT / "figs5"
FIG.mkdir(exist_ok=True)
ARC = BASE / "报告归档_20261119f_组合形式与Calmar"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

C = {"sv": "#1f6feb", "fut": "#f0883e", "arb": "#3fb950", "cs": "#8250df",
     "bond": "#d1242f", "base": "#8b949e", "ok": "#2ea043"}

NAMES = {"sv": "期权卖方", "fut": "期货趋势", "arb": "期权套利", "cs": "中证1000",
         "bond": "国债趋势（新）"}


def say(*a):
    print(*a, flush=True)


def load():
    res = json.loads((OUT / "combine5.json").read_text(encoding="utf-8"))
    legs = pd.read_parquet(OUT / "legs5.parquet")
    return res, legs


def nav(r):
    return (1 + r.fillna(0)).cumprod()


def fig_legs(legs):
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    for k in ["sv", "fut", "arb", "cs", "bond"]:
        ax.plot(legs.index, nav(legs[k]).values, color=C[k], lw=1.6, label=NAMES[k])
    ax.set_yscale("log")
    ax.set_ylabel("净值（对数刻度，起点 1）")
    ax.set_title("五条腿：新增国债趋势（与其余四腿相关性 ≤0.07）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "01_五腿净值.png")
    plt.close(fig)


def fig_corr(res):
    keys = ["sv", "fut", "arb", "cs", "bond"]
    m = np.array([[res["corr"][a][b] for b in keys] for a in keys])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5), [NAMES[k] for k in keys], rotation=20, fontsize=9)
    ax.set_yticks(range(5), [NAMES[k] for k in keys], fontsize=9)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center",
                    color="white" if abs(m[i, j]) > 0.55 else "#1f2328", fontsize=10)
    ax.set_title("日收益相关系数（985 日）")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "02_相关性5腿.png")
    plt.close(fig)


def fig_forms(res):
    forms = res["forms"]
    order = ["四腿(90/10) 不含国债", "等权 20%×5", "旧四腿×90% + 国债10%",
             "旧四腿×85% + 国债15%", "旧四腿×80% + 国债20%", "ERC 等风险贡献",
             "MinVar(LW收缩)", "MDP 最大分散", "风险预算 sv30/cs20/fut30/arb5/bond15",
             "网格最优(每腿≥8%,cs≤15%)", "网格最优 Calmar"]
    order = [o for o in order if o in forms]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(order))
    cal = [forms[o]["calmar"] for o in order]
    ann = [forms[o]["annual"] * 100 for o in order]
    bars = ax.bar(x, cal, 0.6, color=[C["ok"] if c >= 2.3 else C["base"] for c in cal])
    for b, c, a in zip(bars, cal, ann):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.05, f"{c:.2f}\n年化 {a:.1f}%",
                ha="center", fontsize=8)
    ax.set_xticks(x, order, rotation=18, fontsize=8.2, ha="right")
    ax.set_ylabel("Calmar")
    ax.set_ylim(0, max(cal) * 1.25)
    ax.set_title("权重形式对比：ERC / 稳健网格 是「可解释地」把 Calmar 推到 2.4~2.5 的两条路")
    fig.tight_layout()
    fig.savefig(FIG / "03_权重形式.png")
    plt.close(fig)


def fig_dyn(res):
    dyn = res["dynamic"]
    order = list(dyn.keys())
    fig, ax = plt.subplots(figsize=(10.6, 4.0))
    x = np.arange(len(order))
    cal = [dyn[o]["calmar"] for o in order]
    ann = [dyn[o]["annual"] * 100 for o in order]
    bars = ax.bar(x, cal, 0.6, color=[C["ok"] if c >= dyn["静态（稳健网格）"]["calmar"] else C["base"]
                                      for c in cal])
    for b, c, a in zip(bars, cal, ann):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.03, f"{c:.2f}\n{a:.1f}%",
                ha="center", fontsize=8)
    ax.set_xticks(x, order, rotation=16, fontsize=8.4, ha="right")
    ax.set_ylabel("Calmar")
    ax.axhline(dyn["静态（稳健网格）"]["calmar"], color="#888", ls="--", lw=1)
    ax.set_title("动态形式：只有「允许加杠杆的波动目标」能再提 Calmar（2.53→2.83），其余无效或更差")
    fig.tight_layout()
    fig.savefig(FIG / "04_动态形式.png")
    plt.close(fig)


def fig_boot(legs, res):
    rng = np.random.default_rng(11)
    cases = {"四腿 90/10": [0.45, 0.315, 0.135, 0.10, 0.0]}
    for k, v in res["forms"].items():
        if k in ("ERC 等风险贡献", "网格最优(每腿≥8%,cs≤15%)", "网格最优 Calmar"):
            cases[k] = v["w"]
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    data, labels = [], []
    for k, w in cases.items():
        r0 = pd.Series(legs.values @ np.asarray(w, float), index=legs.index).values
        n, blk = len(r0), 21
        kk = int(np.ceil(n / blk))
        out = []
        for _ in range(800):
            starts = rng.integers(0, n - blk, size=kk)
            s = np.concatenate([r0[i:i + blk] for i in starts])[:n]
            nn = np.cumprod(1 + s)
            ann = nn[-1] ** (244 / n) - 1
            mdd = float((nn / np.maximum.accumulate(nn) - 1).min())
            if mdd < 0:
                out.append(ann / abs(mdd))
        data.append(out)
        labels.append(k)
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#d1242f", lw=1.6))
    for patch in bp["boxes"]:
        patch.set_facecolor("#c9d1d9")
    ax.axhline(2.0, color=C["ok"], ls="--", lw=1)
    ax.set_ylabel("bootstrap Calmar")
    ax.set_title("Calmar 的抽样分布（21 日块 bootstrap，800 次）：中位数 1.4~2.8，5% 分位低到 0.4~1.3")
    fig.tight_layout()
    fig.savefig(FIG / "05_bootstrap.png")
    plt.close(fig)


def build_md():
    res, legs = load()
    lg, forms, dyn, boot = res["legs"], res["forms"], res["dynamic"], res["bootstrap"]
    P = lambda v: f"{v*100:.2f}%"
    F = lambda v: f"{v:.2f}"

    rows_forms = "".join(
        f"| {k} | {P(v['annual'])} | {P(v['vol'])} | {P(v['mdd'])} | **{F(v['calmar'])}** | "
        f"{F(v['sharpe'])} | {P(v['margin'])} | {' / '.join(f'{x*100:.0f}%' for x in v['w'])} |\n"
        for k, v in forms.items())
    rows_dyn = "".join(
        f"| {k} | {P(v['annual'])} | {P(v['mdd'])} | **{F(v['calmar'])}** | {F(v['sharpe'])} | {v.get('note','')} |\n"
        for k, v in dyn.items())
    rows_reb = "".join(
        f"| {k} | {P(v['annual'])} | {P(v['mdd'])} | {F(v['calmar'])} |\n"
        for k, v in res["rebalance"].items())

    md = f"""# 还能怎么组合，把 Calmar 再往上推

> 在上一份「四腿组合」（卖方/趋势/套利/中证1000）基础上，系统测试 **权重形式 / 动态形式 / 新腿 / 再平衡频率** 四类。
> 全部使用同一区间 **{res['period']['start']} → {res['period']['end']}（{res['period']['days']} 日）**，卖方用可执行口径，cs 用复刻无前视口径。

---

## 0. 一分钟结论

| 方向 | 结果 | 值不值得做 |
|---|---|---|
| **权重形式** | ERC（等风险贡献）**Calmar 2.41**、MinVar 2.11、稳健网格 **2.53** | ✅ 值得，零成本，可解释 |
| **新腿：国债趋势** | 与其余四腿相关 **≤0.07**，自身 Calmar 0.92；配 10% → 组合 Calmar 2.12（几乎不变） | 🟡 降波动有用，提 Calmar 有限 |
| **动态形式** | 只减仓的波动目标 ↓（2.37）；**允许 1.5× 杠杆的波动目标 2.83**；回撤刹车/状态切换/趋势门控**全部无效** | 🟡 2.83 里有杠杆与择时的运气 |
| **再平衡频率** | 月度 2.45 > 季度 2.42 ≈ 年度 2.42 > 半年 2.39 | ❌ 差异可忽略 |
| **抽样不确定性** | 稳健配置的 Calmar **P5 1.3 / 中位 2.5 / P95 4.7** | ⚠️ 单点 Calmar 不能当承诺 |

**一句话**：靠"调权重"能稳到 **Calmar ≈ 2.4~2.5**；再往上（3+）必须**加真正不相关的新腿**（波动率多头、日内、分板块趋势、曲线价差），继续在现有四条腿上做组合优化只会过拟合。

---

## 1. 新增的第五条腿：国债趋势

构建方式：T / TF / TL 三个品种，60 日时序动量（涨持多、跌持空）+ 波动目标 5%/品种 + 1bp/换手，
名义按等权，保证金约 3%（资金效率极高）。

| 腿 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |
|---|---|---|---|---|---|
| 国债趋势（新） | {P(lg['bond']['annual'])} | {P(lg['bond']['vol'])} | {P(lg['bond']['mdd'])} | {F(lg['bond']['calmar'])} | {F(lg['bond']['sharpe'])} |

与其余四腿相关性：卖方 {res['corr']['bond']['sv']:+.2f}、趋势 {res['corr']['bond']['fut']:+.2f}、
套利 {res['corr']['bond']['arb']:+.2f}、中证1000 {res['corr']['bond']['cs']:+.2f} —— **几乎完全独立**，
但它自身收益/回撤比一般，配 10~20% 主要是**降波动**（占用从 30% 降到 25%），Calmar 几乎不动。

![五腿净值](figs/fig01_五腿净值.png)
![五腿相关性](figs/fig02_相关性5腿.png)

---

## 2. 权重形式（同区间、同腿，只换权重算法）

| 组合形式 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 保证金占用 | 权重（sv/fut/arb/cs/bond） |
|---|---|---|---|---|---|---|---|
{rows_forms}

![权重形式](figs/fig03_权重形式.png)

读法：

1. **ERC（等风险贡献）** 把风险均摊到五条腿，年化只有 {P(forms['ERC 等风险贡献']['annual'])}，但回撤压到 {P(forms['ERC 等风险贡献']['mdd'])}，
   Calmar {F(forms['ERC 等风险贡献']['calmar'])}、Sharpe {F(forms['ERC 等风险贡献']['sharpe'])} —— **最"讲道理"的改进**。
2. **稳健网格（每腿 ≥8%、cs ≤15%）** 年化 {P(forms['网格最优(每腿≥8%,cs≤15%)']['annual'])}、Calmar {F(forms['网格最优(每腿≥8%,cs≤15%)']['calmar'])}，
   权重是 {' / '.join(f'{x*100:.0f}%' for x in forms['网格最优(每腿≥8%,cs≤15%)']['w'])}（卖方重、趋势与国债分散、cs 小配）。
3. **无约束网格最优** Calmar {F(forms['网格最优 Calmar']['calmar'])}（年化只有 {P(forms['网格最优 Calmar']['annual'])}）——把风险压到极低是数学上的最优，
   但年化 {P(forms['网格最优 Calmar']['annual'])} 很难接受，且是样本内最优点。
4. **MDP（最大分散）** 反而最差（{F(forms['MDP 最大分散']['calmar'])}）：它给趋势腿过重权重（占用 55%），把回撤放大了。

---

## 3. 动态形式（在稳健网格权重上叠加）

| 动态规则 | 年化 | 最大回撤 | Calmar | Sharpe | 说明 |
|---|---|---|---|---|---|
{rows_dyn}

![动态形式](figs/fig04_动态形式.png)

- **只减不增的波动目标**（目标 2%/2.5%）：年化 3.41%/3.51%，Calmar 反而**降到 2.37/2.44** —— 减仓踩不到点上。
- **允许 1.5× 杠杆的波动目标**：Calmar 2.83（年化 {P(dyn['波动目标 2.0%（上限×1.5）']['annual'])}），本质是"低波动时加杠杆"，
  在 985 天里是有效的，但**这是杠杆+择时，不是风险变小**，实际回撤放大到 {P(dyn['波动目标 2.0%（上限×1.5）']['mdd'])}。
- **回撤刹车**没触发（稳健配置的最大回撤只有 {P(dyn['静态（稳健网格）']['mdd'])}，阈值 -1.5% 几乎摸不到）→ 无效果。
- **状态切换（cs 高波动→转卖方）**、**趋势腿门控**都是负贡献（2.46/2.45 < 2.53）：样本内择时没有稳定收益。

## 4. 再平衡频率

| 频率 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|
{rows_reb}

差异 <0.1，**权重漂移不是问题**；月度即可（也便于和 cs 腿的月度调仓对齐）。

---

## 5. 抽样不确定性：Calmar 2.5 的置信区间有多宽

| 配置 | P5 | 中位 | P95 | P(Calmar>2) |
|---|---|---|---|---|
""" + "".join(
        f"| {k} | {v['p5']:.2f} | {v['p50']:.2f} | {v['p95']:.2f} | {v['p_calmar_gt_2']*100:.0f}% |\n"
        for k, v in boot.items()
    ) + f"""
![bootstrap](figs/fig05_bootstrap.png)

**四腿 90/10 的 Calmar 在重采样下 P5 只有 {boot['四腿 90/10']['p5']:.2f}**（中位 {boot['四腿 90/10']['p50']:.2f}），
说明 985 天的样本对"回撤"这种尾部统计量非常不敏感；
而 **ERC/稳健网格的 P5 是 {boot['ERC']['p5']:.2f}/{boot['稳健网格']['p5']:.2f}**、P(Calmar>2) 都在 73% ——
**风险均摊的组合不仅 Calmar 高，而且更"抗样本运气"**，这才是它们真正的价值。

---

## 6. 还能往哪加腿（按 Calmar 潜力排序，含工作量）

| 优先级 | 新腿 | 为什么能提 Calmar | 需要什么 | 工作量 |
|---|---|---|---|---|
| **P0** | **波动率多头（买跨式/日历）** | 与卖方腿天然负相关，专治 -2~-3% 的尾部回撤；配 5~10% 就能削掉最大回撤 | 期权买方历史数据（当前库只有卖方报价/成交） | 2~3 天 |
| **P0** | **日内 t+0（1 分钟级）** | 与所有日频腿零相关，且容量小、和现有资金量匹配 | 已有 `db/tables/bars1m_all.parquet`，需要写日内策略 | 3~5 天 |
| P1 | **商品分板块趋势**（黑色/能化/农产品/贵金属各一条） | 现在趋势腿是"混在一起"，拆开后板块间相关性低，同等波动下收益更高 | 现有数据即可（`main_close` 全品种（收盘价）） | 2 天 |
| P1 | **跨品种价差**（T-TS 曲线、豆棕油、IF-IM） | 又一条零相关套利腿，替代/补充现在的期权套利（Calmar 0.63 最弱） | 现有日线数据即可 | 2~3 天 |
| P2 | **红利低波 / 转债多头** | 与中证1000（小盘）负相关，给 cs 腿对冲风格暴露 | 需补 ETF/转债行情 | 2 天 |
| P2 | **券源融券做空** | 真正的多空，替掉 IM 对冲的整手误差（±10%） | 需券商券源 + 两融账户 | 依赖券商 |
| P3 | 海外/汇率（如 LH 以外） | 分散宏观 regime | 需外盘数据 | 3 天+ |

---

## 7. 推荐落地配置（当前最优可执行）

| 项 | 建议 |
|---|---|
| 权重 | **ERC 或稳健网格**：卖方 ~45~55%、趋势 ~15~20%、中证1000 ~10~15%、国债 ~10~15%、套利 ~5~10% |
| 预期 | 年化 3.1~3.6%、最大回撤 -1.3~-1.5%、Calmar 2.4~2.5、Sharpe 2.3（bootstrap P5 ≈1.3） |
| 杠杆 | 不加（波动目标只在 2.5% 以内且上限 1.0×）；若要提绝对收益，按 §3 的杠杆版，但要接受回撤同比放大 |
| 再平衡 | 月度，与 cs 腿调仓对齐 |
| 下一件事 | 先做「波动率多头」和「日内 t+0」两条腿 —— 它们是唯一能把 Calmar 从 2.5 推向 3+ 的方向 |

---

## 8. 限制

1. 985 个交易日、单一 regime；bootstrap 已显示 Calmar 的不确定性（P5 1.3）。
2. 国债趋势腿是**我自己按 60 日动量 + 波动目标搭的简化版**，没有做过参数敏感性（sig_win=60、vol_target=5% 未优化），只用于评估"要不要加这条腿"。
3. 网格最优/稳健网格的权重是样本内选的；ERC 是**无参数**的（只用协方差），这也是它更可信的原因。
4. 所有腿都假设资金隔离、同时可用；真实账户保证金共享，极端行情下相关性会跳变。

---

## 9. 复现

```bat
cd /d D:\\tf3
python -m portfolio.combine5          :: 新腿 + 权重/动态/再平衡/bootstrap
python -m portfolio.report_combine5   :: 本报告（5 图）
```

---

*历史回测，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1010px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #2ea043;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #2ea043;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:12.8px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIGS = ["01_五腿净值", "02_相关性5腿", "03_权重形式", "04_动态形式", "05_bootstrap"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    res, legs = load()
    fig_legs(legs)
    fig_corr(res)
    fig_forms(res)
    fig_dyn(res)
    fig_boot(legs, res)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIGS, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    (ARC / "00_组合形式与Calmar.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_组合形式与Calmar.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>组合形式与 Calmar</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)
    shutil.copy2(OUT / "combine5.json", ARC / "01_组合形式指标.json")
    shutil.copy2(OUT / "legs5.parquet", ARC / "02_五腿日收益.parquet")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_组合形式与Calmar.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
