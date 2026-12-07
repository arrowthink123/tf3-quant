"""报告：C 方案 · 资金饱满版资产配置。

用法：python -m portfolio.report_plan_c
产出：portfolio/out/figs_c/*.png + 报告归档_20261119g_C方案资金饱满版/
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
FIG = OUT / "figs_c"
FIG.mkdir(exist_ok=True)
ARC = BASE / "报告归档_20261119g_C方案资金饱满版"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

CH = ["sv", "fut", "arb", "cs", "bond"]
NAME = {"sv": "期权卖方", "fut": "期货趋势", "arb": "期权套利",
        "cs": "中证1000对冲", "bond": "国债趋势"}
C = {"sv": "#1f6feb", "fut": "#f0883e", "arb": "#3fb950", "cs": "#8250df",
     "bond": "#d1242f", "A2": "#d1242f", "A": "#1f6feb", "C": "#3fb950",
     "base": "#8b949e"}

MAIN = "A2-均衡饱满（92% 占用，主推）"


def say(*a):
    print(*a, flush=True)


def load():
    res = json.loads((OUT / "plan_c.json").read_text(encoding="utf-8"))
    legs = pd.read_parquet(OUT / "legs5.parquet")
    return res, legs


def series(legs, e, mg, y=0.015):
    ex = np.array([e[c] for c in CH], float)
    return pd.Series(legs.values @ ex + y / 244 * max(0.0, 1 - mg), index=legs.index)


def nav(r):
    return (1 + r.fillna(0)).cumprod()


# ---------------------------------------------------------------- 图
def fig_nav(legs, res):
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.8), height_ratios=[2.2, 1], sharex=True)
    ax = axes[0]
    for name, c, lw in [("A2-均衡饱满（92% 占用，主推）", C["A2"], 2.0),
                        ("A-均衡饱满（83% 占用）", C["A"], 1.3),
                        ("C-适中版（70% 占用）", C["C"], 1.3),
                        ("对照：目前 30% 占用版", C["base"], 1.1)]:
        p = res["plans"][name]
        r = series(legs, p["e"], p["margin"])
        ax.plot(r.index, nav(r).values, color=c, lw=lw,
                label=f"{name.split('（')[0]}（Calmar {p['perf']['calmar']:.2f}, 占用 {p['margin']*100:.0f}%）")
    ax.set_ylabel("净值（起点 1）")
    ax.set_title("C 方案：同一套腿，不同资金使用率（保证金 31% / 71% / 83% / 92%）")
    ax.legend(fontsize=8.6, loc="upper left")
    ax2 = axes[1]
    for name, c in [("A2-均衡饱满（92% 占用，主推）", C["A2"]),
                    ("C-适中版（70% 占用）", C["C"])]:
        p = res["plans"][name]
        r = series(legs, p["e"], p["margin"])
        v = nav(r)
        dd = v / v.cummax() - 1
        ax2.fill_between(dd.index, dd.values, 0, color=c, alpha=0.16, lw=0)
        ax2.plot(dd.index, dd.values, color=c, lw=1.1, label=name.split("（")[0])
    ax2.set_ylabel("回撤")
    ax2.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "01_净值与回撤.png")
    plt.close(fig)


def fig_contrib(res):
    p = res["plans"][MAIN]
    keys = [c for c in CH if p["e"][c] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    a = axes[0]
    vals = [p["contrib"][c] * 100 for c in keys]
    a.bar([NAME[c] for c in keys], vals, color=[C[c] for c in keys])
    for i, v in enumerate(vals):
        a.text(i, v + 0.25, f"{v:+.2f}pp", ha="center", fontsize=9)
    a.set_ylabel("年化收益贡献 pp")
    a.set_title(f"收益贡献（合计 {p['perf']['annual']*100:.1f}%/年）")
    a.tick_params(axis="x", labelsize=8.5)
    b = axes[1]
    rv = [p["risk_contrib"][c] * 100 for c in keys]
    b.bar([NAME[c] for c in keys], rv, color=[C[c] for c in keys])
    for i, v in enumerate(rv):
        b.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    b.set_ylabel("风险贡献 %")
    b.set_title("风险贡献（谁在主导回撤）")
    b.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "02_收益与风险贡献.png")
    plt.close(fig)


def fig_yearly(legs, res):
    p = res["plans"][MAIN]
    r = series(legs, p["e"], p["margin"])
    yrs = sorted(p["yearly"].keys())
    vals = [p["yearly"][y] * 100 for y in yrs]
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    bars = ax.bar(yrs, vals, color=[C["A2"] if v > 0 else C["base"] for v in vals])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.8 if v >= 0 else -2.2), f"{v:+.1f}%",
                ha="center", fontsize=9)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_ylabel("年度收益 %")
    ax.set_title("分年（92% 占用版）：2022 半年小幅为负，其余四年 15~35%")
    fig.tight_layout()
    fig.savefig(FIG / "03_分年收益.png")
    plt.close(fig)


def fig_ladder(legs, res):
    rows = []
    for name, p in res["plans"].items():
        rows.append((name.split("（")[0], p["margin"] * 100, p["perf"]["annual"] * 100,
                     -p["perf"]["mdd"] * 100))
    rows.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    x = [r[1] for r in rows]
    ax.plot(x, [r[2] for r in rows], "o-", color=C["sv"], lw=1.8, label="年化 %")
    ax.plot(x, [r[3] for r in rows], "s--", color=C["A2"], lw=1.6, label="最大回撤 %（绝对值）")
    for xx, yy, lab in zip(x, [r[2] for r in rows], [r[0] for r in rows]):
        ax.annotate(lab, (xx, yy), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("保证金占用 %")
    ax.set_ylabel("%")
    ax.set_title("资金使用率阶梯：占用越高，年化与回撤同比例上升（Calmar 基本不变）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "04_杠杆阶梯.png")
    plt.close(fig)


def fig_structure(res):
    p = res["plans"][MAIN]
    keys = [c for c in CH if p["e"][c] > 0]
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [p["e"][c] for c in keys], 0.4, color=[C[c] for c in keys],
           label="名义敞口 / 总资金（倍）")
    ax.bar(x + 0.2, [p["margin_per_leg"][c] for c in keys], 0.4, color=[C[c] for c in keys],
           alpha=0.45, label="保证金占用 / 总资金")
    for i, c in enumerate(keys):
        ax.text(i - 0.2, p["e"][c] + 0.05, f"{p['e'][c]:.2f}×", ha="center", fontsize=8.5)
        ax.text(i + 0.2, p["margin_per_leg"][c] + 0.05,
                f"{p['margin_per_leg'][c]*100:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x, [NAME[c] for c in keys], fontsize=9)
    ax.set_ylabel("倍数 / 占比")
    ax.set_title("配置结构（92% 占用版）：名义合计 4.60 倍，保证金合计 92%")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "05_配置结构.png")
    plt.close(fig)


def fig_capital(res):
    lad = res["capital_ladder"]
    caps = sorted(int(k) for k in lad)
    pnl = [lad[str(c)]["total"]["expected_pnl"] / 1e4 for c in caps]
    mg = [lad[str(c)]["total"]["margin"] / 1e4 for c in caps]
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    x = np.arange(len(caps))
    ax.bar(x - 0.2, pnl, 0.4, color=C["A2"], label="预计年收益（万元）")
    ax.bar(x + 0.2, mg, 0.4, color=C["sv"], alpha=0.6, label="保证金占用（万元）")
    for i, (a, b) in enumerate(zip(pnl, mg)):
        ax.text(i - 0.2, a + 200, f"{a:.0f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 200, f"{b:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{c/1e8:.0f} 亿" for c in caps])
    ax.set_ylabel("万元")
    ax.set_title("资金阶梯（92% 占用版）：5 亿 → 年 1.01 亿；10 亿 → 年 2.02 亿")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "06_资金阶梯.png")
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def build_md():
    res, legs = load()
    p = res["plans"][MAIN]
    pf = p["perf"]
    P = lambda v: f"{v*100:.2f}%"
    F = lambda v: f"{v:.2f}"
    keys = [c for c in CH if p["e"][c] > 0]

    rows_mix = "".join(
        f"| {NAME[c]} | {p['e'][c]:.2f}× | {P(p['margin_per_leg'][c])} | "
        f"{p['contrib'][c]*100:+.2f}pp | {p['risk_contrib'][c]*100:.0f}% |\n"
        for c in keys)
    rows_lad = "".join(
        f"| {int(int(c)/1e4)} 万 | {res['capital_ladder'][c]['sv']['notional']/1e4:.0f} 万 | "
        f"{res['capital_ladder'][c]['fut']['notional']/1e4:.0f} 万 | "
        f"{res['capital_ladder'][c]['bond']['notional']/1e4:.0f} 万 | "
        f"{res['capital_ladder'][c]['cs']['notional']/1e4:.0f} 万 | "
        f"{res['capital_ladder'][c]['total']['margin']/1e4:.0f} 万 | "
        f"**{res['capital_ladder'][c]['total']['expected_pnl']/1e4:.0f} 万** |\n"
        for c in sorted(res["capital_ladder"], key=lambda x: int(x)))
    rows_cmp = "".join(
        f"| {k.split('（')[0]} | {P(v['margin'])} | {v['exposure']:.2f}× | {P(v['perf']['annual'])} | "
        f"{P(v['perf']['vol'])} | {P(v['perf']['mdd'])} | {F(v['perf']['calmar'])} | "
        f"{F(v['perf']['sharpe'])} | {P(v['perf']['worst_month'])} | {F(v['bootstrap']['p5'])} |\n"
        for k, v in res["plans"].items())
    rows_year = "".join(f"| {y} | {P(v)} |\n" for y, v in sorted(p["yearly"].items()))

    md = f"""# C 方案 · 资金饱满版资产配置（92% 保证金占用）

> 一句话：**这是一套"多策略绝对收益 + 4.6 倍名义杠杆"的组合** —— 卖期权收保费、做趋势吃波段、拿国债趋势做压舱石、
> 再用一小块中证1000 选股对冲吃 alpha；四块拼在一起，用 92% 的保证金占用把年化从 5% 抬到 **{P(pf['annual'])}**，
> 代价是回撤从 -1.6% 变成 **{P(pf['mdd'])}**。
> 回测区间 {res['period']['start']} → {res['period']['end']}（{res['period']['days']} 日）；卖方用可执行口径、cs 用复刻无前视口径；闲置资金按 1.5%/年计息。

---

## 1. 这是什么资产配置

| 维度 | 说明 |
|---|---|
| **策略类型** | 多策略绝对收益（Absolute Return Multi-Strategy）：**市场中性 + 趋势**，不是传统股债配置，不是单边方向 |
| **收益来源** | 3.5 类：① 卖期权的时间价值/波动风险溢价（short vol）② 商品与股指的时序动量（trend）③ 国债的利率趋势与 carry ④ 小盘选股 α（量小） |
| **风险画像** | 年化波动 **{P(pf['vol'])}**、最大回撤 **{P(pf['mdd'])}**、最差单月 {P(pf['worst_month'])}、月胜率 {pf['pct_pos_month']*100:.0f}%；与 A 股 β ≈ 0（cs 腿已用 IM 对冲） |
| **杠杆** | 名义敞口 **{p['exposure']:.2f} 倍**、保证金占用 **{P(p['margin'])}**；一手 IM 名义 120 万，本组合的杠杆主要来自期权卖方与趋势的保证金效率 |
| **主导风险** | **趋势腿贡献 {p['risk_contrib']['fut']*100:.0f}% 的风险**、卖方 {p['risk_contrib']['sv']*100:.0f}%、国债 {p['risk_contrib']['bond']*100:.0f}%。**这不是"平均分散"，而是"趋势为主导、卖方为增强"的杠铃结构** |
| **适合的钱** | 能接受单月 -3.4%、单年 -9% 回撤的资金；不适合需要流动性/保本的资金 |

## 2. 比例与结构（以 5 亿为例）

| 资产/策略 | 名义敞口 | 资金占用 | 年化收益贡献 | 风险贡献 |
|---|---|---|---|---|
{rows_mix}| **合计** | **{p['exposure']:.2f}×** | **{P(p['margin'])}** | **{P(pf['annual'])}** | 100% |

5 亿资金的具体金额：卖方名义 **{res['capital_ladder']['500000000']['sv']['notional']/1e8:.2f} 亿**（保证金 3.63 亿）、
趋势 **{res['capital_ladder']['500000000']['fut']['notional']/1e8:.2f} 亿**（保证金 0.60 亿）、
国债 **{res['capital_ladder']['500000000']['bond']['notional']/1e8:.2f} 亿**（保证金 0.10 亿）、
中证1000 **{res['capital_ladder']['500000000']['cs']['notional']/1e4:.0f} 万**（占用 2850 万 = 股票全额 + IM 保证金）。

![配置结构](figs/fig05_配置结构.png)
![收益与风险贡献](figs/fig02_收益与风险贡献.png)

**为什么是"卖方 2.9× + 趋势 1.0× + 国债 0.65×"**：
资金效率（每 1% 保证金换来的年化）国债 1.41pp > 趋势 0.87pp > 卖方 0.09pp > cs 0.06pp > 套利 0.03pp。
但**卖方虽然效率低，却是唯一与趋势负相关且能提供稳定现金流的一块**（Calmar 1.85），所以名义给到 2.9 倍；
趋势是收益主力（10.4%/年）所以给 1 倍；国债效率最高且与所有腿零相关，给 0.65 倍；cs 只保留 5%（另需 ≥2400 万才有 IM 整手精度）。

## 3. 每条腿做什么

| 腿 | 策略规则（当前实现） | 频率 | 风控 |
|---|---|---|---|
| **期权卖方**（2.9×） | 18 个品种、28 个 sleeve 里选卖方腿（S1/S2/S3/S4/S11/S12/S15/S18/S21），按 Δ 选腿、250 日滚动分位 + 20 日趋势门控 | 日频信号、月/周调仓 | 单组最坏损失 ≤ 权益 0.5%、单品种保证金 ≤20%、开仓窗口 09:35–14:45、到期前 7 天平仓 |
| **期货趋势**（1.0×） | 商品/股指主连的时序动量（多周期 20/60 日），按波动率定手数 | 日频 | 单品种预算、总保证金上限、日内亏损熔断 |
| **国债趋势**（0.65×） | T/TF/TL 60 日时序动量 + 5% 波动目标 | 日频 | 保证金 3%，几乎不占额度 |
| **中证1000 对冲**（0.05×） | TimesFM 打分选前 35% → 指数权重重归一 → IM β 中性对冲（缓冲带 70~80% 卖出规则） | 月度 | 整手取整误差、β 漂移、日亏熔断 |
| 期权套利 | 已剔除（资金效率最低：0.03pp/1% 保证金） | — | — |

## 4. 回测表现（92% 占用版）

| 指标 | 值 |
|---|---|
| 年化收益 | **{P(pf['annual'])}** |
| 年化波动 | {P(pf['vol'])} |
| 最大回撤 | **{P(pf['mdd'])}** |
| Calmar | **{F(pf['calmar'])}** |
| Sharpe | {F(pf['sharpe'])} |
| 最差单月 / 最好单月 | {P(pf['worst_month'])} / {P(pf['best_month'])} |
| 月胜率 | {pf['pct_pos_month']*100:.0f}% |
| bootstrap Calmar（P5 / 中位） | {F(p['bootstrap']['p5'])} / {F(p['bootstrap']['p50'])} |
| 4.1 年累计 | {P(pf['total'])} |

| 年 | 收益 |
|---|---|
{rows_year}

![净值与回撤](figs/fig01_净值与回撤.png)
![分年](figs/fig03_分年收益.png)

## 5. 资金使用率阶梯（同一套腿，只改占用）

| 档位 | 保证金占用 | 名义 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 最差月 | bootstrap P5 |
|---|---|---|---|---|---|---|---|---|---|
{rows_cmp}

![杠杆阶梯](figs/fig04_杠杆阶梯.png)

**占用越高，年化与回撤同比例上升，Calmar 基本不变**（因为这是纯杠杆，不改混合比例）。
92% 占用的 Calmar 2.44 已经接近这个混合比例的上限（2.43~2.44），再加只能是放大波动。

## 6. 资金阶梯（92% 占用版）

| 资金 | 卖方名义 | 趋势名义 | 国债名义 | 中证1000 | 保证金合计 | 预计年收益 |
|---|---|---|---|---|---|---|
{rows_lad}

![资金阶梯](figs/fig06_资金阶梯.png)

- **2 亿**起可以做（cs 1000 万，IM 整手误差 ±10%）；**5 亿**时 cs 2500 万（误差 ±5%），是推荐规模。
- 资金再大要注意容量：卖方 5 亿规模时名义 14.5 亿，等于同时卖 18 个品种的期权，接近当前研究容量的上限。

## 7. 必须同步改风控（否则这套跑不起来）

1. **熔断阈值按比例放宽**：92% 占用下日内波动约 {P(pf['vol']/np.sqrt(244))}，现有 `-2% 停开 / -4% 全平（按权益）`
   会被频繁触发 → 改成按**保证金占用**计的 -2.5%/-5%，或按组合波动倍数放大（如 -5%/-10%）。
2. **追保缓冲**：92% 占用只剩 8% 现金，遇到单日 -3% 就可能追保。建议**上限设 85%**、保留 15% 现金做缓冲
   （85% 版：年化 24.0%、回撤 -10.9%，收益更高但风险也更高；A2 的 92% 已是我们能接受的极限）。
3. **相关性失效**：这套的分散依赖"卖方与趋势负/零相关"。在波动率暴涨的行情里，卖方会亏、趋势可能来回打脸，
   两者同时失效时回撤会集中在 1~2 周内。必须有**组合级回撤刹车**（如连亏 3 周降 30% 敞口）。
4. **cs 腿的整手误差**：IM 一手 120 万，cs 部分 1000~5000 万时对冲比例误差 ±5~10%，会引入额外波动。
5. **卖方尾部**：2.9 倍名义的 short vol 在小概率跳空里亏损是凸性的，建议保留 5~10% 名义的**虚值保护性买权**（成本约 0.3~0.5%/年名义），
   这是本方案目前唯一没做的保险。

## 8. 落地路线（建议分 3 步，每步 4 周）

| 步骤 | 保证金占用 | 名义 | 预期年化 | 观察什么 |
|---|---|---|---|---|
| 第 1 步 | 30~40% | 1.5× | 6~8% | 熔断是否误触发、保证金占用曲线、各腿实际滑点 |
| 第 2 步 | 60~70% | 3.2× | 14~15% | 追保事件次数、相关性是否漂移、卖方尾部 |
| 第 3 步 | 85~92% | 4.3~4.6× | 20~22% | 组合级回撤刹车是否有效、broker 保证金率是否与假设一致 |

**每一步都要用真实保证金率重算一遍**（本报告用的是估算：卖方 25%、趋势 12%、国债 3%、cs 114%）；
某期货公司仿真的 CTP 一旦连通（见 `工作进度.md` §11.54），先按第 1 步跑 4 周再谈放大。

## 9. 限制

1. 985 个交易日、单一 regime（低波动小盘 + 高贴水）；bootstrap P5 Calmar {F(p['bootstrap']['p5'])} 说明"Calmar 2.44"不是承诺。
2. **保证金率是估算值**，实际以券商为准；若卖方保证金是 15% 而非 25%，同样 92% 占用可以多卖 60% 名义，收益/风险同比例上升。
3. 杠杆放大所有执行误差：滑点、冲击成本、部分成交都会同比放大，本回测按固定 12bp 计算。
4. 各腿独立回测后拼接，未建模"保证金共享导致的连锁强平"。

---

## 10. 复现

```bat
cd /d D:\\tf3
python -m portfolio.plan_c           :: 定义 C 方案各档 + 资金阶梯
python -m portfolio.report_plan_c    :: 本报告（6 图）
```

---

*历史回测，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1010px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #d1242f;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #d1242f;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:12.8px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIGS = ["01_净值与回撤", "02_收益与风险贡献", "03_分年收益",
        "04_杠杆阶梯", "05_配置结构", "06_资金阶梯"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    res, legs = load()
    fig_nav(legs, res)
    fig_contrib(res)
    fig_yearly(legs, res)
    fig_ladder(legs, res)
    fig_structure(res)
    fig_capital(res)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIGS, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    (ARC / "00_C方案资金饱满版.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_C方案资金饱满版.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>C 方案 · 资金饱满版</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)
    shutil.copy2(OUT / "plan_c.json", ARC / "01_方案指标.json")
    shutil.copy2(OUT / "legs5.parquet", ARC / "02_五腿日收益.parquet")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_C方案资金饱满版.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
