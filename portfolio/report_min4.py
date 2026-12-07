"""报告：四腿最低资金方案（卖方 + 趋势 + 套利 + 股指对冲，不含国债）。

用法：python -m portfolio.report_min4
产出：portfolio/out/figs_m4/*.png + 报告归档_20261119h_四腿最低资金版/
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
FIG = OUT / "figs_m4"
FIG.mkdir(exist_ok=True)
ARC = BASE / "报告归档_20261119h_四腿最低资金版"
ARC.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

CH = ["sv", "fut", "arb", "cs"]
NAME = {"sv": "期权卖方", "fut": "期货趋势", "arb": "期权套利", "cs": "中证1000 对冲"}
C = {"sv": "#1f6feb", "fut": "#f0883e", "arb": "#3fb950", "cs": "#8250df"}
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14}


def say(*a):
    print(*a, flush=True)


def load():
    res = json.loads((OUT / "plan_min4.json").read_text(encoding="utf-8"))
    legs = pd.read_parquet(OUT / "legs4.parquet")[CH]
    return res, legs


def nav(r):
    return (1 + r.fillna(0)).cumprod()


def series(legs, e, mg):
    ex = np.array([e.get(c, 0.0) for c in CH], float)
    return pd.Series(legs.values @ ex + 0.015 / 244 * max(0.0, 1 - mg), index=legs.index)


# ---------------------------------------------------------------- 图
def fig_ladder(legs, res):
    rows = [(int(k), v) for k, v in res["mode_c"].items()]
    rows.sort()
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    x = [r[0] / 1e4 for r in rows]
    ax.plot(x, [r[1]["annual"] * 100 for r in rows], "o-", color=C["sv"], lw=1.9, label="年化 %")
    ax.plot(x, [-r[1]["mdd"] * 100 for r in rows], "s--", color=C["fut"], lw=1.6,
            label="最大回撤 %（绝对值）")
    ax2 = ax.twinx()
    ax2.plot(x, [r[1]["calmar"] for r in rows], "^:", color=C["cs"], lw=1.6, label="Calmar")
    ax2.set_ylabel("Calmar")
    ax.set_xlabel("总资金（万元）")
    ax.set_ylabel("%")
    ax.set_xscale("log")
    ax.set_title("资金阶梯：200 万起可跑，500 万后收益/回撤趋于稳定")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "01_资金阶梯.png")
    plt.close(fig)


def fig_nav(legs, res):
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.6), height_ratios=[2.2, 1], sharex=True)
    ax = axes[0]
    for k, color, lw in [("5000000", C["cs"], 1.9), ("10000000", C["sv"], 1.4),
                         ("50000000", C["fut"], 1.2)]:
        p = res["mode_c"][k]
        r = series(legs, p["e"], p["margin"])
        ax.plot(r.index, nav(r).values, color=color, lw=lw,
                label=f"{int(k)/1e4:.0f} 万（年化 {p['annual']*100:.1f}%，Calmar {p['calmar']:.2f}）")
    for c in CH:
        ax.plot(legs.index, nav(legs[c]).values, color=C[c], lw=0.9, alpha=0.55,
                label=f"单腿：{NAME[c]}")
    ax.set_ylabel("净值（起点 1）")
    ax.set_title("四腿组合（不含国债）：不同资金规模的净值 vs 单腿净值")
    ax.legend(fontsize=8, loc="upper left")
    ax2 = axes[1]
    for k, color in [("5000000", C["cs"]), ("50000000", C["fut"])]:
        p = res["mode_c"][k]
        r = series(legs, p["e"], p["margin"])
        v = nav(r)
        dd = v / v.cummax() - 1
        ax2.fill_between(dd.index, dd.values, 0, color=color, alpha=0.15, lw=0)
        ax2.plot(dd.index, dd.values, color=color, lw=1.1, label=f"{int(k)/1e4:.0f} 万")
    ax2.set_ylabel("回撤")
    ax2.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "02_净值与回撤.png")
    plt.close(fig)


def fig_risk(legs, res):
    keys = ["2000000", "2500000", "5000000", "50000000"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    a = axes[0]
    x = np.arange(len(keys))
    bottom = np.zeros(len(keys))
    for c in CH:
        vals = np.array([res["mode_c"][k]["risk"].get(c, 0) * 100 for k in keys])
        a.bar(x, vals, 0.55, bottom=bottom, color=C[c], label=NAME[c])
        bottom += vals
    a.set_xticks(x, [f"{int(k)/1e4:.0f} 万" for k in keys])
    a.set_ylabel("风险贡献 %")
    a.set_title("风险贡献：资金越小，cs 腿越主导")
    a.legend(fontsize=8.5, loc="lower right")
    b = axes[1]
    for i, k in enumerate(keys):
        p = res["mode_c"][k]
        vals = [p["contrib"].get(c, 0) * 100 for c in CH]
        bottom = 0
        for c, v in zip(CH, vals):
            b.bar(i, v, 0.55, bottom=bottom, color=C[c])
            bottom += v
        b.text(i, bottom + 0.15, f"{p['annual']*100:.1f}%", ha="center", fontsize=8.5)
    b.set_xticks(range(len(keys)), [f"{int(k)/1e4:.0f} 万" for k in keys])
    b.set_ylabel("年化收益贡献 pp")
    b.set_title("收益贡献：资金越大，趋势腿越主导")
    fig.tight_layout()
    fig.savefig(FIG / "03_风险与收益贡献.png")
    plt.close(fig)


def fig_modes(res):
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    labels, ann, cal = [], [], []
    for k, v in res["mode_a"].items():
        labels.append(f"A {int(k)/1e4:.0f} 万")
        ann.append(v["annual"] * 100)
        cal.append(v["calmar"])
    for k, v in res["mode_c"].items():
        labels.append(f"C {int(k)/1e4:.0f} 万")
        ann.append(v["annual"] * 100)
        cal.append(v["calmar"])
    x = np.arange(len(labels))
    ax.bar(x, ann, 0.6, color=C["sv"], alpha=0.85, label="年化 %")
    ax2 = ax.twinx()
    ax2.plot(x, cal, "o-", color=C["cs"], lw=1.8, label="Calmar")
    ax2.set_ylabel("Calmar")
    ax.set_xticks(x, labels, rotation=35, fontsize=8.2)
    ax.set_ylabel("年化 %")
    ax.set_title("两种模式对比：A=cs/套利固定最小单位，C=随资金增长")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "04_模式对比.png")
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def build_md():
    res, legs = load()
    lg, mc, ma, mb = res["legs"], res["mode_c"], res["mode_a"], res["mode_b"]
    P = lambda v: f"{v*100:.2f}%"
    F = lambda v: f"{v:.2f}"

    rows_legs = "".join(
        f"| {NAME[c]} | {P(lg[c]['annual'])} | {P(lg[c]['vol'])} | {P(lg[c]['mdd'])} | "
        f"{F(lg[c]['calmar'])} | {F(lg[c]['sharpe'])} |\n" for c in CH)
    rows_c = "".join(
        f"| **{int(k)/1e4:.0f} 万** | {v['cs_contracts']:.0f} 手 | {v['arb_packages']:.0f} 包 | "
        f"{v['exposure']['sv']:.2f}× | {v['exposure']['fut']:.2f}× | {P(v['margin'])} | "
        f"**{P(v['annual'])}** | {P(v['vol'])} | **{P(v['mdd'])}** | **{F(v['calmar'])}** | "
        f"{P(v['risk']['cs'])} / {P(v['risk']['fut'])} |\n"
        for k, v in sorted(mc.items(), key=lambda kv: int(kv[0])))
    rows_a = "".join(
        f"| {int(k)/1e4:.0f} 万 | {P(v['exposure']['cs'])} | {P(v['exposure']['sv'])} | "
        f"{v['exposure']['fut']:.2f}× | {P(v['annual'])} | {P(v['mdd'])} | {F(v['calmar'])} |\n"
        for k, v in sorted(ma.items(), key=lambda kv: int(kv[0])))

    md = f"""# 四腿最低资金方案（卖方 + 趋势 + 套利 + 股指对冲，不含国债）

> 区间 {res['period']['start']} → {res['period']['end']}（{res['period']['days']} 个交易日）；
> 卖方用**可执行**口径（t+1 成交 + 整手取整）、cs 用**复刻权重/无前视**口径；闲置资金按 1.5%/年计息；
> 保证金率假设：卖方 25%、趋势 12%、套利 29%、cs 114%（股票全额 + IM 保证金）。

---

## 0. 结论

| 资金 | 能跑什么 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|---|
| **200 万** | 四腿各 1 个单位（极限，占用 96%，无缓冲） | 5.55% | -4.40% | 1.26 |
| **250 万** | 同上，占用降到 92% | 7.67% | -3.64% | **2.10** |
| **300 万** | 同上 | 9.67% | -4.11% | **2.35** |
| **500 万（推荐最低）** | cs 1 手 + 套利 1 包 + 卖方 ~2× + 趋势 0.6× | **13.70%** | **-5.33%** | **2.57** |
| 1000 万 | cs 2 手、套利 2 包 | 13.93% | -5.40% | 2.58 |
| 2000 万 | cs 4 手 | 14.61% | -5.72% | 2.55 |
| 5000 万 | cs 10 手、套利 3 包 | 14.79% | -5.82% | 2.54 |
| *92% 占用下收益最大化（cs/套利清零）* | *卖方 2.8× + 趋势 1.75×* | *26.40%* | *-13.16%* | *2.01* |

**一句话**：**200 万就能四腿全跑**（cs 1 手、套利 1 包、卖方 1 组、趋势 1~2 手），
**但推荐 500 万起步** —— 年化 13.7%、回撤 -5.3%、Calmar 2.57，且分散度够用。

---

## 1. 四条腿各自的表现（不含国债）

| 腿 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |
|---|---|---|---|---|---|
{rows_legs}

- **趋势腿**是收益主力（10.4%/年），但回撤也最大（-10.0%）。
- **卖方腿**最稳（Calmar 1.85、回撤仅 -1.25%），但可执行口径下年化只有 2.32%。
- **套利腿**在可执行口径下只剩 0.81%（Calmar 0.63），主要价值是与 cs 腿 **−0.36 负相关**（唯一有效的分散源）。
- **股指对冲腿**年化 6.50%、回撤 -8.31%、Calmar 0.78。

## 2. 每腿的最小交易单位（这是资金下限的来源）

| 腿 | 最小单位 | 名义 | 需要资金 |
|---|---|---|---|
| 中证1000 | 1 手 IM + 1 个篮子 | 股票 120 万 + IM 120 万 | **136.8 万**（股票全额 + 13.7 万保证金） |
| 期权套利 | 1 包（策略卡 11 包 = 396.7 万保证金 → 单包 36 万） | 约 124 万 | **36 万保证金** |
| 期权卖方 | 1 组 = 4 腿 × 1 手（商品期权 10~20 万/组） | 60~180 万 | **20 万保证金** |
| 期货趋势 | 1 个品种 1 手（rb 3.2 万 ~ au 50 万） | 3~50 万 | **3~6 万保证金** |

**加总**：136.8 + 36 + 20 + 3 ≈ **195 万**（占用 ~100%）→ **200 万是绝对下限**，
再留 8% 追保缓冲就是 **250~300 万**。

## 3. 资金阶梯（cs 手数/套利包数随资金增长，保证金压到 92%）

| 资金 | cs | 套利 | 卖方敞口 | 趋势敞口 | 占用 | 年化 | 波动 | 最大回撤 | Calmar | 风险贡献（cs/趋势） |
|---|---|---|---|---|---|---|---|---|---|---|
{rows_c}

![资金阶梯](figs/fig01_资金阶梯.png)

**读法**：
1. **200 万时 cs 占风险 101%**（因为它要 120 万篮子 + 保证金，占了资金的 68%），这时的"组合"其实是"股指对冲 + 一点卖方"，Calmar 1.26。
2. **250~300 万** cs 占比降到 40~60%，Calmar 升到 2.1~2.35。
3. **500 万是拐点**：cs 只占 24% 权重/12% 风险，趋势腿拿到 71% 风险权重但敞口只有 0.63×，
   组合变成"以趋势为主、卖方与套利压波动"的结构，Calmar 2.57。
4. **500 万以上再加钱，Calmar 反而略降**（2.58 → 2.54），因为新资金主要进了趋势腿（收益高但波动大）。

## 4. 另一种用法：cs/套利固定最小单位，其余全给卖方与趋势

| 资金 | cs 权重 | 卖方权重 | 趋势敞口 | 年化 | 最大回撤 | Calmar |
|---|---|---|---|---|---|---|
{rows_a}

资金越大，cs 权重被自动稀释（500 万 24% → 5000 万 2.4%），收益从 13.7% 升到 19.2%，但 Calmar 从 2.57 降到 2.18 ——
**这就是"要多赚还是要更稳"的选择**。

![模式对比](figs/fig04_模式对比.png)

## 5. 风险与收益贡献

![风险与收益贡献](figs/fig03_风险与收益贡献.png)
![净值与回撤](figs/fig02_净值与回撤.png)

## 6. 与"含国债版"的对比：去掉国债要付多少代价

| 版本 | 92% 占用下的年化 | 回撤 | Calmar |
|---|---|---|---|
| **四腿（不含国债）** | **13.7~14.8%** | -5.3~-5.8% | **2.54~2.58** |
| 五腿（含国债 0.65×） | {P(res['with_bond']['annual'])} | {P(res['with_bond']['mdd'])} | {F(res['with_bond']['calmar'])} |

**国债趋势是全组合"资金效率"最高的腿**（每 1% 保证金换 1.41pp 年化，四腿里最高的是趋势 0.87pp）。
去掉它，同样 92% 保证金占用下年化要少 7pp 左右 —— 但 Calmar 反而略高（2.54 vs 2.44），因为国债腿虽然效率高、也带来波动。
**如果只是起步阶段，可以先不上国债；资金到 5000 万以上再考虑加回。**

## 7. 必须注意的四点

1. **分散度 ≠ 回测**：170~200 万时卖方只有 1 组、趋势 1~2 个品种（回测是 11 组、18 品种），
   按 √N 估算卖方的 Sharpe 会降到约 1/3，**实际 Calmar 会比表里低**（估计 200 万 ≈ 1.0~1.2，300 万 ≈ 1.8~2.1，500 万 ≈ 2.3~2.5）。
2. **保证金率是估算值**：卖方 25%、套利 29%。实单里 MO 跨式约 16%、IO 铁鹰 est_margin 74 万（可能是"最坏损失"口径）。
   费率越低，同样占用能放的名义越大、收益越高；拿到券商真实费率后用 `portfolio/plan_min4.py` 重算。
3. **200 万时占用 96%**，几乎没缓冲，一个 -3% 的日波动就可能追保；这是"能跑"而不是"能安心跑"。
4. **套利在小资金下几乎不贡献收益**（0.81%/年 × 20% 权重 = 0.2pp），它的价值是分散（与 cs 相关 -0.36），
   但只有 1 包时分散效果有限 —— 想让它真正起作用，至少 3~5 包（保证金 110~180 万）。

## 8. 建议

| 阶段 | 资金 | 配置 | 预期 |
|---|---|---|---|
| 验证期 | 200~300 万 | cs 1 手 + 套利 1 包 + 卖方 1~2 组 + 趋势 1~2 品种 | 5.6~9.7% / -4% / Calmar 1.3~2.4 |
| 起步期（推荐） | **500~1000 万** | cs 1~2 手 + 套利 1~2 包 + 卖方 2~2.6× + 趋势 0.6~0.9× | **13.7~13.9% / -5.3~-5.4% / Calmar 2.57** |
| 成熟期 | 2000~5000 万 | cs 4~10 手 + 套利 2~3 包 + 卖方 2.1~2.2× + 趋势 0.7× | 14.6~14.8% / -5.7~-5.8% / Calmar 2.55 |
| 加国债 | 5000 万+ | 上面的基础上加 0.5~0.65× 国债 | 18~22% / -8~-9% / Calmar 2.44 |

---

## 9. 复现

```bat
cd /d D:\\tf3
python -m portfolio.plan_min4        :: 各模式与资金阶梯
python -m portfolio.report_min4      :: 本报告（4 图）
```

---

*历史回测，不构成投资建议。*
"""
    return md


CSS = """
body{max-width:1010px;margin:0 auto;padding:26px 32px;font-family:-apple-system,'Microsoft YaHei',sans-serif;
line-height:1.72;color:#1f2328;font-size:15px}
h1{font-size:26px;border-bottom:3px solid #8250df;padding-bottom:10px}
h2{font-size:21px;margin-top:30px;border-left:5px solid #8250df;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:12.6px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}
th{background:#f6f8fa}
tr:nth-child(even){background:#fbfcfd}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:12px 0}
code{background:#f6f8fa;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;font-size:12.5px;overflow-x:auto}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:0;padding:2px 14px;background:#fafbfc}
"""

FIGS = ["01_资金阶梯", "02_净值与回撤", "03_风险与收益贡献", "04_模式对比"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import markdown
    res, legs = load()
    fig_ladder(legs, res)
    fig_nav(legs, res)
    fig_risk(legs, res)
    fig_modes(res)

    (ARC / "figs").mkdir(exist_ok=True)
    for i, n in enumerate(FIGS, 1):
        p = FIG / f"{n}.png"
        if p.exists():
            shutil.copy2(p, ARC / "figs" / f"fig{i:02d}_{n.split('_',1)[1]}.png")

    md = build_md()
    (ARC / "00_四腿最低资金版.md").write_text(md, encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    hp = ARC / "00_四腿最低资金版.html"
    hp.write_text("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                  "<title>四腿最低资金版</title>"
                  f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    say("MD/HTML ->", hp)
    shutil.copy2(OUT / "plan_min4.json", ARC / "01_方案指标.json")
    shutil.copy2(OUT / "legs4.parquet", ARC / "02_四腿日收益.parquet")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        pdf = ARC / "00_四腿最低资金版.pdf"
        subprocess.run([str(edge), "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.as_uri()], check=False, timeout=300)
        say("PDF ->", pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
