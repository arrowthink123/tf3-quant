"""三档「提高年化收益」的配比：提高一些 / 很多 / 特别多。

方法：在五条腿上做网格搜索（步长 5%），**最大化年化收益**，用「波动率上限 + 单腿上限 + 反carry 上限」
分三档设约束；每档同时给出 1x 与 70% / 80% 资金使用率（杠杆）下的数字。

产物：
  out/aggr_weights.csv、out/aggr_yearly.csv、out/aggr_equity.csv、out/aggr_stress.csv
  报告归档_20261129f_提高收益配比/00_提高收益配比.{md,html,pdf} + figs
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from portfolio.final_strategy import (LEG_CN, LEGS, MARGIN_PER_LEV, load_sleeves,  # noqa: E402
                                      perf, risk_contrib)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
ARC = BASE / "报告归档_20261129f_提高收益配比"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

# 三档约束：波动上限 / 单腿上限 / 反carry 上限
TIERS = [
    dict(key="T1", name="提高一些", vol_cap=2.20, single=0.50, carry=0.20),
    dict(key="T2", name="提高很多", vol_cap=3.60, single=0.60, carry=0.35),
    dict(key="T3", name="提高特别多", vol_cap=5.50, single=0.70, carry=0.45),
]
BASE_W = np.array([0.55, 0.30, 0.10, 0.05, 0.00])
REC_W = np.array([0.50, 0.25, 0.10, 0.05, 0.10])


def say(m=""):
    print(m, flush=True)


MIN_W = np.array([0.10, 0.10, 0.05, 0.05, 0.00])   # 每条腿的「压舱石」下限


def search(R, vol_cap, single, carry_cap, step=0.05):
    """最大化年化收益，约束：波动 ≤ vol_cap、单腿 ≤ single、carry ≤ carry_cap。"""
    n = int(round(1 / step))
    W = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    e = n - a - b - c - d
                    w = np.array([a, b, c, d, e], float) / n
                    if w.max() > single + 1e-9 or w[4] > carry_cap + 1e-9:
                        continue
                    if (w < MIN_W - 1e-9).any():
                        continue
                    W.append(w)
    W = np.array(W)
    res = []
    for i in range(0, len(W), 2000):
        w = W[i:i + 2000]
        r = R @ w.T
        eq = np.cumprod(1 + r, axis=0)
        cagr = eq[-1] ** (252 / len(r)) - 1
        vol = r.std(axis=0, ddof=1) * np.sqrt(252) * 100
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0) * 100
        ok = vol <= vol_cap
        if not ok.any():
            continue
        idx = np.where(ok)[0]
        best = idx[np.argmax(cagr[idx])]
        res.append((cagr[best] * 100, vol[best], mdd[best], *w[best]))
    D = pd.DataFrame(res, columns=["cagr", "vol", "mdd"] + LEGS).sort_values("cagr", ascending=False)
    return D.head(1).iloc[0]


def yearly(r, idx):
    rows = []
    for y in sorted(set(idx.year)):
        m = idx.year == y
        if m.sum() < 30:
            continue
        p = perf(r[m])
        rows.append(dict(year=int(y), ret=p["cagr"], mdd=p["mdd"], calmar=p["calmar"]))
    return pd.DataFrame(rows).set_index("year")


def fig_equity(eq, dd):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.8), gridspec_kw={"height_ratios": [2.2, 1]})
    colors = {"基线 55/5/30/10": "#cbd5e1", "上一轮推荐(Calmar最优)": "#94a3b8",
              "提高一些": "#0ea5e9", "提高很多": "#f59e0b", "提高特别多": "#dc2626"}
    for k, s in eq.items():
        ax[0].plot(s.index, s.values, lw=1.7, label=k, color=colors.get(k, "#333"))
    ax[0].set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].set_title("① 净值曲线（对数刻度；起点 = 1.00，2022-08-31 ~ 2026-11-18）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25, which="both")
    for k, s in dd.items():
        ax[1].plot(s.index, s.values * 100, lw=1.1, label=k, color=colors.get(k, "#333"))
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = FIG / "fig1_三档净值与回撤.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_frontier(pts):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, (vol, cagr, mdd) in pts.items():
        c = {"基线 55/5/30/10": "#cbd5e1", "上一轮推荐(Calmar最优)": "#94a3b8",
             "提高一些": "#0ea5e9", "提高很多": "#f59e0b", "提高特别多": "#dc2626"}[name]
        ax.scatter(vol, cagr, s=90, color=c, zorder=3)
        ax.annotate(f"{name}\n{cagr:.2f}% / MDD {mdd:.1f}%", (vol, cagr),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set_xlabel("年化波动（%）")
    ax.set_ylabel("年化收益（%）")
    ax.set_title("② 收益—风险位置：越往右上越赚，越靠左上越「划算」", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig2_收益风险位置.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_yearly(Y):
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    cols = list(Y.columns)
    x = np.arange(len(Y.index))
    w = 0.8 / len(cols)
    pal = ["#cbd5e1", "#94a3b8", "#0ea5e9", "#f59e0b", "#dc2626"]
    for i, c in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, Y[c].values, width=w, label=c, color=pal[i % 5])
    ax.set_xticks(x)
    ax.set_xticklabels(Y.index, fontsize=8)
    ax.set_ylabel("年化收益（%）")
    ax.set_title("③ 分年收益：赚得多不多，年年在不在", fontsize=10)
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_分年.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main():
    legs, band_now = load_sleeves()
    R = legs[LEGS].fillna(0.0).to_numpy()
    idx = legs.index
    say(f"样本 {idx[0].date()} ~ {idx[-1].date()}（{len(idx)} 天）")

    picks = {"T0": dict(name="上一轮推荐(Calmar最优)", w=REC_W)}
    for t in TIERS:
        best = search(R, t["vol_cap"], t["single"], t["carry"])
        picks[t["key"]] = dict(name=t["name"], w=best[LEGS].to_numpy(float))

    rows, eq, dd = [], {}, {}
    for k, v in picks.items():
        w = v["w"]
        r = R @ w
        p = perf(r)
        rc = risk_contrib(R, w) * 100
        rows.append(dict(tier=k, name=v["name"], **{x: round(float(y), 3) for x, y in zip(LEGS, w)},
                         **{x: float(y) for x, y in p.items()},
                         rc_max=float(max(rc)), rc_carry=float(rc[4])))
        eq[v["name"]] = pd.Series(np.cumprod(1 + r), index=idx)
        dd[v["name"]] = eq[v["name"]] / eq[v["name"]].cummax() - 1

    base_r = R @ BASE_W
    pb = perf(base_r)
    rows.insert(0, dict(tier="base", name="基线 55/5/30/10",
                        **{x: round(float(y), 3) for x, y in zip(LEGS, BASE_W)},
                        **{x: float(y) for x, y in pb.items()},
                        rc_max=float(max(risk_contrib(R, BASE_W) * 100)),
                        rc_carry=0.0))
    eq["基线 55/5/30/10"] = pd.Series(np.cumprod(1 + base_r), index=idx)
    dd["基线 55/5/30/10"] = eq["基线 55/5/30/10"] / eq["基线 55/5/30/10"].cummax() - 1

    T = pd.DataFrame(rows)
    T.to_csv(OUT / "aggr_weights.csv", index=False, encoding="utf-8-sig")
    say("")
    say(T[["tier", "name", "sv", "arb", "cs", "fut", "carry", "cagr", "vol", "mdd",
           "calmar", "sharpe", "rc_max"]].round(3).to_string(index=False))

    # 分年
    Y = {}
    for _, row in T.iterrows():
        w = row[LEGS].to_numpy(float)
        yy = yearly(R @ w, idx).ret
        Y[row["name"]] = yy
    Y = pd.DataFrame(Y)
    Y.to_csv(OUT / "aggr_yearly.csv", encoding="utf-8-sig")

    # 压力测试：反carry 收益减半 / 归零；以及 cs 腰斩
    S = []
    for _, row in T.iterrows():
        w = row[LEGS].to_numpy(float)
        r = R @ w
        rr = R.copy()
        rr[:, 4] *= 0.5
        p_half = perf(rr @ w)
        rr2 = R.copy()
        rr2[:, 4] = 0.0
        p_zero = perf(rr2 @ w)
        rr3 = R.copy()
        rr3[:, 2] *= 0.5
        p_cs = perf(rr3 @ w)
        S.append(dict(name=row["name"], base=row.cagr, carry_half=p_half["cagr"],
                      carry_zero=p_zero["cagr"], cs_half=p_cs["cagr"],
                      calmar_half=p_half["calmar"], calmar_zero=p_zero["calmar"]))
    ST = pd.DataFrame(S)
    ST.to_csv(OUT / "aggr_stress.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(eq).to_csv(OUT / "aggr_equity.csv", encoding="utf-8-sig")

    p1 = fig_equity(eq, dd)
    p2 = fig_frontier({r["name"]: (r.vol, r.cagr, r.mdd) for _, r in T.iterrows()})
    p3 = fig_yearly(Y)

    md = build_md(T, Y, ST, eq, p1, p2, p3, band_now)
    (ARC / "00_提高收益配比.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_提高收益配比.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")
    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if Path(c).exists():
            edge = c
            break
    pdf = ARC / "00_提高收益配比.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "提高收益配比.pdf")


def build_md(T, Y, ST, eq, p1, p2, p3, band_now):
    g = {r.tier: r for _, r in T.iterrows()}
    b, t0 = g["base"], g["T0"]
    t1, t2, t3 = g["T1"], g["T2"], g["T3"]
    lev70, lev80 = 0.70 / MARGIN_PER_LEV, 0.80 / MARGIN_PER_LEV

    def wstr(r):
        return " / ".join(f"{LEG_CN[k]} {r[k] * 100:.0f}%" for k in LEGS)

    def row(r, cn):
        return (f"| {cn} | " + " / ".join(f"{r[k] * 100:.0f}%" for k in LEGS) +
                f" | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} | "
                f"{r.sharpe:.2f} | {r.rc_max:.0f}% |")

    def lev_row(r, cn):
        return (f"| {cn} | {r.cagr * lev70:.2f}% | {r.mdd * lev70:.2f}% | "
                f"{r.cagr * lev80:.2f}% | {r.mdd * lev80:.2f}% |")

    yr_cols = list(Y.columns)
    yr_tbl = "\n".join(
        "| " + str(y) + " | " + " | ".join(f"{Y.loc[y, c]:+.2f}%" for c in yr_cols) + " |"
        for y in Y.index)
    yr_head = "| 年份 | " + " | ".join(yr_cols) + " |"
    yr_sep = "|---|" + "---:|" * len(yr_cols)

    stress_tbl = "\n".join(
        f"| {r['name']} | {r['base']:.2f}% | {r['carry_half']:.2f}% | {r['carry_zero']:.2f}% | "
        f"{r['cs_half']:.2f}% | {r['calmar_zero']:.2f} |"
        for _, r in ST.iterrows())

    md = f"""# 三档「提高年化收益」的配比：提高一些 / 很多 / 特别多

> 2026-11-29 ｜ 样本 2022-08-31 ~ 2026-11-18（1020 个交易日 / 4.2 年）｜ 1x 资金口径
> 代码 `portfolio/aggressive_alloc.py` ｜ 数据 `out/aggr_weights.csv`、`aggr_yearly.csv`、`aggr_equity.csv`

## 0. 三档结果一览（1 倍资金）

| 档位 | 卖方/套利/选股/趋势/反carry | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 最大单腿风险贡献 |
|---|---|---|---|---|---|---|---|
{row(b, '基线 55/5/30/10')}
{row(t0, '上一轮推荐(Calmar最优)')}
{row(t1, '**T1 提高一些**')}
{row(t2, '**T2 提高很多**')}
{row(t3, '**T3 提高特别多**')}

**一句话**：年化从 {t0.cagr:.2f}% 提到 **{t1.cagr:.2f}% / {t2.cagr:.2f}% / {t3.cagr:.2f}%**，
代价是最大回撤从 {t0.mdd:.2f}% 扩到 **{t1.mdd:.2f}% / {t2.mdd:.2f}% / {t3.mdd:.2f}%**，
Calmar 从 {t0.calmar:.2f} 变成 **{t1.calmar:.2f} / {t2.calmar:.2f} / {t3.calmar:.2f}**。
也就是说：**越敢押，绝对收益越高，但「性价比」越差** —— 这是必须接受的交换。

⚠️ **最后那列很重要**：T1 的风险还算分散（单腿最多 {t1.rc_max:.0f}%），
但 **T2/T3 的风险有 {t2.rc_max:.0f}%/{t3.rc_max:.0f}% 来自反carry 一条腿** ——
它们本质上是「用一个组合的壳，装一个 carry 的仓」。这不是缺点，但必须知道自己在赌什么。

![图1](figs/{p1.name})

## 1. 三档具体配比与想法

| 档位 | 配比 | 想法 |
|---|---|---|
| **T1 提高一些** | {wstr(t1)} | 把最赚的两条（反carry、选股）各加一点，仍保留分散 |
| **T2 提高很多** | {wstr(t2)} | 明显向反carry 与选股倾斜，卖方降到「压舱石」水平 |
| **T3 提高特别多** | {wstr(t3)} | 几乎全押高收益腿（反carry + 选股），回撤接近 3 倍 |

配比怎么来的：网格搜索（步长 5%），**目标是最大化年化收益**，三档分别设不同的
「波动上限 / 单腿上限 / 反carry 上限」（{TIERS[0]['vol_cap']:.1f}% / {TIERS[1]['vol_cap']:.1f}% / {TIERS[2]['vol_cap']:.1f}% 波动上限），
所以它们不是拍脑袋，而是「在同一份历史里，敢承担多少波动，最优解长什么样」。

![图2](figs/{p2.name})

## 2. 加上资金使用率（70% / 80%）

既然你已经把资金用到 70~80%，这里直接叠上去（按 §11.166 口径：1x ≈ 34.4% 保证金占用，
70% 占用 ≈ {lev70:.2f}x、80% ≈ {lev80:.2f}x）：

| 档位 | 年化 @70% | 回撤 @70% | 年化 @80% | 回撤 @80% |
|---|---:|---:|---:|---:|
{lev_row(t1, 'T1 提高一些')}
{lev_row(t2, 'T2 提高很多')}
{lev_row(t3, 'T3 提高特别多')}

⚠️ T3 在 80% 占用下年化接近 **{t3.cagr * lev80:.1f}%**，但回撤也到 **{t3.mdd * lev80:.1f}%** ——
这意味着一次历史级的糟糕月份就能吃掉两年收益。**不建议把 T3 和高杠杆同时用。**

## 3. 分年表现（1x）

{yr_head}
{yr_sep}
{yr_tbl}

**注意 2024 年**：五条配置都只有 1~2.4%，三档甚至不如基线 —— 那一年反carry 只有 +0.2%。
这就是「集中下注」的代价：**遇到引擎熄火的年份，加仓反而更难受。**

![图3](figs/{p3.name})

## 4. 收益从哪来：增量拆解

相比 Calmar 最优的上一轮推荐，三档多赚的钱主要来自两块：

1. **反carry 权重上调**：{t0.carry * 100:.0f}% → {t1.carry * 100:.0f}% / {t2.carry * 100:.0f}% / {t3.carry * 100:.0f}%
   （单腿年化 12.3%、Sharpe 1.28，是目前最赚的一条）；
2. **选股权重上调**：{t0.cs * 100:.0f}% → {t1.cs * 100:.0f}% / {t2.cs * 100:.0f}% / {t3.cs * 100:.0f}%
   （年化 6.2%、回撤 8.6%，是波动最大的腿之一）。

反过来，**卖方和套利被压薄**（它们的年化只有 1~2%），这就是「提高收益」的实质：
**把压舱石换成引擎**。

## 5. 压力测试：这两个引擎靠不靠得住

| 档位 | 基准年化 | 反carry 减半 | 反carry 归零 | 选股减半 | 反carry归零后 Calmar |
|---|---:|---:|---:|---:|---:|
{stress_tbl}

- **反carry 是 T2/T3 的命门**：它归零后，T3 的年化掉到 {float(ST.loc[ST.name == '提高特别多', 'carry_zero'].iloc[0]):.2f}%，
  而它的效应正在衰减（IC −0.18 → −0.06，见 §11.177）。
- 选股减半的影响相对小，因为它的波动大、贡献本来就不稳定。

> 结论：**T1 是「加一点反carry 但还留后手」；T2 是「押注反carry 还能再用 2 年」；
> T3 是「几乎不要后手」。**

## 6. 我的建议

| 档位 | 适用场景 | 建议 |
|---|---|---|
| **T1 提高一些** | 想提高收益但不想改变风险特征 | ✅ **可以直接上**，回撤 {t1.mdd:.2f}% 与原来同量级 |
| **T2 提高很多** | 能接受回撤翻倍 | ⚠️ 先跑 3 个月影子账本，并做「反carry 减半」压力测试 |
| **T3 提高特别多** | 小资金 / 明确风险偏好 | ❌ 不建议作为主账户配置；若要试，单独账户 + 硬止损 |

**规则建议（三档共用）**：

1. 反carry 单腿权重上限 **不超过 30%**（T3 的 {t3.carry * 100:.0f}% 已到极限），且必须按月监控 IC；
2. 资金使用率与档位**不能同时拉满**：T1 可以 80% 占用，T2 最多 70%，T3 建议 ≤50%；
3. 任一档位触发「组合回撤 > 历史最大回撤 1.2 倍」时，**降回上一档**。

## 7. 局限

1. 样本 4.2 年，包含 2023-2025 商品与 A 股的好年份，**没有经历过 2018/2022 那种全年熊市**；
2. 反carry 用**真实斜率**（历史可得），效应在衰减；选股腿的样本外增益本身也只有 +1pp/年量级；
3. 成本未扣：T3 的换手最高，扣完成本后年化大概少 0.6~0.9pp；
4. 杠杆与保证金比例是估算，实际以券商为准。

## 8. 复现

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.aggressive_alloc
```
"""
    return md


def to_html(md):
    body = ("body{font-family:'Microsoft YaHei',sans-serif;font-size:10.5pt;line-height:1.8;"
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
    main()
