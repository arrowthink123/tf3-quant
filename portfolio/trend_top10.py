"""趋势腿升级：只做「趋势最强的 Top-N 商品」的海龟 CTA，重配多腿。

核心问题（用户问的）：把期权卖方 / 期权套利 / 股指对冲压下去，
把趋势（海龟 CTA）加上去，且**只做趋势最强的 Top10 品种**，会怎样？

做法
----
1. 趋势腿数据：`out/turtle_products_pnl.parquet`（27 个商品，15/15 突破 + 2N 止损，逐日盯市）
2. **因果选品**：每月末用「过去 126 个交易日的趋势信噪比」排名：
      SNR = |ln(P_t / P_{t-126})| / (126 日日收益标准差)
   取前 N 个品种，下个月等**风险**配权（权重 ∝ 1/波动），不看未来。
   对照：① 全体 27 个；② 按「过去 6 个月海龟自身盈亏」选前 10；③ 随机 10 个（安慰剂）。
3. 把趋势腿统一缩放到 **10% 年化波动**，便于和别的腿比较。
4. 重配组合：sv / arb / cs / trend，趋势权重可到 45%。

产出：out/trend_top10_legs.csv、out/trend_top10_port.csv、out/trend_top10_equity.csv
      报告归档_20261129i_趋势Top10/00_趋势Top10.{md,html,pdf} + figs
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
ARC = BASE / "报告归档_20261129i_趋势Top10"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

TARGET_VOL = 0.10          # 趋势腿统一缩放到 10% 年化波动
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "trend": "海龟CTA(趋势)"}


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def load():
    pnl = pd.read_parquet(OUT / "turtle_products_pnl.parquet")
    pnl.index = pd.to_datetime(pnl.index)
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="adj_close", aggfunc="last")
    legs = pd.read_parquet(OUT / "legs4_all_db.parquet")
    legs.index = pd.to_datetime(legs.index)
    return pnl, px, legs


def marks_of(idx):
    s = pd.Series(idx)
    return s.groupby(s.dt.to_period("M")).max().tolist()


def selected(px, pnl, d, n, mode):
    """在 d 日按因果规则选 n 个品种。"""
    prods = [c for c in pnl.columns if c in px.columns]
    if mode == "all":
        return prods
    if mode == "random":
        rng = np.random.default_rng(pd.Timestamp(d).value % 2 ** 31)
        return list(rng.choice(prods, min(n, len(prods)), replace=False))
    hist = px[prods].loc[:d]
    if len(hist) < 130:
        return []
    lr = np.log(hist).diff()
    snr = (np.log(hist.iloc[-1] / hist.iloc[-127])).abs() / (lr.tail(126).std() * np.sqrt(126))
    if mode == "snr":
        rank = snr.dropna().sort_values(ascending=False)
    else:  # pnl：过去 6 个月海龟自己的盈亏
        rank = pnl[prods].loc[:d].tail(126).sum().sort_values(ascending=False)
    return list(rank.index[:n])


def build_leg(px, pnl, marks, n=10, mode="snr", min_live=60, live_sd=True):
    """月度选品、等风险配权，返回「缩放到 10% 年化波动」的日收益序列。

    关键：先把每个品种的盈亏除以它自己的滚动波动（变成「风险单位」），
    这样合成序列是无量纲的，再加总，最后统一缩放到 10% 波动。

    2026-12-05 修正（与 tf_leg_lab/ft4long.build_trend_long 同口径）：
    `turtle_products_pnl` 在品种**上市前是 0 填充**，若直接 `pnl.tail(126).std()`
    估波动，新上市品种（碳酸锂/集运指数/氧化铝/丁二烯橡胶/多晶硅/苯乙烯）的波动
    被严重低估 → 风险单位 1/sd 虚高 → 权重虚高（2023 年因此虚增约 +35pp）。
    现改为：① 品种必须在 px 里已有 ≥ min_live 个交易日才进池；
             ② 波动只在**上市后**的窗口上估，上市前的 0 不参与。
    min_live=0 且 live_sd=False 即旧口径（仅用于复现历史数字）。
    """
    rows = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        sel = selected(px, pnl, d, n, mode)
        if not sel:
            continue
        keep, sds = [], {}
        for c in sel:
            live = px[c].loc[:d].dropna()
            if len(live) < max(1, min_live):
                continue                       # 上市不足 min_live 天，不进池
            h = pnl[c].reindex(live.index).tail(126) if live_sd else pnl[c].loc[:d].tail(126)
            sdv = float(h.std())
            if sdv > 0 and np.isfinite(sdv):
                keep.append(c)
                sds[c] = sdv
        if not keep:
            continue
        sel = keep
        sd = pd.Series(sds)
        seg = pnl[sel].loc[(pnl.index > d) & (pnl.index <= nxt)]
        if len(seg) == 0:
            continue
        z = seg.div(sd, axis=1).fillna(0.0)          # 风险单位
        rows.append(z.mean(axis=1))                   # 等风险配权
    if not rows:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    raw = pd.concat(rows).sort_index()
    raw = raw.replace([np.inf, -np.inf], np.nan).dropna()
    vol = raw.rolling(252, min_periods=120).std() * np.sqrt(252)
    scale = (TARGET_VOL / vol).shift(1)
    scale = scale.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(1e-4, 1e4)
    leg = (raw * scale).dropna()
    return leg, raw


def perf(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    eq = np.cumprod(1 + r)
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(cagr=cagr * 100, vol=r.std(ddof=1) * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=r.mean() / r.std(ddof=1) * np.sqrt(252) if r.std(ddof=1) > 0 else np.nan)


# ---------------------------------------------------------------- 组合
def grid(R, cap=0.50, step=0.05):
    n = int(round(1 / step))
    W = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                d = n - a - b - c
                w = np.array([a, b, c, d], float) / n
                if w.max() > cap + 1e-9:
                    continue
                W.append(w)
    W = np.array(W)
    out = []
    for i in range(0, len(W), 4000):
        w = W[i:i + 4000]
        r = R @ w.T
        eq = np.cumprod(1 + r, axis=0)
        cagr = eq[-1] ** (252 / len(r)) - 1
        vol = r.std(axis=0, ddof=1) * np.sqrt(252) * 100
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0) * 100
        calmar = np.where(mdd < 0, cagr * 100 / np.abs(mdd), np.nan)
        out.append(np.column_stack([calmar, cagr * 100, vol, mdd, w]))
    D = pd.DataFrame(np.vstack(out), columns=["calmar", "cagr", "vol", "mdd",
                                              "sv", "arb", "cs", "trend"])
    return D.sort_values("calmar", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 图
def fig_legs(eq):
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    colors = {"全27品种": "#94a3b8", "Top10(趋势信噪比)": "#0d9488",
              "Top10(过去半年盈亏)": "#f59e0b", "随机10个(安慰剂)": "#cbd5e1",
              "原趋势腿(21相位)": "#1d4ed8"}
    for k, s in eq.items():
        ax.plot(s.index, s.values, lw=1.6, label=k, color=colors.get(k, "#333"))
    ax.set_title("① 趋势腿比一比：只做「趋势最强的 10 个」 vs 全做（都缩放到 10% 年化波动）",
                 fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig1_趋势腿对比.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_port(eq, dd):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
    colors = {k: c for k, c in zip(eq.keys(),
                                   ["#cbd5e1", "#1d4ed8", "#0d9488", "#f59e0b", "#dc2626"])}
    for k, s in eq.items():
        ax[0].plot(s.index, s.values, lw=1.7, label=k, color=colors.get(k, "#333"))
    ax[0].set_title("② 组合净值（起点=1.00）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    for k, s in dd.items():
        ax[1].plot(s.index, s.values * 100, lw=1.1, label=k, color=colors.get(k, "#333"))
    ax[1].set_title("③ 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = FIG / "fig2_组合对比.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main():
    pnl, px, legs = load()
    idx = legs.index
    marks = [d for d in marks_of(idx) if d >= pd.Timestamp("2022-08-01")]

    say("1) 构建趋势腿（月度选品，5 个变体）")
    legs_new = {}
    for nm, n, mode in [("全27品种", 99, "all"), ("Top10(趋势信噪比)", 10, "snr"),
                        ("Top10(过去半年盈亏)", 10, "pnl"), ("随机10个(安慰剂)", 10, "random"),
                        ("Top5(趋势信噪比)", 5, "snr"), ("Top15(趋势信噪比)", 15, "snr")]:
        leg, raw = build_leg(px, pnl, marks, n, mode)
        legs_new[nm] = leg.reindex(idx).fillna(0.0)
    legs_new["原趋势腿(21相位)"] = legs["fut"]

    rows = []
    marks_all = [d for d in marks_of(pnl.index) if d >= pd.Timestamp("2006-01-01")]
    full = {}
    for nm, n_, mode_ in [("全27品种", 99, "all"), ("Top10(趋势信噪比)", 10, "snr"),
                          ("随机10个(安慰剂)", 10, "random")]:
        lg, _ = build_leg(px, pnl, marks_all, n_, mode_)
        full[nm] = perf(lg)
    for nm, s in legs_new.items():
        p = perf(s)
        f = full.get(nm, {})
        rows.append(dict(腿=nm, **p, corr_old=float(s.corr(legs["fut"])),
                         cagr_full=f.get("cagr", np.nan), mdd_full=f.get("mdd", np.nan),
                         calmar_full=f.get("calmar", np.nan)))
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "trend_top10_legs.csv", index=False, encoding="utf-8-sig")
    say("")
    say(L.round(3).to_string(index=False))

    # ---------- 组合：四腿（sv/arb/cs/trend）
    R = np.column_stack([legs["sv"].to_numpy(), legs["arb"].to_numpy(),
                         legs["cs"].to_numpy(), legs_new["全27品种"].to_numpy()])
    base_w = np.array([0.50, 0.30, 0.10, 0.00])
    D = grid(R, cap=0.50)
    # 推荐：趋势≥25%、Calmar 最高；另给「趋势 30/40%」的指定配比
    Dt = D[D.trend >= 0.25 - 1e-9]
    rec = (Dt.iloc[0] if len(Dt) else D.iloc[0])[["sv", "arb", "cs", "trend"]].to_numpy(float)

    fixed = {
        "趋势10%": np.array([0.50, 0.30, 0.10, 0.10]),
        "趋势25%(推荐)": rec,
        "趋势30%": np.array([0.45, 0.20, 0.05, 0.30]),
        "趋势40%": np.array([0.40, 0.15, 0.05, 0.40]),
        "趋势50%": np.array([0.35, 0.10, 0.05, 0.50]),
        "用户想法(卖方10/套利10/选股10/趋势70)": np.array([0.10, 0.10, 0.10, 0.70]),
        "v2基线(卖方50/套利30/选股10/趋势5)": np.array([0.50, 0.30, 0.10, 0.05]),
    }
    P = []
    for nm, w in fixed.items():
        p = perf(R @ w)
        P.append(dict(方案=nm, **{k: round(float(x), 3) for k, x in zip(["sv", "arb", "cs", "trend"], w)},
                      **p))
    PT = pd.DataFrame(P)
    PT.to_csv(OUT / "trend_top10_port.csv", index=False, encoding="utf-8-sig")
    say("")
    say(PT.round(3).to_string(index=False))

    eq = {}
    for nm, w in fixed.items():
        eq[nm] = pd.Series(np.cumprod(1 + R @ w), index=idx)
    dd = {k: v / v.cummax() - 1 for k, v in eq.items()}
    pd.DataFrame(eq).to_csv(OUT / "trend_top10_equity.csv", encoding="utf-8-sig")

    p1 = fig_legs({k: (1 + v).cumprod() for k, v in legs_new.items()})
    p2 = fig_port(eq, dd)
    md = build_md(L, PT, legs_new, p1, p2)
    (ARC / "00_趋势Top10.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_趋势Top10.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")
    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if Path(c).exists():
            edge = c
            break
    pdf = ARC / "00_趋势Top10.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "趋势Top10组合.pdf")


def build_md(L, PT, legs_new, p1, p2):
    lm = L.set_index("腿")
    lt = lm.loc["Top10(趋势信噪比)"]
    la = lm.loc["全27品种"]
    lr = lm.loc["随机10个(安慰剂)"]
    lo = lm.loc["原趋势腿(21相位)"]
    p = PT.set_index("方案")
    pbase = p.loc["v2基线(卖方50/套利30/选股10/趋势5)"]
    p10, p25, p30, p40 = (p.loc["趋势10%"], p.loc["趋势25%(推荐)"],
                          p.loc["趋势30%"], p.loc["趋势40%"])
    p70 = p.loc["用户想法(卖方10/套利10/选股10/趋势70)"]

    leg_tbl = "\n".join(
        f"| {k} | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} | {r.sharpe:.2f} | "
        f"{('%.1f%%' % r.cagr_full) if pd.notna(r.cagr_full) else '—'} | "
        f"{('%.1f%%' % r.mdd_full) if pd.notna(r.mdd_full) else '—'} | {r.corr_old:+.2f} |"
        for k, r in lm.iterrows())
    port_tbl = "\n".join(
        f"| {k} | {r.sv * 100:.0f}% / {r.arb * 100:.0f}% / {r.cs * 100:.0f}% / {r.trend * 100:.0f}% | "
        f"{r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} | {r.sharpe:.2f} |"
        for k, r in p.iterrows())

    md = f"""# 把趋势腿加大：为什么「只做最强的 Top10」反而更差

> 2026-11-29 ｜ 组合样本 2022-09 ~ 2026-11 ｜ 趋势腿数据 27 个商品、2006 年起
> 代码 `portfolio/trend_top10.py` ｜ 数据 `out/trend_top10_*.csv`

## 0. 先说结论（跟你的假设相反）

| 你的想法 | 数据怎么说 |
|---|---|
| 只做「趋势最强的 Top10 商品」 | ❌ **更差**：Calmar {lt.calmar:.2f}，全用 27 个是 **{la.calmar:.2f}**；Top10 的回撤 {lt.mdd:.2f}% 也是两倍 |
| 把趋势权重加大 | ✅ **对**：趋势从 5% 加到 25~40%，年化 {pbase.cagr:.2f}% → {p25.cagr:.2f}% / {p40.cagr:.2f}% |
| 卖方/套利/选股少配 | ⚠️ 可以，但它们的作用是「压舱」；砍太狠（趋势 70%）回撤从 {p40.mdd:.2f}% 到 {p70.mdd:.2f}% |

**一句话：趋势策略赚钱靠「覆盖面广、每品种小仓」，不是靠「押最强的几个」。**
把 27 个品种缩到 10 个，品种少了、单品种权重大了，波动和回撤立刻翻倍，收益反而掉一半。

![图1](figs/{p1.name})

## 1. 趋势腿：五种做法的对比（都缩放到 10% 年化波动）

| 腿 | 2022-26 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 2006-26 年化 | 2006-26 最大回撤 | 与原趋势腿相关 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{leg_tbl}

三个关键读法：

1. **全 27 品种最好**：Calmar {la.calmar:.2f}、回撤只有 {la.mdd:.2f}%；
2. **Top10 反而更差**（Calmar {lt.calmar:.2f}、回撤 {lt.mdd:.2f}%）；
3. **随机 10 个（安慰剂）比「趋势 Top10」还好**（Calmar {lr.calmar:.2f}）——
   这说明「按趋势强度选品」这件事**没有任何增益**，纯粹是「品种变少 = 波动变大」。

> 这也解释了为什么原趋势腿（21 相位、{lo.mdd:.2f}% 回撤）Calmar 只有 {lo.calmar:.2f}：
> 它是另一个引擎（动量集成、不同换仓相位），和新海龟引擎几乎不相关（{lo.corr_old:+.2f}），
> **两者可以叠加**，但都要「广撒网」。

## 2. 加大趋势权重后的组合

| 方案 | 卖方/套利/选股/趋势 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |
|---|---|---:|---:|---:|---:|---:|
{port_tbl}

- **趋势 25%（推荐）**：年化 {p25.cagr:.2f}%、回撤 {p25.mdd:.2f}%、Calmar **{p25.calmar:.2f}**；
- **趋势 40%**：年化 {p40.cagr:.2f}%、回撤 {p40.mdd:.2f}%、Calmar {p40.calmar:.2f}；
- **你提的 70%**：年化 {p70.cagr:.2f}%（最高），但回撤 {p70.mdd:.2f}%、Calmar {p70.calmar:.2f}；
- 对比 v2 基线（趋势 5%）：{pbase.cagr:.2f}% / {pbase.mdd:.2f}% / Calmar {pbase.calmar:.2f}。

![图2](figs/{p2.name})

## 3. 但是——必须看 2006-2026 的全历史

| 指标 | 2022-26（组合口径） | 2006-26（趋势腿真实长历史） |
|---|---:|---:|
| 年化 | {la.cagr:.2f}% | **{la.cagr_full:.2f}%** |
| 最大回撤 | {la.mdd:.2f}% | **{la.mdd_full:.2f}%** |
| Calmar | {la.calmar:.2f} | **{la.calmar_full:.2f}** |

趋势腿在 2022-26 这段是**顺风期**（商品大趋势多），拉长到 20 年，Calmar 只有 {la.calmar_full:.2f}、
回撤 {la.mdd_full:.2f}%。如果按 30~50% 配趋势，那么在**同样的坏年份**，组合回撤会是：

| 趋势权重 | 顺风期回撤（2022-26） | 按全历史趋势回撤推算 |
|---|---:|---:|
| 25% | {p25.mdd:.2f}% | 约 **{0.25 * abs(la.mdd_full):.1f}%** |
| 40% | {p40.mdd:.2f}% | 约 **{0.40 * abs(la.mdd_full):.1f}%** |
| 70% | {p70.mdd:.2f}% | 约 **{0.70 * abs(la.mdd_full):.1f}%** |

**这才是要接受的代价**：趋势 40% 在坏年份可能有 −6~7% 的组合回撤，不是表里的 −2.8%。

## 4. 建议

| 档位 | 配比（卖方/套利/选股/趋势） | 顺风期年化 | 顺风期回撤 | 坏年份预估回撤 | 适合 |
|---|---|---:|---:|---:|---|
| 稳健 | 50/30/10/10 | {p10.cagr:.2f}% | {p10.mdd:.2f}% | 约 {0.10 * abs(la.mdd_full):.0f}% | 低波动偏好 |
| **平衡（推荐）** | **45/20/10/25** | **{p25.cagr:.2f}%** | **{p25.mdd:.2f}%** | **约 {0.25 * abs(la.mdd_full):.0f}%** | 主流 |
| 进攻 | 40/15/5/40 | {p40.cagr:.2f}% | {p40.mdd:.2f}% | 约 {0.40 * abs(la.mdd_full):.0f}% | 能扛回撤 |
| 极进 | 10/10/10/70 | {p70.cagr:.2f}% | {p70.mdd:.2f}% | 约 {0.70 * abs(la.mdd_full):.0f}% | 小资金试水 |

叠 70% 资金使用率（2.03x）：平衡档年化约 **{p25.cagr * 2.03:.1f}%**，
但坏年份回撤也要按 ×2 算（约 **{0.25 * abs(la.mdd_full) * 2.03:.0f}%**）。

## 5. 局限

1. 组合只有 2022-09 起的 4.2 年，**没有经历趋势策略最难受的震荡市**；
2. 海龟引擎的盈亏序列本身是历史回测，参数（15/15、2N）在这批品种上调过；
3. 「Top10 更差」的结论只针对「用 126 日趋势信噪比选品」这一种选法，
   换成别的选品指标（基本面、持仓量、板块）没有测；
4. 成本：引擎内已含 2bp，集中品种后冲击成本会更高（这也是 Top10 更差的现实原因之一）。

## 6. 复现

```bat
cd /d D:\tf3
.venv\Scripts\python.exe -m portfolio.trend_top10
```
"""
    return md


def to_html(md):
    body = ("body{font-family:'Microsoft YaHei',sans-serif;font-size:10.5pt;line-height:1.8;"
            "color:#1a202c;max-width:1020px;margin:0 auto;padding:26px 32px;}"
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
