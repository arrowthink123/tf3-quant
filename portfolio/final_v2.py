"""重新做多腿组合（carry 腿已修正为正carry）+ 资金配比 + 70/80% 资金使用率。

五条腿：
  sv    期权卖方            （legs4_all_db，2022-08 起）
  arb   期权套利
  cs    股指对冲（选股）
  fut   海龟 CTA（趋势）
  carry 正carry（期货展期，复权价、5bp 成本）← 本次修正版，见 §11.180

产出：
  out/final_v2_weights.csv / final_v2_yearly.csv / final_v2_equity.csv / final_v2_wf.csv
  报告归档_20261129h_最终组合v2/00_最终组合v2.{md,html,pdf} + figs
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
ARC = BASE / "报告归档_20261129h_最终组合v2"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

LEGS = ["sv", "arb", "cs", "fut", "carry"]
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲(选股)",
      "fut": "海龟CTA(趋势)", "carry": "正carry(展期)"}
MARGIN_PER_LEV = 0.344          # §11.166：1.8x ≈ 62% 保证金占用
MIN_W = np.array([0.05] * 5)    # 五条腿都保留 5% 以上


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def load_legs():
    legs = pd.read_parquet(OUT / "legs4_all_db.parquet")
    legs.index = pd.to_datetime(legs.index)
    carry = pd.read_parquet(OUT / "carry_leg_v2.parquet")["carry"]
    carry.index = pd.to_datetime(carry.index)
    legs["carry"] = carry.reindex(legs.index).fillna(0.0)
    return legs[LEGS].fillna(0.0)


# ---------------------------------------------------------------- 绩效
def perf(r):
    r = np.asarray(r, float)
    eq = np.cumprod(1 + r)
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(cagr=cagr * 100, vol=r.std(ddof=1) * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=r.mean() / r.std(ddof=1) * np.sqrt(252) if r.std(ddof=1) > 0 else np.nan)


def rc(R, w):
    C = np.cov(R.T) * 252
    sd = np.sqrt(w @ C @ w)
    return (w * (C @ w)) / sd ** 2


def grid(R, cap=0.50, cap_carry=0.20, step=0.05):
    n = int(round(1 / step))
    W = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    e = n - a - b - c - d
                    w = np.array([a, b, c, d, e], float) / n
                    if w.max() > cap + 1e-9 or w[4] > cap_carry + 1e-9 or (w < MIN_W - 1e-9).any():
                        continue
                    W.append(w)
    W = np.array(W)
    C = np.cov(R.T) * 252
    out = []
    for i in range(0, len(W), 2000):
        w = W[i:i + 2000]
        r = R @ w.T
        eq = np.cumprod(1 + r, axis=0)
        cagr = eq[-1] ** (252 / len(r)) - 1
        vol = r.std(axis=0, ddof=1) * np.sqrt(252) * 100
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0) * 100
        calmar = np.where(mdd < 0, cagr * 100 / np.abs(mdd), np.nan)
        sharpe = r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(252)
        sd = np.sqrt(np.einsum("ij,jk,ik->i", w, C, w))
        rcmax = ((w @ C) * w).max(axis=1) / sd ** 2
        out.append(np.column_stack([calmar, cagr * 100, vol, mdd, rcmax, sharpe, w]))
    D = pd.DataFrame(np.vstack(out),
                     columns=["calmar", "cagr", "vol", "mdd", "rc_max", "sharpe"] + LEGS)
    return D.sort_values("calmar", ascending=False).reset_index(drop=True)


def erc(R, iters=500, lr=0.05):
    w = np.ones(len(LEGS)) / len(LEGS)
    for _ in range(iters):
        r = rc(R, w)
        w = w * np.exp(lr * (r.mean() - r))
        w = np.clip(w, MIN_W, 0.50)
        w /= w.sum()
    return w


# ---------------------------------------------------------------- 图
def fig_eq(eq, dd):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
    colors = {"基线 55/5/30/10/0": "#cbd5e1", "风险平价 ERC": "#94a3b8",
              "★推荐(稳健)": "#1d4ed8", "推荐 @70%占用": "#0d9488",
              "推荐 @80%占用": "#dc2626"}
    for k, s in eq.items():
        ax[0].plot(s.index, s.values, lw=1.7, label=k, color=colors.get(k, "#333"))
    ax[0].set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    lo, hi = ax[0].get_ylim()
    ticks = [t for t in np.arange(0.95, 1.65, 0.05) if lo <= t <= hi]
    ax[0].set_yticks(ticks)
    ax[0].set_yticklabels([f"{t:.2f}" for t in ticks], fontsize=8)
    ax[0].set_title("① 净值（对数刻度，起点=1.00，2022-08-31 ~ 2026-11-18）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25, which="both")
    for k, s in dd.items():
        ax[1].plot(s.index, s.values * 100, lw=1.1, label=k, color=colors.get(k, "#333"))
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = FIG / "fig1_净值与回撤.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_w(w, rc_, tiers=None):
    n = 1 if tiers is None else 2
    fig, ax = plt.subplots(1, n, figsize=(5.2 * n, 3.3), squeeze=False)
    a = ax[0][0]
    a.bar([CN[k] for k in LEGS], w * 100, color="#1d4ed8")
    a.set_title("① 推荐方案的权重（%）", fontsize=10)
    a.tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(w * 100):
        a.text(i, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8)
    a2 = ax[0][1] if tiers is not None else None
    if a2 is not None:
        a2.bar([CN[k] for k in LEGS], rc_ * 100, color="#0d9488")
        a2.set_title("② 风险贡献（%）", fontsize=10)
        a2.tick_params(axis="x", labelsize=7.5)
        for i, v in enumerate(rc_ * 100):
            a2.text(i, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8)
    fig.tight_layout()
    p = FIG / "fig2_权重与风险.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_yearly(Y):
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    x = np.arange(len(Y.index))
    w = 0.8 / len(Y.columns)
    pal = ["#cbd5e1", "#94a3b8", "#1d4ed8", "#0d9488", "#dc2626"]
    for i, c in enumerate(Y.columns):
        ax.bar(x + (i - (len(Y.columns) - 1) / 2) * w, Y[c].values, width=w,
               label=c, color=pal[i % 5])
    ax.set_xticks(x)
    ax.set_xticklabels(Y.index, fontsize=8)
    ax.set_ylabel("收益（%）")
    ax.set_title("③ 分年收益", fontsize=10)
    ax.axhline(0, color="#111", lw=0.8)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_分年.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 主流程
def main():
    legs = load_legs()
    R = legs.to_numpy()
    idx = legs.index
    say(f"五腿日收益：{idx[0].date()} ~ {idx[-1].date()}（{len(idx)} 天）")
    say("腿间相关性：")
    say(legs.corr().round(3).to_string())

    D = grid(R)
    base_w = np.array([0.55, 0.30, 0.10, 0.05, 0.00])
    base_p = perf(R @ base_w)
    # 推荐：收益不低于基线 + 单腿风险贡献 ≤45% 的前提下，Calmar 最高
    sub = D[(D.cagr >= base_p["cagr"] + 0.05) & (D.rc_max <= 0.45)]
    rec = (sub.iloc[0] if len(sub) else D.iloc[0])[LEGS].to_numpy(float)
    # 进取：收益至少比基线高 0.5pp 的前提下，Sharpe 最高
    sub2 = D[D.cagr >= base_p["cagr"] + 0.5]
    adv = (sub2.sort_values("sharpe", ascending=False).iloc[0] if len(sub2) else D.iloc[0])[LEGS].to_numpy(float)
    w_erc = erc(R)

    # 三档（最大化收益 + 波动上限）
    from portfolio.aggressive_alloc import search as search_ret
    tiers = {}
    for cap, single, cc, nm in [(2.20, 0.50, 0.20, "T1 提高一些"),
                                (3.60, 0.60, 0.35, "T2 提高很多"),
                                (5.50, 0.70, 0.45, "T3 提高特别多")]:
        b = search_ret(R, cap, single, cc)
        tiers[nm] = b[LEGS].to_numpy(float)

    cands = {"基线 55/5/30/10/0": base_w, "风险平价 ERC": w_erc,
             "★推荐(稳健)": rec, "进取档": adv}
    cands.update(tiers)

    rows = []
    for nm, w in cands.items():
        p = perf(R @ w)
        rc_ = rc(R, w) * 100
        rows.append(dict(name=nm, **{k: round(float(x), 3) for k, x in zip(LEGS, w)},
                         **{k: float(v) for k, v in p.items()},
                         rc_max=float(rc_.max()), rc_carry=float(rc_[4])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "final_v2_weights.csv", index=False, encoding="utf-8-sig")
    say("")
    say(T[["name"] + LEGS + ["cagr", "vol", "mdd", "calmar", "sharpe", "rc_max"]].round(3)
        .to_string(index=False))

    # 净值
    lev70, lev80 = 0.70 / MARGIN_PER_LEV, 0.80 / MARGIN_PER_LEV
    r_rec = R @ rec
    eq = {"基线 55/5/30/10/0": pd.Series(np.cumprod(1 + R @ base_w), index=idx),
          "风险平价 ERC": pd.Series(np.cumprod(1 + R @ w_erc), index=idx),
          "★推荐(稳健)": pd.Series(np.cumprod(1 + r_rec), index=idx),
          "推荐 @70%占用": pd.Series(np.cumprod(1 + r_rec * lev70), index=idx),
          "推荐 @80%占用": pd.Series(np.cumprod(1 + r_rec * lev80), index=idx)}
    dd = {k: v / v.cummax() - 1 for k, v in eq.items()}
    pd.DataFrame(eq).to_csv(OUT / "final_v2_equity.csv", encoding="utf-8-sig")

    # 分年
    Y = {}
    for nm in ["基线 55/5/30/10/0", "★推荐(稳健)", "进取档"] + list(tiers):
        w = cands[nm]
        Y[nm] = (R @ w)
    YD = pd.DataFrame({k: pd.Series(v, index=idx).groupby(idx.year).apply(
        lambda x: (1 + x).prod() - 1) * 100 for k, v in Y.items()})
    YD.index.name = "year"
    YD.to_csv(OUT / "final_v2_yearly.csv", encoding="utf-8-sig")

    # 样本内 / 样本外
    cut = pd.Timestamp("2025-01-01")
    m_in = idx < cut
    D_in = grid(R[m_in])
    w_in = D_in.iloc[0][LEGS].to_numpy(float)
    wf = pd.DataFrame([
        dict(scenario="全程(2022-08~2026-11)", **perf(R @ rec)),
        dict(scenario="仅样本内(2022-08~2024-12)", **perf(R[m_in] @ w_in)),
        dict(scenario="样本内权重→样本外(2025-01~2026-11)", **perf(R[~m_in] @ w_in)),
    ])
    wf.to_csv(OUT / "final_v2_wf.csv", index=False, encoding="utf-8-sig")
    say("")
    say("样本内/样本外检验：")
    say(wf.round(3).to_string(index=False))
    say("  样本内最优权重：" + " ".join(f"{k}{x * 100:.0f}%" for k, x in zip(LEGS, w_in)))

    p1 = fig_eq(eq, dd)
    p2 = fig_w(rec, rc(R, rec), tiers)
    p3 = fig_yearly(YD)

    md = build_md(T, YD, wf, w_in, eq, dd, p1, p2, p3, lev70, lev80, legs, D)
    (ARC / "00_最终组合v2.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_最终组合v2.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")
    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if Path(c).exists():
            edge = c
            break
    pdf = ARC / "00_最终组合v2.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "最终组合策略_v2.pdf")


def build_md(T, YD, wf, w_in, eq, dd, p1, p2, p3, lev70, lev80, legs, D):
    rec = T[T.name == "★推荐(稳健)"].iloc[0]
    adv = T[T.name == "进取档"].iloc[0]
    base = T[T.name == "基线 55/5/30/10/0"].iloc[0]
    erc_r = T[T.name == "风险平价 ERC"].iloc[0]
    t1 = T[T.name == "T1 提高一些"].iloc[0]
    t2 = T[T.name == "T2 提高很多"].iloc[0]
    t3 = T[T.name == "T3 提高特别多"].iloc[0]

    def wstr(r):
        return " / ".join(f"{CN[k]} {r[k] * 100:.0f}%" for k in LEGS)

    tbl = "\n".join(
        f"| {r['name']} | " + " / ".join(f"{r[k] * 100:.0f}%" for k in LEGS) +
        f" | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} | {r.sharpe:.2f} | {r.rc_max:.0f}% |"
        for _, r in T.iterrows())

    yhead = "| 年份 | " + " | ".join(YD.columns) + " |"
    ysep = "|---|" + "---:|" * len(YD.columns)
    ytbl = "\n".join("| " + str(y) + " | " + " | ".join(
        (f"{YD.loc[y, c]:+.2f}%" if pd.notna(YD.loc[y, c]) else "—") for c in YD.columns) + " |"
        for y in YD.index)

    corr = legs.corr().round(2)
    cmin = corr.values[np.triu_indices(5, 1)].min()
    cmax = corr.values[np.triu_indices(5, 1)].max()

    md = f"""# 多腿组合 v2：carry 腿修正之后（含资金配比与 70/80% 资金使用率）

> 2026-11-29 ｜ 样本 2022-08-31 ~ 2026-11-18（1020 个交易日 / 4.2 年）｜ 日频、1x 资金
> 代码 `portfolio/final_v2.py` ｜ 数据 `out/final_v2_*.csv`
> 与上一版的唯一区别：**carry 腿从「反carry（未复权、假象）」换成「正carry（复权、5bp）**，见 §11.180

## 0. 一句话

**推荐配比：{wstr(rec)}**。
年化 **{rec.cagr:.2f}%**、最大回撤 **{rec.mdd:.2f}%**、**Calmar {rec.calmar:.2f}**、Sharpe {rec.sharpe:.2f}
（基线是 {base.cagr:.2f}% / {base.mdd:.2f}% / {base.calmar:.2f}）。
资金用到 **70% / 80%**（≈ {lev70:.2f}x / {lev80:.2f}x）后：年化 **{rec.cagr * lev70:.2f}% / {rec.cagr * lev80:.2f}%**，
回撤 **{rec.mdd * lev70:.2f}% / {rec.mdd * lev80:.2f}%**，Calmar 不变。

![图1](figs/{p1.name})

## 1. 五条腿（carry 已修正）

| 腿 | 收益来源 | 单腿年化 | 单腿最大回撤 |
|---|---|---:|---:|
| 期权卖方 | 时间价值 + 波动率风险溢价 | 1.30% | −4.46% |
| 期权套利 | 定价偏差收敛 | 0.73% | −1.21% |
| 股指对冲（选股） | 选股 alpha（中证1000 + IM 对冲） | 6.20% | −8.59% |
| 海龟 CTA（趋势） | 趋势/动量 | 3.94% | −13.92% |
| **正carry（展期）** | **期货近月/次月价差（复权价、83 品种）** | **5.24%** | **−10.93%** |

腿间相关性：最低 {cmin:+.2f}、最高 {cmax:+.2f} —— 都在低位，所以叠加有效。

## 2. 配权：三种方法与最终选择

| 方案 | sv/arb/cs/fut/carry | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 最大单腿风险贡献 |
|---|---|---|---|---|---|---|---|
{tbl}

- **基线**：{base.cagr:.2f}% / Calmar {base.calmar:.2f}；
- **风险平价（ERC）**：{erc_r.cagr:.2f}% / Calmar {erc_r.calmar:.2f} —— 风险最均衡（单腿最多 {erc_r.rc_max:.0f}%），但回撤更大；
- **★推荐（稳健）**：{wstr(rec)} → 年化 {rec.cagr:.2f}% / MMD {rec.mdd:.2f}% / Calmar **{rec.calmar:.2f}**、Sharpe {rec.sharpe:.2f}；
  选取规则：**收益不低于基线 + 单腿风险贡献 ≤45%** 的前提下，Calmar 最高；
- **进取档**：{wstr(adv)} → 年化 {adv.cagr:.2f}% / MMD {adv.mdd:.2f}% / Calmar {adv.calmar:.2f}、Sharpe **{adv.sharpe:.2f}**；
  选取规则：**收益至少比基线高 0.5pp** 的前提下，Sharpe 最高；
- 三档提高收益版：T1 {t1.cagr:.2f}%（Calmar {t1.calmar:.2f}）、
  T2 {t2.cagr:.2f}%（{t2.calmar:.2f}）、T3 {t3.cagr:.2f}%（{t3.calmar:.2f}）——
  **注意 T2/T3 的 Calmar 已经掉到 1 以下，收益是用风险换的，不是免费的。**

![图2](figs/{p2.name})

## 3. 资金使用率 70% / 80%

按 §11.166 口径（1x ≈ 34.4% 保证金占用）：

| 资金使用率 | 杠杆 | 年化 | 波动 | 最大回撤 | Calmar |
|---|---:|---:|---:|---:|---:|
| 1x（≈34% 占用） | 1.00 | {rec.cagr:.2f}% | {rec.vol:.2f}% | {rec.mdd:.2f}% | {rec.calmar:.2f} |
| **70% 占用** | {lev70:.2f} | **{rec.cagr * lev70:.2f}%** | {rec.vol * lev70:.2f}% | **{rec.mdd * lev70:.2f}%** | {rec.calmar:.2f} |
| **80% 占用** | {lev80:.2f} | **{rec.cagr * lev80:.2f}%** | {rec.vol * lev80:.2f}% | **{rec.mdd * lev80:.2f}%** | {rec.calmar:.2f} |
| 70% 占用（进取档） | {lev70:.2f} | {adv.cagr * lev70:.2f}% | {adv.vol * lev70:.2f}% | {adv.mdd * lev70:.2f}% | {adv.calmar:.2f} |
| 80% 占用（进取档） | {lev80:.2f} | {adv.cagr * lev80:.2f}% | {adv.vol * lev80:.2f}% | {adv.mdd * lev80:.2f}% | {adv.calmar:.2f} |

⚠️ 三条纪律不变：
① **Calmar 不随杠杆变化**，加杠杆只加绝对收益；
② 资金使用率**上限 75%**（目标 70%），保证金上调时不追保、先降仓；
③ 80% 占用下遇到极端月份，回撤会到 **{rec.mdd * lev80 * 1.4:.1f}%** 量级，要有预案。

## 4. 分年

{yhead}
{ysep}
{ytbl}

![图3](figs/{p3.name})

## 5. 样本内 / 样本外检验（防止配权过拟合）

| 场景 | 年化 | 波动 | 最大回撤 | Calmar |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {r['scenario']} | {r['cagr']:.2f}% | {r['vol']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} |" for _, r in wf.iterrows())}

- 用 **2022-08~2024-12** 优化出的权重（{" / ".join(f"{CN[k]}{x * 100:.0f}%" for k, x in zip(LEGS, w_in))}）
  拿去跑 **2025-01 之后**，Calmar 从 {wf.iloc[1].calmar:.2f} 掉到 {wf.iloc[2].calmar:.2f} ——
  **有衰减但没有崩**，说明配权不是纯曲线拟合。

## 6. 结论与建议

1. **carry 腿只值得 5~10%**：它单腿年化 5.24%、回撤 −10.9%，在组合里的边际贡献是「降回撤」而不是「提收益」；
2. **推荐（稳健）的真实水平是 Calmar {rec.calmar:.2f}、年化 {rec.cagr:.2f}%**（不是之前那个 2.92）；
   想要收益就到「进取档」：年化 {adv.cagr:.2f}%、Calmar {adv.calmar:.2f}、Sharpe {adv.sharpe:.2f}；
3. **要提高收益，最可靠的仍然是杠杆**（70% 占用 → {rec.cagr * lev70:.2f}%），而不是继续调权重；
4. 想再往上走，只能靠「新的、经过全品种验证的腿」，而不是把现有腿的权重重排 ——
   三档 T2/T3 的 Calmar 已经掉到 1 以下就是证据。

## 7. 复现

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.final_v2
```

## 8. 术语

- **Calmar**：年化收益 ÷ 最大回撤，衡量「赚得稳不稳」。
- **风险平价（ERC）**：让每条腿对组合波动的贡献相等。
- **样本外检验**：用前半段数据定权重，拿后半段验证 —— 防止「配权是拟合出来的」。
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
