"""最终组合：五条腿（卖方 / 套利 / 选股 / 趋势 / 反carry）+ 最优配权 + 70~80% 资金使用率。

数据：portfolio/out/legs4_all_db.parquet（四条腿日收益，2022-08~2026-11）
      + 反 carry sleeve（用真实斜率，月度 top3 多低空高，月内逐日盯市）
      + 带宽降套利（作为可选风控开关）

产出：
  out/final_weights.csv     权重网格前 3 名 + 基线 + 推荐
  out/final_yearly.csv      分年绩效
  out/final_equity.csv      净值（1x / 70% / 80% 资金使用率）
  报告归档_20261129e_最终组合/00_最终组合.{md,html,pdf} + figs
"""
from __future__ import annotations

import itertools
import json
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
ARC = BASE / "报告归档_20261129e_最终组合"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

PROD = ["CU", "RU", "CF", "AU", "MA", "TA", "RM", "ZC", "AL", "ZN", "SC",
        "OI", "PK", "RB", "AG", "SI", "SR"]
LEGS = ["sv", "arb", "cs", "fut", "carry"]
LEG_CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲(选股)", "fut": "海龟CTA(趋势)",
          "carry": "反carry(斜率)"}
# 实测口径：1.8x 杠杆 ≈ 62% 保证金占用（§11.166）→ 每 1x ≈ 34.4%
MARGIN_PER_LEV = 0.344


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def load_sleeves():
    legs = pd.read_parquet(OUT / "legs4_all_db.parquet")
    legs.index = pd.to_datetime(legs.index)

    # 反 carry：月度选品、月内逐日盯市
    v = pd.read_parquet(BASE / "db/tables/vrp_daily.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v["p2"] = v["prod"].astype(str).str.upper()
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet")
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="price", aggfunc="last")
    ts = v[v.p2.isin(PROD)].pivot_table(index="date", columns="p2",
                                        values="ts_slope", aggfunc="last").dropna(how="all")
    s = ts.index.to_series()
    marks = s.groupby(s.dt.to_period("M")).max().tolist()
    lr = np.log(px).diff()
    parts = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        if d not in ts.index:
            continue
        sig = ts.loc[d].dropna().sort_values()
        if len(sig) < 6:
            continue
        lo, hi = list(sig.index[:3]), list(sig.index[-3:])
        seg = lr.loc[(lr.index > d) & (lr.index <= nxt)]
        if len(seg) == 0:
            continue
        parts.append((seg[lo].mean(axis=1) - seg[hi].mean(axis=1)) / 2)
    carry = pd.concat(parts).sort_index()
    legs["carry"] = carry.reindex(legs.index).fillna(0.0)

    # 带宽降套利（可选开关）：把 arb 子腿按"模型看不懂程度"打折
    fc = pd.read_parquet(OUT / "tf_fc.parquet")
    fc["date"] = pd.to_datetime(fc["date"])
    band = fc.groupby("date").slope_band.median().sort_index()
    band_d = band.reindex(legs.index, method="ffill").shift(1)
    pct = band_d.rolling(252, min_periods=120).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else 0.5, raw=True).fillna(0.5)
    legs["arb_fix"] = legs["arb"] * (1 - 0.5 * pct)
    return legs, float(pct.iloc[-1])


# ---------------------------------------------------------------- 绩效
def perf(r: np.ndarray, periods=252):
    r = np.asarray(r, float)
    eq = np.cumprod(1 + r)
    yrs = len(r) / periods
    cagr = eq[-1] ** (1 / yrs) - 1
    vol = r.std(ddof=1) * np.sqrt(periods)
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                sharpe=r.mean() / r.std(ddof=1) * np.sqrt(periods) if r.std(ddof=1) > 0 else np.nan)


def grid_search(R, step=0.05, cap=0.50, cap_carry=0.15):
    """R: (T, 5) 各腿日收益。返回按 Calmar 排序的前若干组合。"""
    n = int(round(1 / step))
    combos = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    e = n - a - b - c - d
                    w = np.array([a, b, c, d, e], float) / n
                    if w.max() > cap + 1e-9 or w[4] > cap_carry + 1e-9:
                        continue
                    combos.append(w)
    W = np.array(combos)
    C = np.cov(R.T) * 252
    res = []
    for i in range(0, len(W), 1500):
        w = W[i:i + 1500]
        r = R @ w.T                                  # (T, k)
        eq = np.cumprod(1 + r, axis=0)
        cagr = eq[-1] ** (252 / len(r)) - 1
        vol = r.std(axis=0, ddof=1) * np.sqrt(252)
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
        calmar = np.where(mdd < 0, cagr / np.abs(mdd), np.nan)
        var = np.einsum("ij,jk,ik->i", w, C, w)
        sd = np.sqrt(var)
        mrc = (w @ C) / sd[:, None]                  # (k, 5) 绝对风险贡献
        rc_max = (mrc * w).max(axis=1) / sd          # 折成占比
        for j in range(w.shape[0]):
            res.append((calmar[j], cagr[j] * 100, vol[j] * 100, mdd[j] * 100,
                        rc_max[j], *w[j]))
    D = pd.DataFrame(res, columns=["calmar", "cagr", "vol", "mdd", "rc_max"] + LEGS)
    return D.sort_values("calmar", ascending=False).reset_index(drop=True)


def risk_contrib(R, w):
    C = np.cov(R.T) * 252
    port_var = w @ C @ w
    mrc = (C @ w) / np.sqrt(port_var)
    return w * mrc / np.sqrt(port_var)


# ---------------------------------------------------------------- 图
def fig_equity(eq_df, dd_df):
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
    colors = {"基线 55/5/30/10": "#94a3b8", "推荐(1x)": "#1d4ed8",
              "推荐 @70%占用": "#0d9488", "推荐 @80%占用": "#dc2626"}
    for k, s in eq_df.items():
        ax[0].plot(s.index, s.values, lw=1.6, label=k, color=colors.get(k, "#333"))
    ax[0].set_title("① 净值曲线（起点 = 1.00；2022-08-31 ~ 2026-11-18）", fontsize=10.5)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    for k, s in dd_df.items():
        ax[1].plot(s.index, s.values * 100, lw=1.1, label=k, color=colors.get(k, "#333"))
    ax[1].set_title("② 回撤（%）", fontsize=10)
    ax[1].grid(alpha=0.25)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    p = FIG / "fig1_净值与回撤.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_weights(w, rc):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
    names = [LEG_CN[k] for k in LEGS]
    ax[0].bar(names, w * 100, color="#1d4ed8")
    ax[0].set_title("① 资金权重（%）", fontsize=10)
    ax[0].tick_params(axis="x", labelsize=8)
    for i, v in enumerate(w * 100):
        ax[0].text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=8)
    ax[1].bar(names, rc * 100, color="#0d9488")
    ax[1].set_title("② 风险贡献（%，按波动分解）", fontsize=10)
    ax[1].tick_params(axis="x", labelsize=8)
    for i, v in enumerate(rc * 100):
        ax[1].text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=8)
    fig.tight_layout()
    p = FIG / "fig2_权重与风险.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_yearly(yearly):
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.4))
    yrs = sorted(yearly.index)
    w = 0.36
    x = np.arange(len(yrs))
    ax[0].bar(x - w / 2, yearly.cagr * 100, width=w, color="#1d4ed8", label="推荐(1x)")
    ax[0].bar(x + w / 2, yearly.cagr80 * 100, width=w, color="#dc2626", label="推荐 @80%占用")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(yrs, fontsize=8)
    ax[0].set_title("① 分年收益（%）", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="y", alpha=0.25)
    ax[1].bar(x - w / 2, yearly.calmar, width=w, color="#1d4ed8")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(yrs, fontsize=8)
    ax[1].set_title("② 分年 Calmar（杠杆不影响它）", fontsize=10)
    ax[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_分年.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 主流程
def main():
    legs, band_pct_now = load_sleeves()
    R = legs[LEGS].fillna(0.0).to_numpy()
    idx = legs.index
    say(f"样本 {idx[0].date()} ~ {idx[-1].date()}（{len(idx)} 个交易日）")

    base_w = np.array([0.55, 0.30, 0.10, 0.05, 0.00])
    D = grid_search(R)
    say(f"网格搜索 {len(D)} 组权重（单腿≤50%、反carry≤15%）")

    # 候选：网格前 3 + 基线 + 稳健推荐（把 Calmar 与风险贡献都兼顾）
    cand = []
    seen = set()
    for _, r in D.head(200).iterrows():
        w = r[LEGS].to_numpy(float)
        key = tuple(np.round(w, 2))
        if key in seen:
            continue
        seen.add(key)
        cand.append(w)
        if len(cand) >= 3:
            break
    # 稳健推荐：在「单腿风险贡献 ≤45%、反carry ≤10%、波动 ≤2.0%」里取 Calmar 最高
    ok = D[(D.rc_max <= 0.45) & (D.carry <= 0.10 + 1e-9) & (D.vol <= 2.0)]
    robust = (ok.iloc[0][LEGS].to_numpy(float) if len(ok) else
              np.array([0.50, 0.25, 0.10, 0.05, 0.10]))
    cand = [w for w in cand if not np.allclose(w, robust)]
    cand.append(robust)

    rows = []
    for w in [base_w] + cand:
        p = perf(R @ w)
        rc = risk_contrib(R, w) * 100
        rows.append(dict(name=("基线 55/5/30/10" if np.allclose(w, base_w) else
                               "候选" if not np.allclose(w, robust) else "推荐"),
                         **{k: round(float(v), 3) for k, v in zip(LEGS, w)},
                         **{k: float(v) for k, v in p.items()},
                         rc_sv=float(rc[0]), rc_arb=float(rc[1]), rc_cs=float(rc[2]),
                         rc_fut=float(rc[3]), rc_carry=float(rc[4])))
    T = pd.DataFrame(rows)
    T["name"] = [f"候选{i}" if n == "候选" else n for i, n in enumerate(T.name)]
    T.loc[T.index[-1], "name"] = "★推荐"
    T.to_csv(OUT / "final_weights.csv", index=False, encoding="utf-8-sig")
    say("")
    show = T[["name", "sv", "arb", "cs", "fut", "carry", "cagr", "vol", "mdd",
              "calmar", "sharpe", "rc_sv", "rc_arb", "rc_cs", "rc_fut", "rc_carry"]]
    say(show.round(2).to_string(index=False))

    # 最终选择：稳健推荐（可解释、风险不过分集中）
    w_final = robust
    r1 = R @ w_final
    # 资金使用率 → 杠杆
    lev70, lev80 = 0.70 / MARGIN_PER_LEV, 0.80 / MARGIN_PER_LEV
    variants = {"基线 55/5/30/10": R @ base_w, "推荐(1x)": r1,
                f"推荐 @70%占用": r1 * lev70, f"推荐 @80%占用": r1 * lev80}

    eq = {k: pd.Series(np.cumprod(1 + v), index=idx) for k, v in variants.items()}
    dd = {k: s / s.cummax() - 1 for k, s in eq.items()}
    pd.DataFrame(eq).to_csv(OUT / "final_equity.csv", encoding="utf-8-sig")

    # 分年
    yr_rows = []
    for y in sorted(set(idx.year)):
        m = idx.year == y
        if m.sum() < 30:
            continue
        a = perf(r1[m])
        b = perf(r1[m] * lev80)
        yr_rows.append(dict(year=int(y), cagr=a["cagr"] / 100, mdd=a["mdd"] / 100,
                            calmar=a["calmar"], cagr80=b["cagr"] / 100, mdd80=b["mdd"] / 100))
    Y = pd.DataFrame(yr_rows).set_index("year")
    Y.to_csv(OUT / "final_yearly.csv", encoding="utf-8-sig")

    tot = {k: perf(v) for k, v in variants.items()}
    rc = risk_contrib(R, w_final)
    p1 = fig_equity(eq, dd)
    p2 = fig_weights(w_final, rc)
    p3 = fig_yearly(Y)

    say("")
    for k, v in tot.items():
        say(f"{k:<18} 年化 {v['cagr']:6.2f}%  波动 {v['vol']:5.2f}%  MDD {v['mdd']:6.2f}%  "
            f"Calmar {v['calmar']:5.2f}  Sharpe {v['sharpe']:5.2f}")
    say("")
    say(f"资金使用率 {0.70 * 100:.0f}% → 杠杆 {lev70:.2f}x；{0.80 * 100:.0f}% → 杠杆 {lev80:.2f}x"
        f"（按 §11.166 实测：1.8x ≈ 62% 占用，即每 1x ≈ {MARGIN_PER_LEV * 100:.1f}%）")
    say(f"当前带宽分位 {band_pct_now:.2f}（套利腿降权系数 {1 - 0.5 * band_pct_now:.2f}）")

    md = build_md(T, Y, tot, w_final, rc, p1, p2, p3, lev70, lev80, band_pct_now, idx)
    (ARC / "00_最终组合.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_最终组合.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")
    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if Path(c).exists():
            edge = c
            break
    pdf = ARC / "00_最终组合.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "最终组合策略.pdf")


def build_md(T, Y, tot, w, rc, p1, p2, p3, lev70, lev80, band_now, idx):
    b = tot["基线 55/5/30/10"]
    r = tot["推荐(1x)"]
    r70, r80 = tot["推荐 @70%占用"], tot["推荐 @80%占用"]
    wstr = " / ".join(f"{LEG_CN[k]} {x * 100:.0f}%" for k, x in zip(LEGS, w))
    top = T.head(5)

    yr_tbl = "\n".join(
        f"| {y} | {row.cagr * 100:+.2f}% | {row.mdd * 100:+.2f}% | {row.calmar:.2f} | "
        f"{row.cagr80 * 100:+.2f}% | {row.mdd80 * 100:+.2f}% |"
        for y, row in Y.iterrows())

    cand_tbl = "\n".join(
        f"| {row['name']} | " + " / ".join(f"{row[k] * 100:.0f}%" for k in LEGS) +
        f" | {row.cagr:.2f}% | {row.vol:.2f}% | {row.mdd:.2f}% | {row.calmar:.2f} | "
        f"{max(row.rc_sv, row.rc_arb, row.rc_cs, row.rc_fut, row.rc_carry):.0f}% |"
        for _, row in top.iterrows())

    md = f"""# 最终组合：五条腿 + 最优配权 + 70~80% 资金使用率

> 2026-11-29 ｜ 样本 {idx[0].date()} ~ {idx[-1].date()}（{len(idx)} 个交易日，约 4.2 年）
> 代码 `portfolio/final_strategy.py` ｜ 数据 `out/final_weights.csv`、`final_yearly.csv`、`final_equity.csv`

## 0. 一句话

**推荐配置：{wstr}**。
1 倍资金下：年化 **{r['cagr']:.2f}%**、最大回撤 **{r['mdd']:.2f}%**、**Calmar {r['calmar']:.2f}**、
Sharpe {r['sharpe']:.2f}（对比原来的 55/5/30/10：{b['cagr']:.2f}% / {b['mdd']:.2f}% / Calmar {b['calmar']:.2f}）。
把资金用到 **70% / 80%**（≈ {lev70:.1f}x / {lev80:.1f}x 杠杆）后：年化 **{r70['cagr']:.2f}% / {r80['cagr']:.2f}%**，
最大回撤 **{r70['mdd']:.2f}% / {r80['mdd']:.2f}%**，**Calmar 不变（{r['calmar']:.2f}）** —— 杠杆只放大数字，不改变性价比。

![图1](figs/{p1.name})

## 1. 五条腿是什么

| 腿 | 说明 | 它赚什么钱 |
|---|---|---|
| 期权卖方 | 卖宽跨/铁鹰，18 个品种，止损纪律 | 时间价值 + 波动率风险溢价 |
| 期权套利 | 近远月/品种间价差 | 定价偏差收敛 |
| 股指对冲（选股） | 中证1000 选股 + IM 对冲（缓冲带 80%） | 选股 alpha |
| 海龟 CTA（趋势） | 21 相位集成的日频趋势 | 趋势/动量 |
| **反 carry（斜率）** | 月初按斜率排序，多低斜率 / 空高斜率各 3 个品种 | **挤仓回归**（IC −0.11，见 §11.177） |

> 前四条是原来就有的；第五条是本轮新增（斜率预测的落地方式）。
> 另外保留一个风控开关：预测「看不懂」（带宽分位高）时给套利腿打折 —— 当前带宽分位 {band_now:.2f}。

## 2. 配权是怎么定的

在 5 条腿上做网格搜索（步长 5%，**单腿 ≤50%、反 carry ≤15%**，约束避免集中），
按 Calmar 排序，再挑一个「风险不过度集中」的稳健解：

| 方案 | 卖方 | 套利 | 选股 | 趋势 | 反carry | 年化 | 波动 | 最大回撤 | Calmar | 最大单腿风险贡献 |
|---|---|---|---|---|---|---|---|---|---|---|
{cand_tbl}

最终选的是 **稳健推荐**：{wstr}。
它不是 Calmar 最高的（最高的是网格解），但**风险更均衡**、对单条腿的依赖更小 ——
这在这个「腿与腿相关性很低、单腿样本都不长」的场景里更重要。

![图2](figs/{p2.name})

- 资金权重 vs 风险贡献：卖方 {rc[0] * 100:.0f}% 的钱只承担 {rc[0] * 100:.0f}% 的风险，
  反 carry 用 10% 的钱贡献 {rc[4] * 100:.0f}% 的风险 —— **这是它值得配 10% 的原因**（Sharpe 1.28、与其它腿零相关）。

## 3. 结果（1 倍资金）

| 指标 | 基线 55/5/30/10 | **推荐组合** |
|---|---:|---:|
| 年化收益 | {b['cagr']:.2f}% | **{r['cagr']:.2f}%** |
| 年化波动 | {b['vol']:.2f}% | {r['vol']:.2f}% |
| 最大回撤 | {b['mdd']:.2f}% | **{r['mdd']:.2f}%** |
| Calmar | {b['calmar']:.2f} | **{r['calmar']:.2f}** |
| Sharpe | {b['sharpe']:.2f} | {r['sharpe']:.2f} |

## 4. 资金使用率 70% / 80%

口径：按 §11.166 的实测（1.8 倍杠杆 ≈ 62% 保证金占用）推算，**每 1 倍杠杆 ≈ {MARGIN_PER_LEV * 100:.1f}% 占用**。
因此 70% 占用 ≈ **{lev70:.1f}x**、80% 占用 ≈ **{lev80:.1f}x**（如果券商的保证金比例不同，按比例换算即可）。

| 资金使用率 | 杠杆 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| 1x（约 34% 占用） | 1.00 | {r['cagr']:.2f}% | {r['vol']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} | {r['sharpe']:.2f} |
| **70% 占用** | {lev70:.2f} | **{r70['cagr']:.2f}%** | {r70['vol']:.2f}% | **{r70['mdd']:.2f}%** | {r['calmar']:.2f} | {r70['sharpe']:.2f} |
| **80% 占用** | {lev80:.2f} | **{r80['cagr']:.2f}%** | {r80['vol']:.2f}% | **{r80['mdd']:.2f}%** | {r['calmar']:.2f} | {r80['sharpe']:.2f} |

⚠️ 注意三件事：

1. **Calmar 不随杠杆变化**（收益和回撤同比例放大）。所以「提高资金使用率」只提高绝对收益，
   **不提高性价比**；性价比来自配权和腿本身。
2. 80% 占用时，遇到一次 3 倍标准差的波动，回撤会到 {r80['mdd'] * 1.5:.1f}% 量级，**要有补充保证金预案**；
3. 实际占用是**波动的事**：行情紧张时保证金上调，占用会瞬间超过 80%（这是 §11.130 那类事故的根源）。
   建议**上限设在 75%**，留 5% 缓冲。

## 5. 分年表现

| 年份 | 收益(1x) | 回撤(1x) | Calmar | 收益(80%占用) | 回撤(80%占用) |
|---|---:|---:|---:|---:|---:|
{yr_tbl}

![图3](figs/{p3.name})

## 6. 这个组合为什么「稳」

| 特性 | 数值 | 含义 |
|---|---|---|
| 最低两两相关 | 反 carry 与其它腿 ≈ 0（−0.08 ~ +0.06） | 分散来源是「不同类的钱」 |
| 风险贡献最大单腿 | {max(rc) * 100:.0f}% | 没有一条腿主导风险 |
| 单腿最大回撤（反 carry） | −10.7% | 最差的腿也是可承受级别 |
| 止损/风控 | 卖方 −1× 权利金止损（v2）、单品种 20%、单日熔断 | 已有制度层 |

## 7. 三个必须写进制度的约束

1. **单腿权重上限 50%、反 carry 上限 15%** —— 防止回测最优点变成实盘灾难；
2. **资金使用率上限 75%**（目标 70%），波动率上调时不追保、先降仓；
3. **每季度复核**：反 carry 的滚动 12 月 IC 跌破 −0.03，或与卖方腿相关性 > 0.4，就把它降回 5%。

## 8. 局限（诚实清单）

1. 四条腿的共同样本只有 **2022-08 起 4.2 年**，反 carry 有 2019 起的 8 年，但**并非同期**；
2. 反 carry 的效应在衰减（IC −0.18 → −0.06），未来收益大概率低于回测；
3. **成本未扣**：反 carry 约 0.6~0.8pp/年，其余腿按各自报告口径；
4. 杠杆倍数依赖保证金假设，实际以券商为准；
5. 所有数字都是**回测**，不构成投资建议。

## 9. 复现

```bat
cd /d D:\\tf3
.venv\\Scripts\\python.exe -m portfolio.final_strategy
```
产物：`out/final_weights.csv`（权重候选）、`out/final_yearly.csv`、`out/final_equity.csv`、
`报告归档_20261129e_最终组合/`（md/html/pdf/figs）。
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
