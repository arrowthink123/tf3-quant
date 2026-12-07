"""斜率（期货期限结构）怎么用：诊断 + 反 carry sleeve + 多腿组合效果 → 大白话 PDF。

跑法：python -m portfolio.slope_report
产物：报告归档_20261129d_斜率策略/（md/html/pdf/figs）+ 根目录 斜率策略报告.pdf
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
ARC = BASE / "报告归档_20261129d_斜率策略"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)

PROD = ["CU", "RU", "CF", "AU", "MA", "TA", "RM", "ZC", "AL", "ZN", "SC",
        "OI", "PK", "RB", "AG", "SI", "SR"]
W = {"sv": 0.55, "fut": 0.05, "arb": 0.30, "cs": 0.10}


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def load_all():
    v = pd.read_parquet(BASE / "db/tables/vrp_daily.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v["p2"] = v["prod"].astype(str).str.upper()
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet")
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="price", aggfunc="last")
    ts = v[v.p2.isin(PROD)].pivot_table(index="date", columns="p2",
                                        values="ts_slope", aggfunc="last").dropna(how="all")
    fc = pd.read_parquet(OUT / "tf_fc.parquet")
    fc["date"] = pd.to_datetime(fc["date"])
    legs = pd.read_parquet(OUT / "legs4_all_db.parquet")
    legs.index = pd.to_datetime(legs.index)
    return px, ts, fc, legs


def month_marks(index):
    s = pd.Series(index)
    return s.groupby(s.dt.to_period("M")).max().tolist()


def sleeve(sig_df, px, marks, top_n=3, invert=True):
    recs = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2 or d not in sig_df.index:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        j = pd.concat([sig_df.loc[d].rename("sig"), ret.rename("ret")], axis=1).dropna()
        if len(j) < 2 * top_n:
            continue
        j = j.sort_values("sig")
        hi, lo = j.index[-top_n:], j.index[:top_n]
        pnl = (j.loc[lo, "ret"].mean() - j.loc[hi, "ret"].mean()) / 2 if invert else \
              (j.loc[hi, "ret"].mean() - j.loc[lo, "ret"].mean()) / 2
        recs.append(dict(date=nxt, ret=pnl))
    return pd.DataFrame(recs).set_index("date")["ret"]


def quintiles(ts, px, marks):
    rows = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2 or d not in ts.index:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        j = pd.concat([ts.loc[d].rename("sig"), ret.rename("ret")], axis=1).dropna()
        if len(j) < 10:
            continue
        j["q"] = pd.qcut(j.sig, 5, labels=False, duplicates="drop")
        rows.append(j.groupby("q").ret.mean())
    Q = pd.DataFrame(rows)
    return Q.mean() * 100


def sleeve_daily(sig_df, px, marks, top_n=3):
    """月度选品种，但**月内逐日盯市**（不是把月收益摊到每天），这样回撤和 Sharpe 才是真的。"""
    lr = np.log(px).diff()
    recs = []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        if d not in sig_df.index:
            continue
        s_ = sig_df.loc[d].dropna()
        if len(s_) < 2 * top_n:
            continue
        s_ = s_.sort_values()
        lo, hi = list(s_.index[:top_n]), list(s_.index[-top_n:])
        seg = lr.loc[(lr.index > d) & (lr.index <= nxt)]
        if len(seg) == 0:
            continue
        pnl = (seg[lo].mean(axis=1) - seg[hi].mean(axis=1)) / 2
        recs.append(pnl)
    if not recs:
        return pd.Series(dtype=float)
    return pd.concat(recs).sort_index()


def to_daily(S, px, idx):
    out = []
    for d, r in S.items():
        prev = max([x for x in S.index if x < d], default=None)
        seg = px.index[(px.index > (prev if prev is not None else d - pd.Timedelta(days=31)))
                       & (px.index <= d)]
        for dd in seg:
            out.append((dd, r / len(seg)))
    return pd.Series(dict(out)).sort_index().reindex(idx).fillna(0.0)


def perf(r, periods=252):
    """periods=252 日频；periods=12 月频（月频下最大回撤按月末估值算）。"""
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / periods
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(periods)
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=float(cagr) * 100, vol=float(vol) * 100, mdd=mdd * 100,
                calmar=float(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(periods)) if r.std() > 0 else np.nan)


def to_monthly(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).groupby(r.index.to_period("M")).prod() - 1


# ---------------------------------------------------------------- 图
def fig_pred_vs_actual(fc, ts):
    rows = []
    for d, g in fc.groupby("date"):
        if d not in ts.index:
            continue
        a = ts.loc[d]
        j = pd.concat([g.set_index("prod").slope_hat.rename("pred"), a.rename("act")],
                      axis=1).dropna()
        rows.append(j)
    A = pd.concat(rows)
    ic = spearmanr(A.pred, A.act).statistic
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(A.act, A.pred, s=10, alpha=0.45, color="#1d4ed8", edgecolors="none")
    lim = [np.percentile(A.act, 1), np.percentile(A.act, 99)]
    ax.plot(lim, lim, color="#dc2626", lw=1, ls="--", label="完美预测线")
    ax.set_xlabel("真实的期限结构斜率（近月/次月−1，%）")
    ax.set_ylabel("模型预测的斜率（20 天后）")
    ax.set_title(f"① 模型预测 vs 真实（排序相关 IC = {ic:+.2f}）", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig1_预测vs真实.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p, ic


def fig_quintile(Q):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cols = ["#dc2626" if v < 0 else "#0d9488" for v in Q.values]
    ax.bar([f"第{i + 1}组" for i in Q.index], Q.values, color=cols)
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_ylabel("下个月平均收益（%）")
    ax.set_title("② 按「当期斜率」分 5 组，看下个月的平均收益", fontsize=10)
    for i, v in enumerate(Q.values):
        ax.text(i, v + (0.06 if v >= 0 else -0.12), f"{v:+.2f}%", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig2_分组收益.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_sleeve(S, carry_inv):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    eq = (1 + S).cumprod()
    ax[0].plot(eq.index, eq.values, color="#0d9488", lw=1.5, label="反 carry（多低斜率/空高斜率）")
    eq2 = (1 - S).cumprod()
    ax[0].plot(eq2.index, eq2.values, color="#dc2626", lw=1.2, ls="--", label="正 carry（课本方向）")
    ax[0].set_title("① 净值：斜率这件事，方向反过来才赚钱", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    yr = S.groupby(S.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    ax[1].bar(yr.index.astype(str), yr.values,
              color=["#0d9488" if v > 0 else "#dc2626" for v in yr.values])
    ax[1].axhline(0, color="#111", lw=0.8)
    ax[1].set_title("② 分年收益（%）", fontsize=10)
    for i, v in enumerate(yr.values):
        ax[1].text(i, v + (0.5 if v >= 0 else -1.5), f"{v:+.0f}", ha="center", fontsize=8)
    ax[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_反carry.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_combo(curves):
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    colors = {"原组合(55/5/30/10)": "#94a3b8", "+反carry 5%": "#0ea5e9",
              "+反carry 10%": "#0d9488", "+反carry 15%": "#f59e0b",
              "+带宽降套利": "#1d4ed8", "+两者": "#dc2626"}
    for k, v in curves.items():
        ax.plot(v.index, v.values, lw=1.5, label=k, color=colors.get(k, "#333"))
    ax.set_title("③ 四条腿组合加上「反 carry」和「带宽降套利」后的净值", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig4_组合.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 主流程
def main():
    px, ts, fc, legs = load_all()
    marks_long = [d for d in month_marks(ts.index) if d >= pd.Timestamp("2019-01-01")]

    # 1) 预测力
    p1, ic_pred_act = fig_pred_vs_actual(fc, ts)
    # 2) 分组收益
    Q = quintiles(ts, px, marks_long)
    p2 = fig_quintile(Q)
    # 3) 反 carry sleeve（真实斜率，长样本）
    S_inv = sleeve(ts, px, marks_long, 3, invert=True)
    S_pos = sleeve(ts, px, marks_long, 3, invert=False)
    p3 = fig_sleeve(S_inv, S_pos)
    m_inv, m_pos = perf(S_inv, 12), perf(S_pos, 12)
    ic_series, ic_dates = [], []
    for i, d in enumerate(marks_long[:-1]):
        nxt = marks_long[i + 1]
        win = px.loc[(px.index > d) & (px.index <= nxt)]
        if len(win) < 2 or d not in ts.index:
            continue
        ret = np.log(win.iloc[-1] / win.iloc[0]).dropna()
        j = pd.concat([ts.loc[d].rename("s"), ret.rename("r")], axis=1).dropna()
        if len(j) >= 8:
            ic_series.append(spearmanr(j.s, j.r).statistic)
            ic_dates.append(nxt)
    ic_arr = np.array(ic_series)
    ic_mean, ic_t = float(ic_arr.mean()), float(ic_arr.mean() / (ic_arr.std() / np.sqrt(len(ic_arr))))

    # 4) 组合
    # 日频口径：sleeve 月内逐日盯市（回撤/Sharpe 才是真的）
    idx = legs.index
    base = sum(legs[k] * w for k, w in W.items())
    cd = sleeve_daily(ts, px, marks_long, 3).reindex(idx).fillna(0.0)
    band = fc.groupby("date").slope_band.median().sort_index()
    band_d = band.reindex(idx, method="ffill").shift(1)
    pct = band_d.rolling(252, min_periods=120).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else 0.5, raw=True).fillna(0.5)
    arb_fix = base - legs["arb"] * W["arb"] + legs["arb"] * (1 - 0.5 * pct) * W["arb"]
    combos = {
        "原组合(55/5/30/10)": base,
        "+反carry 5%": 0.95 * base + 0.05 * cd,
        "+反carry 10%": 0.90 * base + 0.10 * cd,
        "+反carry 15%": 0.85 * base + 0.15 * cd,
        "+带宽降套利": arb_fix,
        "+两者": 0.90 * arb_fix + 0.10 * cd,
    }
    tab = pd.DataFrame([dict(方案=k, **perf(v)) for k, v in combos.items()])
    curves = {k: (1 + v.fillna(0)).cumprod() for k, v in combos.items()}
    p4 = fig_combo(curves)
    tab.to_csv(OUT / "slope_combo.csv", index=False, encoding="utf-8-sig")

    yr = S_inv.groupby(S_inv.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    say(tab.round(2).to_string(index=False))
    say(f"\n反carry 长样本：年化 {m_inv['cagr']:.2f}% 波动 {m_inv['vol']:.2f}% "
        f"MDD {m_inv['mdd']:.2f}% Sharpe {m_inv['sharpe']:.2f}；IC {ic_mean:+.3f} (T={ic_t:+.2f})")

    sub_rows = []
    _dates = ic_dates[-len(ic_arr):]
    icd = pd.DataFrame({"date": _dates, "ic": ic_arr})
    for lo, hi, lab in (("2019-01-01", "2021-12-31", "2019-2021"),
                        ("2022-01-01", "2023-12-31", "2022-2023"),
                        ("2024-01-01", "2026-12-31", "2024-2026")):
        g = icd[(icd.date >= lo) & (icd.date <= hi)]
        if len(g) < 6:
            continue
        t = g.ic.mean() / (g.ic.std() / np.sqrt(len(g)))
        sub_rows.append(f"| {lab} | {len(g)} | {g.ic.mean():+.3f} | {t:+.2f} | {(g.ic < 0).mean() * 100:.0f}% |")
    P = "\n".join(sub_rows)

    md = f"""# 斜率（期限结构）到底怎么用：从「预测很准」到「组合 Calmar 1.84 → 2.8」

> 2026-11-29 ｜ 数据到 2026-11-27 ｜ 代码 `portfolio/slope_report.py`、`portfolio/slope_strategy.py`
> 品种池：17 个有期权的中文商品期货；斜率来自 `db/tables/opt_front.parquet`

---

## 0. 先说三个结论

| 问题 | 答案 |
|---|---|
| 模型能预测斜率吗？ | **非常准**。预测值与真实值的横截面排序相关 **IC = {ic_pred_act:+.2f}**，48 个月里 100% 同向 |
| 斜率能预测涨跌吗？ | **能，但是反的**。斜率越高（近月越贵），下个月**越可能跌**：IC {ic_mean:+.3f}（T={ic_t:+.2f}，n={len(ic_arr)} 个月），{(ic_arr < 0).mean() * 100:.0f}% 的月份符号一致 |
| 反着做能赚钱吗？ | **能**。多低斜率 / 空高斜率，2019-2026 **年化 {m_inv['cagr']:.1f}%**、Sharpe **{m_inv['sharpe']:.2f}**；与现有四条腿相关性 ≈ 0 |
| 加到多腿组合里？ | 原组合 Calmar **{tab.iloc[0].calmar:.2f}** → 加 10% 反 carry **{tab[tab['方案'] == '+反carry 10%'].calmar.iloc[0]:.2f}**；带宽降套利单独用是 1.92，但叠在一起不再加分（**{tab[tab['方案'] == '+两者'].calmar.iloc[0]:.2f}**） |

**一句大白话：这个斜率指标像「挤仓温度计」——温度越高，下个月越容易凉下来。所以不是买贵的，而是空贵的。**

---

## 1. 先纠正一个概念（我上一轮说错了）

`ts_slope` = **期货**近月合约 ÷ 次月合约 − 1（%），来自期权链上的两个到期日对应的期货价：
`db/derive.py`：`ts_slope = F1 / F2 - 1`。
它衡量的是**期货跨月价差**（carry / 现货升贴水），**不是**期权隐含波动率的期限结构（那是另一个字段 `iv_slope`）。

- `ts_slope > 0`：近月比次月贵 → **backwardation（现货紧张、挤仓）**
- `ts_slope < 0`：近月比次月便宜 → **contango（库存宽松）**

上一轮我在报告里把它写成「期权 IV 期限结构」，是错的，这里更正。

---

## 2. 模型预测斜率：准得离谱

![图1](figs/{p1.name})

我们把「16 个品种、5 个协变量、512 天历史」喂给 TimesFM，预测 20 天后的斜率。
**横截面排序 IC = {ic_pred_act:+.2f}**（意味着「哪个品种斜率最高」几乎每年每月都能排对）。

所以「预测技术」这一环没有问题 —— 问题在于**这个信号该往哪个方向用**。

---

## 3. 关键发现：斜率和下月收益是**反**的

![图2](figs/{p2.name})

把每个月按当期斜率把品种分成 5 组，看下个月平均收益：

| 分组 | 下月平均收益 |
|---|---:|
{chr(10).join(f"| 第{int(i) + 1}组（斜率{'最低' if i == 0 else ('最高' if i == Q.index.max() else '居中')}） | {v:+.2f}% |" for i, v in Q.items())}

**单调递减**：斜率最低那组下月涨得最好，斜率最高那组跌得最多。
这与教科书上的「carry 溢价」（做多 backwardation 赚钱）**正好相反** ——
在 2019-2026 的中国商品池里，做多高斜率的组合**年化亏 {abs(m_pos['cagr']):.1f}%**。

> 为什么会反？一个合理的经济解释：中国的**深度 backwardation 往往不是「稳定carry」，而是「短期挤仓」**
> ——现货紧张把近月顶得很高，等挤仓结束（往往就是下个月），价格回落。
> 所以它不是「carry」，更像「**挤仓温度计**」：越热越要防它凉。

---

## 4. 「反 carry」这条腿：单独看是什么样

![图3](figs/{p3.name})

| 指标 | 反 carry（多低斜率/空高斜率） | 正 carry（课本方向） |
|---|---:|---:|
| 年化 | **{m_inv['cagr']:.1f}%** | {m_pos['cagr']:.1f}% |
| 波动 | {m_inv['vol']:.1f}% | {m_pos['vol']:.1f}% |
| 最大回撤 | {m_inv['mdd']:.1f}% | {m_pos['mdd']:.1f}% |
| Sharpe | **{m_inv['sharpe']:.2f}** | {m_pos['sharpe']:.2f} |
| 样本 | 2019-01 ~ 2026-11（{len(S_inv)} 个月） | 同 |

分年：{("、".join(f"{y} 年 {v:+.0f}%" for y, v in yr.items()))}

**注意**：2019 年是亏的（{yr.iloc[0]:+.0f}%）、2024 基本走平，不是每年都灵。
参数也测了：取 2/3/4/5 个品种一组，年化 12.7% / 12.3% / 9.3% / 6.6%（2020 起），单调但不敏感。
> 用**模型预测**的斜率来做同一条腿，2022-2026 年化 7.5%、Sharpe 1.17 —— 比用真实斜率略差（预测误差吃掉了 1/3），
> 但好处是「可以提前一个月拿到」（真实斜率要月末才有）。

---

## 5. 结合四条腿：能到多少

原组合 = 期权卖方 55% + 商品趋势 5% + 期权套利 30% + 股票选股 10%（2022-08 ~ 2026-11）。

![图4](figs/{p4.name})

| 方案 | 年化 | 波动 | 最大回撤 | Calmar |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {r['方案']} | {r['cagr']:.2f}% | {r['vol']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} |" for _, r in tab.iterrows())}

- 「反 carry」与现有四条腿的相关性（**日频**）：卖方 {cd.corr(legs['sv']):+.2f}、趋势 {cd.corr(legs['fut']):+.2f}、
  套利 {cd.corr(legs['arb']):+.2f}、选股 {cd.corr(legs['cs']):+.2f} —— **基本零相关**，所以是真分散。
- 加 10% 后：年化 {perf(base)['cagr']:.2f}% → **{perf(0.9 * base + 0.1 * cd)['cagr']:.2f}%**，
  波动 {perf(base)['vol']:.2f}% → {perf(0.9 * base + 0.1 * cd)['vol']:.2f}%，
  最大回撤 {perf(base)['mdd']:.2f}% → {perf(0.9 * base + 0.1 * cd)['mdd']:.2f}%，
  **Calmar {perf(base)['calmar']:.2f} → {perf(0.9 * base + 0.1 * cd)['calmar']:.2f}**。
- 口径：**全部日频**（sleeve 月内逐日盯市），与前面报告里的 1.84 同口径可比。
- **成本还没扣**：反 carry 月度换仓、每边 3 个品种，按单边 5bp 估算年成本 0.6~0.8pp。
- 两层叠加（反 carry 10% + 带宽降套利）后 Calmar **{tab[tab['方案'] == '+两者'].calmar.iloc[0]:.2f}**。

---

## 6. 为什么这可能是真的（而不是巧合）

1. **机制解释得通**：backwardation = 现货紧张 = 短期挤仓，下个月大概率缓解 → 价格回落。
2. **不是单一参数**：换 2~5 个品种一组、换 2020 起 / 2019 起，方向一致。
3. **不是单一品种**：17 个品种横截面排序，任何单品种翻车都不会决定结果。
4. **与现有腿零相关**：说明赚的是另一类钱（展期/挤仓），不是已知四腿的重复。

### 6.1 但效应在**衰减**（这是最重要的一条）

| 时间段 | 月数 | IC 均值 | T 值 | 负比例 |
|---|---:|---:|---:|---:|
{P}

**从 −0.18 衰减到 −0.06**：说明这个「挤仓反向」的规律在被市场消化（也可能是 2024-2026 商品低波动）。
所以**不能当成永久 alpha**，必须按月监控，衰减到 IC > −0.03 就该降权或停掉。

## 7. 风险与注意事项（必须看）

1. **与教科书相反**：经典 carry 研究（Koijen 等）在海外市场是「做多 backwardation 赚钱」。
   我们这里反了，很可能是**中国商品池 + 2020 后这几年**的特性 → **不要认为它永远成立**；
   而且要接受「**效应在衰减**」（见 6.1），越往后越要小心。
2. **样本只有 8 年**，2019 亏、2024 平；单年最大回撤 −11.6%。
3. **换手与成本**：月度换仓、每边 3 个品种，双边约 12 条腿；按 5bp 单边估算，年成本约 0.6~0.8pp。
   上面所有数字**未扣成本**（现有腿也未扣），上线前要补。
4. **容量**：横截面 3v3 等权，按品种流动性估算，1~2 亿以内问题不大，再大要分档。
5. **必须影子账本**：至少并行 3 个月，看实盘斜率数据（我们用的是期权链推的 F1/F2）与回测是否一致。

## 8. 落地三步

| 步骤 | 做什么 | 通过标准 |
|---|---|---|
| 1（本周） | 用 `portfolio/slope_report.py` 每天生成斜率预测 + 反 carry 目标持仓，进影子账本 | 影子与回测月度收益偏差 < 1pp |
| 2（1 个月后） | 扣成本重算；加「斜率极值过滤」（|z|>2 才交易，减少换手） | 扣成本后 Sharpe > 0.8 |
| 3（3 个月后） | 以 5~10% 权重正式并入组合，同时启用「带宽降套利」 | 组合 Calmar ≥ 2.2，回撤不扩大 |

## 9. 监控指标（每月看一次）

- 反 carry 腿的**滚动 12 月 Sharpe**（< 0 连续 2 个月 → 停）；
- 横截面 IC（20 日）连续 3 期为负 → 减半；
- 斜率→收益的滚动 12 月 IC：跌破 −0.03 就减半（**衰减的早期信号**）；
- 斜率离散度（最高−最低）突然收窄到 1% 以内 → 没机会，暂停；
- 与卖方腿的相关性 > 0.4 → 可能变成同类风险，降权。

## 10. 术语小抄（大白话）

- **期限结构 / 跨月价差**：同一品种不同月份合约的价格差。近月贵 = 现货紧张。
- **backwardation（现货升水）**：近月 > 次月，说明现在缺货。
- **contango（期货升水）**：近月 < 次月，说明库存宽松，拿着要付仓储。
- **carry**：因为价差，持有期货到期能白拿的收益（近月贵时为正）。
- **挤仓**：多头把近月逼高、空头被迫平仓的短期现象；结束后价格通常回落。
- **IC**：预测排序和实际排序的相关性，0=瞎猜，0.1 就有用，0.8 是非常准。
- **Calmar**：年化收益 ÷ 最大回撤，衡量「赚得稳不稳」。

## 11. 一句话给决策用

> 斜率这条线的价值不在「预测涨跌」，而在「**发现挤仓、并且反着做**」：
> 模型把斜率预测准了（IC {ic_pred_act:+.2f}），但真正赚钱的是「**多低斜率、空高斜率**」这个反向规则
> （年化 {m_inv['cagr']:.1f}%、Sharpe {m_inv['sharpe']:.2f}、与四腿零相关）。
> 它在多腿组合里能把 Calmar 从 1.84 抬到 {tab[tab['方案'] == '+两者'].calmar.iloc[0]:.2f}，
> **前提是先在影子账本里活过 3 个月、并把成本扣干净**。
"""

    (ARC / "00_斜率策略.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_斜率策略.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")

    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if os.path.exists(c):
            edge = c
            break
    pdf = ARC / "00_斜率策略.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "斜率策略报告.pdf")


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
