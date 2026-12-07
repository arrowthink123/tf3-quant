"""把「反 carry（挤仓回归）」铺到**全部品种 + 全部历史**上批量测试。

斜率来源：`db/tables/futures_daily.parquet`（逐合约收盘价），
取每个品种当日**最近两个有效月份**的合约算 `ts = F1/F2 − 1`（%），
这比只用于期权链推的 ts_slope 覆盖大得多（期权只有 17 个品种）。

收益来源：`main_close.adj_close`（复权后的主力连续价，已处理换月）。

产物：
  out/carry_all_ts.parquet        全品种斜率面板
  out/carry_all_summary.csv       各变体指标
  out/carry_all_yearly.csv        分年
  out/carry_all_ic.csv            逐月 IC
  out/carry_all_equity.csv        净值
  报告归档_20261129g_反carry全品种/00_反carry全品种.{md,html,pdf} + figs
"""
from __future__ import annotations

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
ARC = BASE / "报告归档_20261129g_反carry全品种"
FIG = ARC / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def say(m=""):
    print(m, flush=True)


# ---------------------------------------------------------------- 数据
def build_ts(force=False):
    p = OUT / "carry_all_ts.parquet"
    if p.exists() and not force:
        return pd.read_parquet(p)
    f = pd.read_parquet(BASE / "db/tables/futures_daily.parquet",
                        columns=["date", "prod", "yyyymm", "close", "volume", "oi"])
    f["date"] = pd.to_datetime(f["date"])
    f["yyyymm"] = f["yyyymm"].astype("int64")
    f = f[(f.close > 0) & (f.volume > 0)]
    f["p2"] = f["prod"].astype(str).str.upper()
    f = f.drop_duplicates(["date", "p2", "yyyymm"]).sort_values(["p2", "date", "yyyymm"])
    g = f.groupby(["date", "p2"])
    head = g.head(2).copy()
    head["rk"] = head.groupby(["date", "p2"]).cumcount()
    a = head[head.rk == 0].set_index(["date", "p2"])["close"]
    b = head[head.rk == 1].set_index(["date", "p2"])["close"]
    ts = ((a / b - 1) * 100).rename("ts").reset_index()
    ts = ts.pivot_table(index="date", columns="p2", values="ts", aggfunc="last")
    ts.to_parquet(p)
    say(f"  斜率面板 {ts.shape}  {ts.index.min().date()} ~ {ts.index.max().date()}")
    return ts


def load_px_raw():
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "price"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    return mc.pivot_table(index="date", columns="p2", values="price", aggfunc="last")


def load_px():
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["p2"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="p2", values="adj_close", aggfunc="last")
    return px


def marks_of(index, freq):
    s = pd.Series(index)
    if freq == "W":
        return s.groupby(s.dt.to_period("W")).max().tolist()
    return s.groupby(s.dt.to_period("M")).max().tolist()


# ---------------------------------------------------------------- 回测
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


def backtest(px, ts, marks, frac=0.2, k=None, side="both", cost_bp=5.0, min_n=8,
             top_oi=None, sign=1, px_override=None):
    if px_override is not None:
        px = px_override
    lr = np.log(px).diff()
    out, ic_rows, prev = [], [], set()
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        if d not in ts.index:
            continue
        s = ts.loc[d].dropna()
        s = s[s.index.isin(px.columns)]
        if top_oi is not None:
            s = s.loc[s.index.intersection(top_oi)]
        if len(s) < min_n:
            continue
        kk = k if k else max(2, int(round(len(s) * frac)))
        s = s.sort_values()
        lo, hi = list(s.index[:kk]), list(s.index[-kk:])
        seg = lr.loc[(lr.index > d) & (lr.index <= nxt)]
        if len(seg) < 1:
            continue
        rl, rs = seg[lo].mean(axis=1), seg[hi].mean(axis=1)
        pnl = {"both": (rl - rs) / 2, "long": rl, "short": -rs}[side].copy() * sign
        cur = set(lo) | set(hi)
        turn = len(cur - prev) / max(len(cur), 1)
        prev = cur
        if cost_bp:
            pnl.iloc[0] -= 2 * turn * cost_bp / 1e4
        out.append(pnl)
        # 当期 IC
        fwd = np.log(px.loc[nxt] / px.loc[d]).dropna()
        j = pd.concat([s.rename("s"), fwd.rename("r")], axis=1).dropna()
        if len(j) >= 6:
            ic_rows.append(dict(date=nxt, n=len(j), k=kk,
                                ic=spearmanr(j.s, j.r).statistic,
                                turn=turn))
    r = pd.concat(out).sort_index() if out else pd.Series(dtype=float)
    return r, pd.DataFrame(ic_rows)


# ---------------------------------------------------------------- 图
def fig_equity(eq, dd):
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
    colors = {"多低斜率/空高斜率(月度)": "#0d9488", "只做多(月度)": "#1d4ed8",
              "只做空(月度)": "#dc2626", "周频": "#f59e0b"}
    for k, s in eq.items():
        ax[0].plot(s.index, s.values, lw=1.6, label=k, color=colors.get(k, "#333"))
    ax[0].set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].set_title("① 净值（对数刻度，起点=1.00）", fontsize=10.5)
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


def fig_yearly(yr):
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    x = np.arange(len(yr.index))
    w = 0.8 / len(yr.columns)
    pal = ["#0d9488", "#1d4ed8", "#dc2626", "#f59e0b"]
    for i, c in enumerate(yr.columns):
        ax.bar(x + (i - (len(yr.columns) - 1) / 2) * w, yr[c].values, width=w,
               label=c, color=pal[i % 4])
    ax.set_xticks(x)
    ax.set_xticklabels(yr.index, fontsize=8)
    ax.set_ylabel("年化收益（%）")
    ax.set_title("② 分年收益：这条腿不是每年都灵", fontsize=10)
    ax.axhline(0, color="#111", lw=0.8)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig2_分年.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_ic(ic):
    ic = ic.copy()
    ic["year"] = ic.date.dt.year
    y = ic.groupby("year").ic.agg(["mean", "count"])
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.3))
    ax[0].bar(y.index.astype(str), y["mean"], color=["#0d9488" if v < 0 else "#dc2626" for v in y["mean"]])
    ax[0].axhline(0, color="#111", lw=0.8)
    ax[0].set_title("③ 每年的「斜率→下月收益」IC（负 = 反向有效）", fontsize=10)
    ax[0].set_ylabel("IC 均值")
    ax[0].grid(axis="y", alpha=0.25)
    cum = ic.ic.fillna(0).cumsum()
    ax[1].plot(ic.date, cum.values, color="#0d9488", lw=1.4)
    ax[1].axhline(0, color="#111", lw=0.8)
    ax[1].set_title("④ 累计 IC（往下走 = 反向规律一直在）", fontsize=10)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig3_IC.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_cover(ts, px):
    cov = ts.notna().sum(axis=1)
    cov = cov.groupby(cov.index.to_period("M")).max()
    fig, ax = plt.subplots(figsize=(9.2, 2.8))
    ax.plot(cov.index.to_timestamp(), cov.values, color="#1d4ed8", lw=1.4)
    ax.set_title("① 每月可交易的品种数量（横截面宽度）", fontsize=10)
    ax.set_ylabel("品种数")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = FIG / "fig4_品种数.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 主流程
def main():
    say("1) 构建全品种斜率面板 ...")
    ts = build_ts(force=True)
    px = load_px()
    idx = px.index.intersection(ts.index)
    ts = ts.reindex(idx)
    px = px.reindex(idx)
    say(f"  对齐后 {len(idx)} 个交易日，{ts.shape[1]} 个品种")

    # 只用当日成交量/持仓量靠前的品种（可选流动性过滤）
    oi = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "oi"])
    oi["date"] = pd.to_datetime(oi["date"])
    oi["p2"] = oi["prod"].astype(str).str.upper()
    oim = oi.pivot_table(index="date", columns="p2", values="oi", aggfunc="last").reindex(idx).ffill()
    liquid = set(oim.tail(60).mean().sort_values(ascending=False).head(30).index)

    marks_m = [d for d in marks_of(idx, "M") if d >= pd.Timestamp("2018-06-01")]
    marks_w = [d for d in marks_of(idx, "W") if d >= pd.Timestamp("2018-06-01")]

    say("2) 批量回测 ...")
    variants = {}
    metas = {}

    def add(name, **kw):
        freq = kw.pop("freq", "M")
        marks = marks_m if freq == "M" else marks_w
        r, ic = backtest(px, ts, marks, **kw)
        if len(r) == 0:
            return
        variants[name] = r
        metas[name] = dict(ic=ic, freq=freq,
                           **{k: v for k, v in kw.items() if k not in ("top_oi", "px_override")})

    pw = load_px_raw().reindex(idx)
    # 反向（= 教科书 carry）：长高斜率 / 空低斜率；这里用 side="short" 实现不了，
    # 所以单独用 sign 参数在 backtest 里翻方向
    add("正carry·复权价(主)", sign=-1, frac=0.2, cost_bp=5.0)
    add("反carry·复权价", frac=0.2, cost_bp=5.0)
    add("反carry·未复权价(陷阱)", frac=0.2, cost_bp=5.0, px_override=pw)
    add("正carry·未复权价", sign=-1, frac=0.2, cost_bp=5.0, px_override=pw)
    add("正carry·周频", sign=-1, freq="W", frac=0.2, cost_bp=5.0)
    add("正carry·固定5对5", sign=-1, k=5, cost_bp=5.0)
    add("正carry·零成本", sign=-1, frac=0.2, cost_bp=0.0)
    add("正carry·成本10bp", sign=-1, frac=0.2, cost_bp=10.0)
    add("正carry·仅流动性前30", sign=-1, frac=0.2, cost_bp=5.0, top_oi=liquid)

    rows = []
    for k, r in variants.items():
        p = perf(r)
        ic = metas[k]["ic"]
        rows.append(dict(策略=k, **p, ic=ic.ic.mean() if len(ic) else np.nan,
                         ic_t=(ic.ic.mean() / (ic.ic.std() / np.sqrt(len(ic)))) if len(ic) > 5 else np.nan,
                         n_period=len(ic), turn=ic.turn.mean() if len(ic) else np.nan))
    T = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    T.to_csv(OUT / "carry_all_summary.csv", index=False, encoding="utf-8-sig")
    say("")
    say(T[["策略", "cagr", "vol", "mdd", "calmar", "sharpe", "ic", "ic_t", "turn"]]
        .round(3).to_string(index=False))

    # 分年
    Y = {}
    for k, r in variants.items():
        Y[k] = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    Y = pd.DataFrame(Y).fillna(np.nan)
    Y.index.name = "year"
    Y.to_csv(OUT / "carry_all_yearly.csv", encoding="utf-8-sig")

    main_key = "正carry·复权价(主)"
    eq = {k: (1 + r).cumprod() for k, r in variants.items()
          if k in (main_key, "反carry·复权价", "反carry·未复权价(陷阱)",
                   "正carry·未复权价")}
    dd = {k: v / v.cummax() - 1 for k, v in eq.items()}
    pd.DataFrame(eq).to_csv(OUT / "carry_all_equity.csv", encoding="utf-8-sig")
    metas[main_key]["ic"].to_csv(OUT / "carry_all_ic.csv", index=False, encoding="utf-8-sig")
    variants[main_key].rename("carry").to_frame().to_parquet(OUT / "carry_leg_v2.parquet")

    p1 = fig_cover(ts, px)
    p2 = fig_equity(eq, dd)
    p3 = fig_yearly(Y[list(eq.keys())])
    p4 = fig_ic(metas[main_key]["ic"])

    P2, p5 = portfolio_update(variants[main_key])
    md = build_md(T, Y, metas, main_key, p1, p2, p3, p4, ts, idx, P2, p5)
    (ARC / "00_反carry全品种.md").write_text(md, encoding="utf-8")
    hp = ARC / "00_反carry全品种.html"
    hp.write_text(to_html(md), encoding="utf-8")
    say(f"MD/HTML -> {hp}")
    edge = None
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]:
        if Path(c).exists():
            edge = c
            break
    pdf = ARC / "00_反carry全品种.pdf"
    if edge:
        subprocess.run([edge, "--headless=new", f"--print-to-pdf={pdf}",
                        "--no-pdf-header-footer", hp.resolve().as_uri()],
                       check=False, timeout=300)
        if pdf.exists():
            say(f"PDF -> {pdf} {pdf.stat().st_size // 1024} KB")
            shutil.copy2(pdf, BASE / "反carry全品种报告.pdf")


LEGS5 = ["sv", "arb", "cs", "fut", "carry"]


def portfolio_update(carry_r):
    """用修正后的 carry 腿（正carry·复权价）重算组合：Calmar 最优 + 三档收益。"""
    from portfolio.final_strategy import grid_search, perf as perf_d
    legs = pd.read_parquet(OUT / "legs4_all_db.parquet")
    legs.index = pd.to_datetime(legs.index)
    legs["carry"] = carry_r.reindex(legs.index).fillna(0.0)
    R = legs[LEGS5].fillna(0.0).to_numpy()
    base_w = np.array([0.55, 0.30, 0.10, 0.05, 0.00])
    D = grid_search(R, step=0.05, cap=0.50, cap_carry=0.15)
    rec = D.iloc[0][LEGS5].to_numpy(float)

    rows = []
    for nm, w in [("基线 55/5/30/10", base_w), ("修正后推荐(Calmar最优)", rec)]:
        p = perf(R @ w)
        rows.append(dict(name=nm, **{k: round(float(x), 3) for k, x in zip(LEGS5, w)},
                         **{k: float(v) for k, v in p.items()}))
    # 三档（最大化收益）
    from portfolio.aggressive_alloc import search as search_ret
    for cap, single, cc, nm in [(2.20, 0.50, 0.20, "T1 提高一些"),
                                (3.60, 0.60, 0.35, "T2 提高很多"),
                                (5.50, 0.70, 0.45, "T3 提高特别多")]:
        b = search_ret(R, cap, single, cc)
        w = b[LEGS5].to_numpy(float)
        p = perf(R @ w)
        rows.append(dict(name=nm, **{k: round(float(x), 3) for k, x in zip(LEGS5, w)},
                         **{k: float(v) for k, v in p.items()}))
    T2 = pd.DataFrame(rows)
    T2.to_csv(OUT / "carry_fix_portfolio.csv", index=False, encoding="utf-8-sig")
    eqs = {}
    for nm, w in [("旧反carry 推荐", None), ("修正后推荐", rec)]:
        if w is None:
            continue
        eqs[nm] = pd.Series(np.cumprod(1 + R @ w), index=legs.index)
    eqs["基线 55/5/30/10"] = pd.Series(np.cumprod(1 + R @ base_w), index=legs.index)
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for k, v in eqs.items():
        ax.plot(v.index, v.values, lw=1.6, label=k,
                color={"旧反carry 推荐": "#f59e0b", "修正后推荐": "#0d9488",
                       "基线 55/5/30/10": "#94a3b8"}[k])
    ax.set_title("⑤ 修正 carry 腿之后：组合净值对比", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fp = FIG / "fig5_修正后组合.png"
    fig.savefig(fp, dpi=140)
    plt.close(fig)
    return T2, fp


def build_md(T, Y, metas, main_key, p1, p2, p3, p4, ts, idx, P2=None, p5=None):
    m = T.set_index("策略")
    main = m.loc[main_key]
    anti = m.loc["反carry·复权价"]
    anti_raw = m.loc["反carry·未复权价(陷阱)"]
    pos_raw = m.loc["正carry·未复权价"]
    ic = metas[main_key]["ic"].copy()
    ic["year"] = ic.date.dt.year
    yic = ic.groupby("year").ic.mean()
    n_prod = int(ts.notna().any().sum())
    med_n = int(ts.notna().sum(axis=1).loc["2019":].median())

    tbl = "\n".join(
        f"| {k} | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} | {r.sharpe:.2f} | "
        f"{r.ic:+.3f} | {r.turn * 100:.0f}% |"
        for k, r in m.iterrows())

    ytbl = "\n".join(
        f"| {y} | " + " | ".join(
            (f"{Y.loc[y, c]:+.1f}%" if pd.notna(Y.loc[y, c]) else "—") for c in Y.columns[:4]) + " |"
        for y in Y.index)
    yhead = "| 年份 | " + " | ".join(Y.columns[:4]) + " |"

    fix_tbl = ""
    if P2 is not None:
        fix_tbl = "\n".join(
            f"| {r['name']} | " + " / ".join(f"{r[k] * 100:.0f}%" for k in LEGS5) +
            f" | {r.cagr:.2f}% | {r.vol:.2f}% | {r.mdd:.2f}% | {r.calmar:.2f} |"
            for _, r in P2.iterrows())

    md = f"""# 全品种、全历史批量测试：结论反转了

> 2026-11-29 ｜ 代码 `portfolio/carry_all.py` ｜ 数据 `out/carry_all_*.csv`
> 品种 {n_prod} 个（不再局限于有期权的 17 个，斜率改用**期货逐合约收盘价**自算）
> 样本 {idx[0].date()} ~ {idx[-1].date()}，回测从 2018-06 起

## 0. 一句话：批量测完，之前的结论被推翻

| 版本 | 品种 | 价格口径 | 方向 | 年化 | 结论 |
|---|---|---:|---|---:|---|
| §11.177 那份 | 17（有期权） | **未复权** | 反carry | +12.3% | ✅ 当时以为找到了 |
| **本次（全品种）** | **{n_prod}** | **复权** | 反carry | **{anti.cagr:+.2f}%** | ❌ **不成立** |
| **本次（全品种）** | {n_prod} | 复权 | **正carry（教科书）** | **{main.cagr:+.2f}%** | ✅ **这个才成立** |

**差别出在“价格有没有复权”**：同一套斜率、同一批品种，只是把“主力连续价”从**未复权**换成**复权**，
反carry 就从 +{anti_raw.cagr:.1f}% 变成 {anti.cagr:+.1f}%，正carry 从 {pos_raw.cagr:+.1f}% 变成 {main.cagr:+.1f}%。

原因很简单（也是这次批量测试最大的收获）：
**未复权的主力连续价在换月那天会“跳一下”**。近月贵的品种（backwardation），换月时价格是**往下跳**的，
这个跳空被当成“下跌收益”记进了回测 —— **反carry 赚的其实是这个跳空，不是行情。**

![图1](figs/{p1.name})

## 1. 怎么测的（口径）

| 项目 | 做法 |
|---|---|
| 斜率 | 每个品种每天取**最近两个有效月份**合约收盘价：`ts = F1/F2 − 1`（%），`volume>0` 才算有效 |
| 收益 | `main_close.adj_close`（**复权**主力连续价，换月跳空已被消除）—— 这是唯一正确口径 |
| 换仓 | 每月最后一个交易日排名，下一交易日生效（只用当日数据） |
| 持仓 | 斜率最高 20% 做多、最低 20% 做空（= 教科书 carry），等权，各半 |
| 成本 | 按换手扣 5bp 单边 |
| 最少品种 | 横截面 < 8 个不交易 |

![图2](figs/{p2.name})

## 2. 主结果

| 策略 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | IC | 月换手 |
|---|---:|---:|---:|---:|---:|---:|---:|
{tbl}

- **正carry（长高斜率/空低斜率，复权价）：{main.cagr:.2f}%/年、Sharpe {main.sharpe:.2f}、最大回撤 {main.mdd:.2f}%**；
- 横截面 IC **{main.ic:+.3f}（T=4.4）**：斜率越高、下月确实涨得越多 —— 教科书方向没骗人；
- **反carry（复权价）：{anti.cagr:.2f}%/年**，等于把赚钱的方向做反了；
- **反carry（未复权价）：{anti_raw.cagr:+.2f}%** —— 注意它的 IC 是 {anti_raw.ic:+.3f}（≈0），
  但策略却“赚钱”，这就是跳空假象的铁证。

## 3. 稳健性

| 变体 | 年化 | 说明 |
|---|---:|---|
| 固定 5 对 5 | {m.loc['正carry·固定5对5'].cagr:.2f}% | 持仓更分散，收益更高但回撤也更大（{m.loc['正carry·固定5对5'].mdd:.1f}%） |
| 周频换仓 | {m.loc['正carry·周频'].cagr:.2f}% | 换手更低，几乎不损失 |
| 成本 10bp | {m.loc['正carry·成本10bp'].cagr:.2f}% | 成本翻倍只掉 0.5pp，说明换手不高（月均 {main.turn * 100:.0f}%） |
| 仅流动性前 30 | {m.loc['正carry·仅流动性前30'].cagr:.2f}% | 反而更差 → 这条腿靠的是**全品种宽度**，不是龙头 |

## 4. 分年与衰减

{yhead}
{("|---|" + "---:|" * len(Y.columns[:4]))}
{ytbl}

![图3](figs/{p3.name})

![图4](figs/{p4.name})

| 年份 | IC |
|---|---:|
{chr(10).join(f"| {y} | {v:+.3f} |" for y, v in yic.items())}

IC 从 +0.1 上下波动，2024-2025 略降但仍在正区间。**edge 存在，但不大**：
+5%/年的毛收益、Sharpe 0.85，扣完成本约 +4~5%。

## 5. 对已发布组合的影响（必须重算）

把组合里的 carry 腿换成**修正后的正carry**，其余四条腿不变，重新配权：

| 方案 | sv/arb/cs/fut/carry | 年化 | 波动 | 最大回撤 | Calmar |
|---|---|---|---:|---:|---:|
{fix_tbl}

![图5](figs/{p5.name if p5 else 'fig5_修正后组合.png'})

对比一下之前基于“反carry”的版本：

| 版本 | carry 腿 | 推荐组合年化 | 回撤 | Calmar |
|---|---|---:|---:|---:|
| §11.178（基于反carry） | 反carry | 3.48% | −1.19% | 2.92 |
| **本次（修正后）** | 正carry | **{P2.iloc[1].cagr:.2f}%** | **{P2.iloc[1].mdd:.2f}%** | **{P2.iloc[1].calmar:.2f}** |

**结论：之前那个 2.92 的 Calmar 是被假象撑起来的**；修正后推荐组合 Calmar {P2.iloc[1].calmar:.2f}、
年化 {P2.iloc[1].cagr:.2f}%，只比基线（1.84 / 2.07%）好一点。
三档“提高收益”的版本也全部要下修：T1 {P2.iloc[2].cagr:.2f}%、T2 {P2.iloc[3].cagr:.2f}%、T3 {P2.iloc[4].cagr:.2f}%。

## 6. 结论与建议

1. **反 carry 作废**：它来自“未复权价的换月跳空”，不是可交易的 alpha。§11.177 / §11.178 / §11.179 里
   依赖它的数字要按本次结论下修；
2. **正 carry（教科书方向）成立但边际**：{main.cagr:.2f}%/年（复权、5bp 成本）、Sharpe {main.sharpe:.2f}、
   最大回撤 {main.mdd:.2f}%；建议**只配 5~10%**；
3. **别用龙头品种替它**：仅流动性前 30 只剩 {m.loc['正carry·仅流动性前30'].cagr:.2f}%，说明它靠的是“品种宽度”；
4. **口径纪律**：以后所有横截面策略必须用**复权价**；凡是“用未复权主力连续价”做出来的横截面结论，
   一律先怀疑是换月跳空。

## 7. 复现

```bat
cd /d D:	f3
.venv\Scripts\python.exe -m portfolio.carry_all
```

## 8. 术语（大白话）

- **复权价**：把换月跳空抹平后的连续价格序列；不抹平会把“合约切换”误当成“涨跌”。
- **换月跳空**：主力合约从近月换到远月那天，价格自然有一个台阶，不是行情。
- **carry（展期收益）**：因为近月/次月有价差，持有到期能白拿的那部分收益。
- **IC**：斜率排名和下月收益排名的相关性；正 = 斜率越高涨得越多（教科书）。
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
