"""四腿（卖方/套利/股指对冲/海龟CTA）× 资金使用率：多年度组合回测与最优配比搜索（2026-12-05）。

为什么要做这一版
    12-04 的三腿/四腿报告只有 2026 年 211 天（模型样本外窗口），回答不了「这个结构在
    更长的时间上到底靠不靠得住」。本脚本把同一条策略架构放到「有数据的若干年」上重跑：

    窗口 W4  2022-08-31 ~ 2026-11-18（1020 日，4.05 年）四腿全在，用**真账本**腿
    窗口 W3  2022-01-04 ~ 2026-11-18（1187 日，4.71 年）无 cs，套利最早起点
    窗口 W2  2020-01-02 ~ 2026-11-18（1656 日，6.57 年）卖方+趋势两腿
    窗口 W0  2006-01-04 ~ 2026-11-18（5093 日，20.2 年）只有趋势腿，看长期锚

口径（全部沿用项目既有定义，不新造）
    腿收益      sv = portfolio/out/legs5_all.parquet（真账本 sv_exec）
                arb/cs = 同上；trend = turtle27 等风险、10% 波动目标
                长窗口卖方 = portfolio/sv_long_history 的 25Δ 宽跨 + 2 步减仓，按重叠段波动比 1.64 校准
    波动择时    trail 口径：M=((扩张中位 rv20 / 当前 rv20)^1).clip(0.5,2) 再除以扩张均值，
                只用 t-1 及以前（与 tf_leg_lab/analyze.py 完全同一套 sizing）
    资金层      MARGIN sv 0.25 / arb 0.29 / trend 0.12 / cs 1.14；CASH_YIELD 1.5%/年
                总占用目标 70%、硬上限 75%、卖方 ≤30% 资金、套利 ≤65%、组合波动上限 6%
                （portfolio/config.yaml 的 margin_rule / tail_risk / risk.max_vol）
    杠杆        k = min(70%/occ1x, 30%/(w_sv·0.25), 65%/(w_arb·0.29), 6%/trail_vol, 75%/occ1x)
                月度重设（用上月末为止的信息），月内固定

输出 tf_leg_lab/out/long/long_*.{json,csv}，供 ft4long_report.py 出 PDF。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft4long.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "tf_leg_lab" / "out"
LG = OUT / "long"
LG.mkdir(parents=True, exist_ok=True)

ANN = 252
MARGIN = {"sv": 0.25, "arb": 0.29, "trend": 0.12, "cs": 1.14}
CASH = 0.015
TARGET, HARD = 0.70, 0.75
SV_CAP, ARB_CAP = 0.30, 0.65
VOL_CAP = 0.06
GAMMA, M_LO, M_HI, REF_WIN = 1.0, 0.5, 2.0, 15
SV_CAL = 1.64           # 长历史卖方模型 → 真账本 波动比（重叠段实测）

CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "股指对冲", "trend": "商品海龟CTA"}
UNI13 = ["SR", "CU", "RU", "CF", "MA", "TA", "AU", "IO", "RM", "ZC", "AL", "ZN", "SC"]
UNI18 = UNI13 + ["MO", "HO", "OI", "PK", "RB", "AG", "SA"]


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 绩效
def perf(r, dt=None) -> dict:
    r = pd.Series(r).dropna().astype(float)
    if len(r) < 30:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / ANN
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    mo = (1 + r).resample("ME").prod() - 1
    yr = (1 + r).resample("YE").prod() - 1
    return dict(cagr=float(cagr * 100), vol=float(sd * np.sqrt(ANN) * 100),
                mdd=float(mdd * 100),
                calmar=float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else float("nan"),
                total=float((eq[-1] - 1) * 100), win=float((r > 0).mean() * 100),
                worst1=float(r.min() * 100), worst_mo=float(mo.min() * 100),
                worst_yr=float(yr.min() * 100) if len(yr) else float("nan"),
                pos_months=float((mo > 0).mean() * 100), days=int(len(r)),
                start=str(r.index.min().date()), end=str(r.index.max().date()))


def nav(r):
    return (1 + pd.Series(r).fillna(0.0)).cumprod()


# ------------------------------------------------------------------ 数据
def load_official():
    d = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    d.index = pd.to_datetime(d.index)
    return d


def build_trend_long(min_live: int = 60, live_sd: bool = True, contrib: bool = False):
    """turtle27 等风险、10% 波动目标，全历史（2005-07 起）。

    2026-12-05 修正：`turtle_products_pnl` 在品种上市前是 **0 填充**，若直接用
    `pnl.tail(126).std()` 估波动，新上市品种（碳酸锂/集运指数/氧化铝/丁二烯橡胶/多晶硅/苯乙烯）
    的波动会被严重低估 → 风险单位权重虚高（2023 年因此虚增 +35pp）。
    现在改为：① 品种必须在 px 里有 ≥ min_live 个交易日才进池；② 波动只在**上市后**的历史上估。
    min_live=0 / live_sd=False 即旧口径，仅用于审计对照。
    """
    from portfolio.trend_top10 import load, marks_of
    pnl, px, _ = load()
    marks = [x for x in marks_of(pnl.index) if x >= pd.Timestamp("2005-06-01")]
    prods = [c for c in pnl.columns if c in px.columns]
    pieces, conts = [], []
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        keep, sds = [], {}
        for c in prods:
            live = px[c].loc[:d].dropna()
            if len(live) < max(1, min_live):
                continue
            h = pnl[c].reindex(live.index).tail(126) if live_sd else pnl[c].loc[:d].tail(126)
            sdv = float(h.std())
            if sdv > 0 and np.isfinite(sdv):
                keep.append(c)
                sds[c] = sdv
        if not keep:
            continue
        seg = pnl[keep].loc[(pnl.index > d) & (pnl.index <= nxt)].fillna(0.0)
        z = seg.div(pd.Series(sds), axis=1)
        pieces.append(z.mean(axis=1))
        if contrib:
            conts.append(z.div(len(keep), axis=1))
    raw = pd.concat(pieces).sort_index()
    vol = raw.rolling(252, min_periods=120).std() * np.sqrt(252)
    scale = (0.10 / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(1e-4, 1e4)
    leg = (raw * scale).dropna()
    if not contrib:
        return leg
    C = pd.concat([c.mul(scale.reindex(c.index).ffill(), axis=0) for c in conts]).sort_index()
    return leg, C.loc[leg.index].fillna(0.0)


def build_sv_long():
    """25Δ 宽跨 + 2 步减仓的长历史卖方（模型口径），并按 SV_CAL 校准到真账本波动。"""
    import portfolio.sv_long_history as SH
    front = SH.load_front()
    d13 = SH.run(front, "ladder2", start="2020-01-01", end="2026-11-27", products=UNI13)
    d18 = SH.run(front, "ladder2", start="2022-08-01", end="2026-11-27", products=UNI18)
    return d13.sum(axis=1) / 1e7, d18.sum(axis=1) / 1e7


def rv20_panel():
    """商品/股指主连的 20 日已实现波动（年化），用于 trail 口径的仓位系数。"""
    d = pd.read_parquet(BASE / "db" / "tables" / "main_vendor.parquet",
                        columns=["date", "prod", "close"])
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    C = d.pivot_table(index="date", columns="prod", values="close", aggfunc="last").sort_index()
    C = C.where(C > 0)
    return np.log(C).diff().rolling(20).std() * np.sqrt(ANN)


def sizing(sig: pd.Series, gamma=GAMMA, ref_win=REF_WIN) -> pd.Series:
    """与 tf_leg_lab/analyze.py 的 sizing 逐行一致：ref/s 的中位数归一。"""
    ref = sig.expanding(min_periods=ref_win).median().shift(1)
    raw = ((ref / sig) ** gamma).clip(M_LO, M_HI)
    M = (raw / raw.expanding(min_periods=ref_win).mean().shift(1)).clip(M_LO, M_HI)
    return M.fillna(1.0)


def sigma_hat(RV: pd.DataFrame, pool: list[str]) -> pd.Series:
    cols = [c for c in pool if c in RV.columns]
    return RV[cols].median(axis=1)


# ------------------------------------------------------------------ 资金层
def occ1x(w: dict) -> float:
    return float(sum(w[k] * MARGIN[k] for k in w if w.get(k, 0) > 0))


def constrain(w: dict) -> dict:
    o = occ1x(w)
    return dict(
        occ1x=o,
        k_tot=TARGET / o if o > 0 else 0.0,
        k_sv=(SV_CAP / (w["sv"] * MARGIN["sv"])) if w.get("sv", 0) > 0 else np.inf,
        k_arb=(ARB_CAP / (w["arb"] * MARGIN["arb"])) if w.get("arb", 0) > 0 else np.inf,
    )


def lev_path(r_port: pd.Series, lim: dict, vol_min=10, vol_prior=0.05) -> pd.Series:
    """月度重设杠杆：k = min(占用目标, 卖方上限, 套利上限, 波动上限, 硬上限)，用上月末信息。

    波动用扩张窗口估计（min 10 天）；不足 10 天时按 vol_prior=5% 处理，避免「开局满杠杆」。
    """
    vol = r_port.expanding(min_periods=vol_min).std() * np.sqrt(ANN)
    vol = vol.fillna(vol_prior).clip(lower=0.01)
    k_vol = (VOL_CAP / vol).clip(0.05, 10.0)
    k = pd.Series(np.nan, index=r_port.index, dtype=float)
    per = r_port.index.to_period("M")
    k_month = np.minimum(lim["k_tot"], np.minimum(lim["k_sv"], lim["k_arb"]))
    k_month = min(k_month, HARD / lim["occ1x"])
    for p in per.unique():
        m = per == p
        prev = k_vol[k_vol.index < r_port.index[m][0]].dropna()
        kv = float(prev.iloc[-1]) if len(prev) else VOL_CAP / vol_prior
        k[m] = min(k_month, kv)
    return k.fillna(k_month)


def capital_series(r_port: pd.Series, w: dict, lever=True) -> tuple[pd.Series, pd.Series, dict]:
    lim = constrain(w)
    k = lev_path(r_port, lim) if lever else pd.Series(min(lim["k_tot"], lim["k_sv"], lim["k_arb"],
                                                         HARD / lim["occ1x"]), index=r_port.index)
    occ = k * lim["occ1x"]
    r = r_port * k + (1 - occ).clip(lower=0) * CASH / ANN
    info = dict(**lim, k_mean=float(k.mean()), k_end=float(k.iloc[-1]),
                use=float(k.mean() * lim["occ1x"] * 100),
                occ_max=float(occ.max() * 100), occ_mean=float(occ.mean() * 100),
                bind=("波动 6% 上限" if (k.mean() < min(lim["k_tot"], lim["k_sv"], lim["k_arb"]) - 1e-6)
                      else ("卖方 30% 上限" if lim["k_sv"] <= min(lim["k_tot"], lim["k_arb"])
                            else ("套利 65% 上限" if lim["k_arb"] < lim["k_tot"] else "总占用 70% 目标"))))
    return r, occ, info


# ------------------------------------------------------------------ 组合
def build_legs():
    off = load_official()
    trend_long = build_trend_long()
    off = off.copy()
    off["trend"] = trend_long.reindex(off.index)      # 用修正版趋势腿替换 legs5_all 里的旧版
    sv13, sv18 = build_sv_long()
    RV = rv20_panel()
    arb_raw = pd.read_parquet(BASE / "arb" / "out" / "daily_cr.parquet")["daily_ret"]
    arb_raw.index = pd.to_datetime(arb_raw.index)

    legs = {}
    # 卖方拼接：2022-08 之前用长历史模型×1.632（与真账本同波动），之后直接接真账本
    sv_proxy = (sv13 * SV_CAL)
    sv_spliced = pd.concat([sv_proxy[sv_proxy.index < pd.Timestamp("2022-08-31")],
                            off["sv"][off["sv"].index >= pd.Timestamp("2022-08-31")]]).sort_index()
    SV_SPLICE = pd.Timestamp("2022-08-31")

    # --- W4：真账本
    W4 = pd.DataFrame({"sv": off["sv"], "arb": off["arb"], "cs": off["cs"], "trend": off["trend"]}).dropna()
    legs["W4"] = dict(ret=W4, note="真账本 legs5_all（sv_exec/套利db/选股buf80/turtle27）")
    # --- W3：2022-01 起，无 cs
    W3 = pd.DataFrame({"sv": sv_spliced.reindex(sv_proxy.index),
                       "arb": arb_raw,
                       "trend": trend_long.reindex(sv_proxy.index)}).dropna()
    legs["W3"] = dict(ret=W3, note="卖方=长历史模型×1.63(2022-08前)+真账本，套利=arb db，趋势=turtle27")
    # --- W2：2020-01 起，只有卖方+趋势
    W2 = pd.DataFrame({"sv": sv_spliced.reindex(sv_proxy.index),
                       "trend": trend_long.reindex(sv_proxy.index)}).dropna()
    legs["W2"] = dict(ret=W2, note="卖方=长历史模型×1.63(2022-08前)+真账本，趋势=turtle27")
    # --- W0：2006 起，只有趋势
    W0 = pd.DataFrame({"trend": trend_long.loc["2006-01-01":]}).dropna()
    legs["W0"] = dict(ret=W0, note="趋势腿单腿 20 年")

    # --- 波动择时（trail）：sv/arb/cs 用各自品种池的 rv20 中位；趋势腿已有逆波动+目标波动
    pools = {"sv": UNI18, "arb": ["IF", "IM", "IH"], "cs": ["IM"]}
    for tag in ("W4", "W3", "W2"):
        R = legs[tag]["ret"].copy()
        mults = {}
        for leg in R.columns:
            if leg not in pools:
                continue
            sig = sigma_hat(RV, pools[leg]).reindex(R.index).ffill()
            sig = sig.where(sig > 0)
            M = sizing(sig).reindex(R.index).fillna(1.0)
            R[leg] = R[leg] * M.shift(1).fillna(1.0)
            mults[leg] = M
        legs[tag]["ret_timed"] = R
        legs[tag]["mults"] = pd.DataFrame(mults)
    for tag in ("W0",):
        legs[tag]["ret_timed"] = legs[tag]["ret"]
        legs[tag]["mults"] = pd.DataFrame(index=legs[tag]["ret"].index)
    return legs


def grid(legs: list[str], step=0.05):
    """单纯形网格，允许 0 权重（可以整条腿不要）。"""
    n = len(legs)

    def rec(i, left, cur):
        if i == n - 1:
            yield {**cur, legs[i]: round(left, 4)}
            return
        v = 0.0
        while v <= left + 1e-9:
            yield from rec(i + 1, left - v, {**cur, legs[i]: round(v, 4)})
            v += step

    return [w for w in rec(0, 1.0, {}) if sum(1 for v in w.values() if v > 0) >= 1]


def port_ret(R: pd.DataFrame, w: dict) -> pd.Series:
    return sum(R[k] * v for k, v in w.items() if v > 0)


def eval_combo(R: pd.DataFrame, w: dict, lever=True) -> dict:
    rp = port_ret(R, w)
    rc, occ, info = capital_series(rp, w, lever=lever)
    p, p1 = perf(rc), perf(rp)
    h = len(rp) // 2
    h1, h2 = perf(rc.iloc[:h]), perf(rc.iloc[h:])
    return dict(nom_cagr=p1["cagr"], nom_vol=p1["vol"], nom_mdd=p1["mdd"], nom_calmar=p1["calmar"],
                h1_calmar=h1.get("calmar", np.nan), h2_calmar=h2.get("calmar", np.nan),
                h1_cagr=h1.get("cagr", np.nan), h2_cagr=h2.get("cagr", np.nan),
                **{f"cap_{k}": v for k, v in p.items() if k in
                   ("cagr", "vol", "mdd", "calmar", "sharpe", "total", "worst_mo", "worst_yr", "win", "pos_months")},
                **{f"i_{k}": v for k, v in info.items()},
                _nav=nav(rc), _occ=occ)


def search(R: pd.DataFrame, tag: str, lever=True, metric="calmar") -> tuple[pd.DataFrame, dict]:
    legs = list(R.columns)
    rows, curves = [], {}
    for w in grid(legs):
        d = eval_combo(R, w, lever=lever)
        key = "|".join(f"{k}{int(round(v*100))}" for k, v in w.items() if v > 0)
        curves[key] = d.pop("_nav")
        d.pop("_occ")
        rows.append(dict(key=key, **{f"w_{k}": v for k, v in w.items()}, **d))
    S = pd.DataFrame(rows).sort_values(f"cap_{metric}", ascending=False).reset_index(drop=True)
    S["rank"] = np.arange(1, len(S) + 1)
    return S, curves


FILT = dict(min_cagr=5.0, min_calmar=2.0, max_mdd=-8.0, min_half=0.8)


def pick(S: pd.DataFrame, min_cagr=None, min_calmar=None, max_mdd=None, min_half=None):
    a, b = FILT["min_cagr"], FILT["min_calmar"]
    c, d = FILT["max_mdd"], FILT["min_half"]
    f = S[(S["cap_cagr"] >= (min_cagr or a)) & (S["cap_calmar"] >= (min_calmar or b)) &
          (S["cap_mdd"] >= (max_mdd or c)) &
          (S["h1_calmar"] >= (min_half or d)) & (S["h2_calmar"] >= (min_half or d))]
    return f.reset_index(drop=True)


def wf(R: pd.DataFrame, frac=0.6):
    """滚动前推：前 60% 网格寻优 → 后 40% 验证。"""
    h = int(len(R) * frac)
    tr, te = R.iloc[:h], R.iloc[h:]
    Str, _ = search(tr, "train")
    w = {k: Str.loc[0, f"w_{k}"] for k in R.columns}
    out = eval_combo(te, w)
    w_eq = {k: 1 / len(R.columns) for k in R.columns}
    out_eq = eval_combo(te, w_eq)
    return dict(w=w, key=Str.loc[0, "key"], train=dict(
        cagr=float(Str.loc[0, "cap_cagr"]), calmar=float(Str.loc[0, "cap_calmar"])),
        test=dict(cagr=out["cap_cagr"], calmar=out["cap_calmar"], mdd=out["cap_mdd"], vol=out["cap_vol"]),
        test_eq=dict(cagr=out_eq["cap_cagr"], calmar=out_eq["cap_calmar"], mdd=out_eq["cap_mdd"]),
        n_train=int(len(tr)), n_test=int(len(te)),
        test_start=str(te.index.min().date()), test_end=str(te.index.max().date()))


def trend_window_test(legs: dict, w: dict, yrs: float = 4.0) -> pd.DataFrame:
    """把趋势腿换成「20 年里的任意一个 4 年窗口」，其余三腿按 2022-2026 原样叠加。

    用来回答：如果未来 4 年的趋势行情只是历史平均水平（而不是 2022-2026 这段），
    这个权重下组合会是什么样。相关性接近 0，所以按位置拼接是合理的。
    """
    tr = legs["W0"]["ret_timed"]["trend"]
    R4 = legs["W4"]["ret_timed"]
    n = len(R4)
    others = {k: R4[k].to_numpy() for k in R4.columns if k != "trend"}
    span = pd.Timedelta(days=int(365 * yrs) + 5)
    starts = [d for d in tr.index if d + span <= tr.index[-1]]
    starts = [d for d in starts if d.month == 1 and d.day <= 7]
    rows = []
    for s0 in starts:
        seg = tr.loc[s0:].iloc[:n]
        if len(seg) < n:
            break
        R = pd.DataFrame({"trend": seg.to_numpy()}, index=seg.index)
        for k, v in others.items():
            R[k] = v
        d = eval_combo(R, w)
        d.pop("_nav"); d.pop("_occ")
        rows.append(dict(start=str(s0.date()), **d))
    return pd.DataFrame(rows)


def project(w: dict, cols: list[str]) -> dict:
    """把权重投影到某窗口可用的腿上，按比例归一。"""
    x = {k: v for k, v in w.items() if k in cols and v > 0}
    n = sum(x.values())
    return {k: v / n for k, v in x.items()} if n > 0 else {}


def main():
    say("[1/6] 建腿")
    legs = build_legs()
    for tag, d in legs.items():
        R = d["ret"]
        say(f"  {tag}: {R.index.min().date()} ~ {R.index.max().date()}  {len(R)} 日  "
            f"腿={list(R.columns)}  {d['note']}")

    say("[1b/6] 修正审计：新上市品种的权重 bug")
    old_leg, old_c = build_trend_long(0, False, contrib=True)
    _, new_c = build_trend_long(60, True, contrib=True)
    oy = (1 + old_leg).resample("YE").prod() - 1
    ny = (1 + legs["W4"]["ret"]["trend"]).resample("YE").prod() - 1
    audit = pd.DataFrame({"旧口径_有bug": oy * 100, "修正后": ny * 100}).dropna().round(2)
    audit.index = [t.year for t in audit.index]
    audit.to_csv(LG / "long_fix_yearly.csv", encoding="utf-8-sig")
    for nm, C in (("buggy", old_c), ("fixed", new_c)):
        Y = (C.groupby(C.index.year).sum() * 100)
        Y.loc["2022":"2026"].T.to_csv(LG / f"long_fix_contrib_{nm}.csv", encoding="utf-8-sig")
        say(f"  {nm} 2023 合计 {Y.loc[2023].sum():+.1f}pp  top5 "
            f"{[(k, round(v,1)) for k, v in Y.loc[2023].sort_values(ascending=False).head(5).items()]}")
        say(f"  {nm} 2024 合计 {Y.loc[2024].sum():+.1f}pp  top5 "
            f"{[(k, round(v,1)) for k, v in Y.loc[2024].sort_values(ascending=False).head(5).items()]}")
    (LG / "long_fix_note.json").write_text(json.dumps({
        "bug": "turtle_products_pnl 在上市前为 0 填充；pnl.tail(126).std() 低估新品种波动 → 权重虚高",
        "fix": "品种需在 px 有 ≥60 个交易日；波动只用上市后历史",
        "yearly": {str(k): [float(v1), float(v2)] for k, v1, v2 in
                   zip(audit.index, audit["旧口径_有bug"], audit["修正后"])}}, ensure_ascii=False, indent=1), "utf-8")

    say("[2/6] 单腿绩效（择时前/后）")
    rows = []
    for tag, d in legs.items():
        for nm, R in (("raw", d["ret"]), ("timed", d["ret_timed"])):
            for c in R.columns:
                rows.append(dict(window=tag, timing=nm, leg=c, **perf(R[c])))
    single = pd.DataFrame(rows)
    single.to_csv(LG / "long_single.csv", index=False, encoding="utf-8-sig")
    say(single[["window", "timing", "leg", "cagr", "vol", "mdd", "calmar", "sharpe"]]
        .round(2).to_string(index=False))

    corr = {tag: d["ret_timed"].corr().round(3).to_dict() for tag, d in legs.items()}

    say("[3/6] 单腿逐年")
    yearly = {}
    for tag, d in legs.items():
        for c in d["ret_timed"].columns:
            yearly[f"{tag}|{c}"] = ((1 + d["ret_timed"][c]).resample("YE").prod() - 1) * 100

    say("[4/6] 权重网格搜索")
    best, curves_all, tables = {}, {}, {}
    for tag in ("W4", "W3", "W2"):
        for nm, R in (("timed", legs[tag]["ret_timed"]), ("raw", legs[tag]["ret"])):
            S, C = search(R, tag)
            S.to_csv(LG / f"long_grid_{tag}_{nm}.csv", index=False, encoding="utf-8-sig")
            tables[f"{tag}|{nm}"] = S
            for i in range(min(5, len(S))):
                curves_all[f"{tag}|{nm}|top{i+1}"] = C[S.loc[i, "key"]]
            f = pick(S)
            b = f.iloc[0] if len(f) else S.iloc[0]
            best[f"{tag}|{nm}"] = {**b.to_dict(), "filtered_n": int(len(f))}
            say(f"  {tag}/{nm}: {len(S)} 组，通过筛选 {len(f)}；最优 {b['key']}  "
                f"资金 Calmar {b['cap_calmar']:.2f} / 年化 {b['cap_cagr']:.2f}% / "
                f"回撤 {b['cap_mdd']:.2f}% / k {b['i_k_mean']:.2f} / 占用 {b['i_use']:.1f}% / {b['i_bind']}")
            # 年化最优（同样通过筛选）
            if len(f):
                bc = f.sort_values("cap_cagr", ascending=False).iloc[0]
                best[f"{tag}|{nm}|maxcagr"] = bc.to_dict()
                say(f"      年化最优 {bc['key']}: 资金 {bc['cap_cagr']:.2f}% / 回撤 {bc['cap_mdd']:.2f}% / "
                    f"Calmar {bc['cap_calmar']:.2f}")

    S0, _ = search(legs["W0"]["ret"], "W0")
    S0.to_csv(LG / "long_grid_W0.csv", index=False, encoding="utf-8-sig")
    tables["W0|raw"] = S0

    say("[5/6] 基准 / 迁移 / 前推")
    R4 = legs["W4"]["ret_timed"]
    bench = {}
    cands = {
        "推荐 60/15/10/15": {"sv": .60, "arb": .15, "cs": .10, "trend": .15},
        "进攻 55/0/15/30": {"sv": .55, "cs": .15, "trend": .30},
        "现行四腿 45/20/10/25": {"sv": .45, "arb": .20, "cs": .10, "trend": .25},
        "旧四腿 50/30/10/10": {"sv": .50, "arb": .30, "cs": .10, "trend": .10},
        "revalidated 55/30/10/5": {"sv": .55, "arb": .30, "cs": .10, "trend": .05},
        "等风险 25×4": {"sv": .25, "arb": .25, "cs": .25, "trend": .25},
        "只趋势": {"trend": 1.0},
        "只卖方": {"sv": 1.0},
        "三腿 55/33/11": {"sv": .556, "arb": .333, "trend": .111},
    }
    for nm, w in cands.items():
        if set(w) - set(R4.columns):
            continue
        d = eval_combo(R4, w)
        d.pop("_nav"); d.pop("_occ")
        bench[nm] = dict(w=w, **d)
    iv = (1 / (R4.std() * np.sqrt(ANN)))
    iv = (iv / iv.sum()).to_dict()
    d = eval_combo(R4, iv)
    d.pop("_nav"); d.pop("_occ")
    bench["逆波动(全样本,仅参考)"] = dict(w=iv, **d)

    # 前推检验
    wfres = {tag: wf(legs[tag]["ret_timed"]) for tag in ("W4", "W3", "W2")}

    # 迁移：W4 最优权重 → W2/W3（缺腿按比例归一）
    transfer = {}
    for src in ("W4|timed",):
        w0 = {k.replace("w_", ""): v for k, v in best[src].items() if k.startswith("w_") and v > 0}
        for tag in ("W4", "W3", "W2"):
            wp = project(w0, list(legs[tag]["ret_timed"].columns))
            if not wp:
                continue
            d = eval_combo(legs[tag]["ret_timed"], wp)
            d.pop("_nav"); d.pop("_occ")
            transfer[f"{src}→{tag}"] = dict(w=wp, **d)

    # 趋势腿窗口替换：4 年 / 5 年
    scen = {}
    for nm, w0 in (("最稳", {k.replace("w_", ""): v for k, v in best["W4|timed"].items()
                             if k.startswith("w_") and v > 0}),
                   ("进攻", {k.replace("w_", ""): v for k, v in best["W4|timed|maxcagr"].items()
                             if k.startswith("w_") and v > 0}),
                   ("推荐", {"sv": .60, "arb": .15, "cs": .10, "trend": .15}),
                   ("现行四腿", {"sv": .45, "arb": .20, "cs": .10, "trend": .25})):
        for yrs in (4, 5):
            t = trend_window_test(legs, w0, yrs)
            t.to_csv(LG / f"long_scen_{nm}_{yrs}y.csv", index=False, encoding="utf-8-sig")
            scen[f"{nm}|{yrs}y"] = dict(
                w=w0,
                n=int(len(t)),
                cagr=dict(p05=float(t["cap_cagr"].quantile(.05)), med=float(t["cap_cagr"].median()),
                          p95=float(t["cap_cagr"].quantile(.95)), min=float(t["cap_cagr"].min()),
                          max=float(t["cap_cagr"].max())),
                mdd=dict(p05=float(t["cap_mdd"].quantile(.05)), med=float(t["cap_mdd"].median()),
                         worst=float(t["cap_mdd"].min())),
                calmar=dict(p05=float(t["cap_calmar"].quantile(.05)), med=float(t["cap_calmar"].median()),
                            p95=float(t["cap_calmar"].quantile(.95)), min=float(t["cap_calmar"].min())),
                worst_start=str(t.loc[t["cap_mdd"].idxmin(), "start"]) if len(t) else "",
                best_start=str(t.loc[t["cap_cagr"].idxmax(), "start"]) if len(t) else "")

    say("[6/6] 落盘")
    summary = dict(
        period={tag: [str(d["ret"].index.min().date()), str(d["ret"].index.max().date()),
                      int(len(d["ret"]))] for tag, d in legs.items()},
        note={tag: d["note"] for tag, d in legs.items()},
        margin=MARGIN, cash=CASH, target=TARGET, hard=HARD, sv_cap=SV_CAP, arb_cap=ARB_CAP,
        vol_cap=VOL_CAP, sv_cal=SV_CAL, best=best, bench=bench, corr=corr,
        wf=wfres, transfer=transfer, filt=FILT, scen=scen,
    )
    (LG / "long_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), "utf-8")
    for tag, d in legs.items():
        d["ret"].to_csv(LG / f"long_legs_{tag}_raw.csv", encoding="utf-8-sig")
        d["ret_timed"].to_csv(LG / f"long_legs_{tag}.csv", encoding="utf-8-sig")
    pd.DataFrame({k: nav(v) for k, v in curves_all.items()}).to_csv(LG / "long_nav.csv", encoding="utf-8-sig")
    for tag, d in legs.items():
        pd.DataFrame({f"{tag}|{c}": nav(d["ret_timed"][c]) for c in d["ret_timed"].columns})             .to_csv(LG / f"long_nav_legs_{tag}.csv", encoding="utf-8-sig")
    pd.DataFrame(yearly).to_csv(LG / "long_yearly.csv", encoding="utf-8-sig")

    # 每个窗口：最优（Calmar/年化）+ 基准 的净值与占用
    for tag in ("W4", "W3", "W2", "W0"):
        R = legs[tag]["ret_timed"]
        rows = {}
        keys = []
        for nm in ("timed", "raw"):
            if f"{tag}|{nm}" in best:
                keys += [(f"最优Calmar_{nm}", {k.replace('w_',''): v for k, v in best[f'{tag}|{nm}'].items()
                                               if k.startswith('w_') and v > 0})]
            if f"{tag}|{nm}|maxcagr" in best:
                keys += [(f"最优年化_{nm}", {k.replace('w_',''): v for k, v in best[f'{tag}|{nm}|maxcagr'].items()
                                             if k.startswith('w_') and v > 0})]
        if tag == "W4":
            for nm, w in cands.items():
                if set(w) <= set(R.columns):
                    keys.append((nm, w))
        for nm, w in keys:
            d = eval_combo(R, w)
            rows[f"nav|{nm}"] = d["_nav"] * 1000
            rows[f"occ|{nm}"] = d["_occ"] * 100
        pd.DataFrame(rows).to_csv(LG / f"long_best_{tag}.csv", encoding="utf-8-sig")
        (LG / f"long_best_{tag}_w.json").write_text(
            json.dumps({nm: w for nm, w in keys}, ensure_ascii=False, indent=1), "utf-8")

    L = ["=== 多年度四腿组合：结论数字 ==="]
    for k, v in best.items():
        L.append(f"{k}: {v['key']}  capCalmar {v['cap_calmar']:.2f}  cagr {v['cap_cagr']:.2f}%  "
                 f"vol {v['cap_vol']:.2f}%  mdd {v['cap_mdd']:.2f}%  k {v['i_k_mean']:.2f}  "
                 f"占用 {v['i_use']:.1f}%  约束 {v['i_bind']}")
    L.append("--- 基准 W4 ---")
    for k, v in bench.items():
        L.append(f"{k:24s} 名义 {v['nom_cagr']:6.2f}%/{v['nom_mdd']:6.2f}% Calmar {v['nom_calmar']:5.2f} | "
                 f"资金 {v['cap_cagr']:6.2f}%/{v['cap_mdd']:6.2f}% Calmar {v['cap_calmar']:5.2f} "
                 f"k {v['i_k_mean']:.2f} 占用 {v['i_use']:.1f}%")
    L.append("--- 前推（前60%寻优→后40%验证）---")
    for k, v in wfres.items():
        L.append(f"{k}: 训练 {v['key']} train {v['train']['cagr']:.2f}%/{v['train']['calmar']:.2f} | "
                 f"测试 {v['test']['cagr']:.2f}%/{v['test']['calmar']:.2f}（等权 {v['test_eq']['cagr']:.2f}%/{v['test_eq']['calmar']:.2f}）")
    L.append("--- 迁移（W4最优权重套到别的窗口）---")
    for k, v in transfer.items():
        L.append(f"{k}: w={{{', '.join(f'{a}:{b:.2f}' for a,b in v['w'].items())}}} "
                 f"资金 {v['cap_cagr']:.2f}%/{v['cap_mdd']:.2f}% Calmar {v['cap_calmar']:.2f} k {v['i_k_mean']:.2f}")
    print("\n".join(L))
    (LG / "long_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
