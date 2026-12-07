"""期权卖方 × 海龟 CTA：同品种池 vs 各自最优品种池

问题
----
卖方（short vol）和海龟（trend）可能天然对冲。若两者用**同一批品种**，对冲更直接，
但每条腿都放弃了各自最擅长的品种；若**各用各的最优品种**，单腿更强、分散更好，
但对冲可能变弱。哪种组合的 Calmar / Sharpe / 回撤更好？

口径
----
卖方：qiquan multi18 的 9 个卖方 sleeve，按 final_system.W 逐日配权，
      取每个品种的日损益贡献（元 / 1000 万本金），2022-01-04 ~ 2026-10-30。
海龟：shortterm.rh_turtle 的 15/15 + 2N 引擎，每品种 0.5% 风险，逐日盯市损益。
组合：两条腿各自按全样本波动缩放到 10% 年化，再网格搜索最优权重（最大化 Calmar）。
      同时报告：单腿指标、相关、尾部对冲、风险贡献、ERC、50/50、2025-2026 OOS。

用法
----
    .venv\Scripts\python.exe -m portfolio.sv_turtle_pool
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from shortterm.data import specs
from shortterm.rh_turtle import Config, load_panel, run_product

ROOT = Path(__file__).resolve().parents[1]
QQ = Path(r"D:\qiquan\全部进度_20261031")
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261125c_期权卖方与海龟品种池"
REP.mkdir(parents=True, exist_ok=True)
CAP = 1e7
ANN = 244

SELLER18 = ["MO", "IO", "HO", "CU", "AL", "ZN", "AU", "AG", "RB", "SC",
            "MA", "TA", "SA", "CF", "SR", "RM", "PK", "OI"]
SELLER15 = [p for p in SELLER18 if p not in ("MO", "IO", "HO")]
TURTLE20 = ["HC", "RB", "AL", "CU", "J", "SC", "P", "RU", "TA", "SA",
            "CF", "Y", "LC", "BZ", "EC", "BR", "LH", "AO", "PL", "AU"]
SAME8 = sorted(set(SELLER18) & set(TURTLE20))
SAME15 = SELLER15
UNION = sorted(set(SELLER15) | set(TURTLE20))
SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}


# ------------------------------------------------------------------ 数据
def load_sv_products() -> pd.DataFrame:
    """卖方按品种的逐日损益（元 / 1000 万本金）。"""
    d = pickle.load(open(QQ / "04_数据" / "data" / "multi18_results.pkl", "rb"))
    f = pickle.load(open(ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    daily, caps, W = d["daily"].astype(float), d["caps"], f["W"]
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    R = daily.div(caps.reindex(daily.columns), axis=1).fillna(0.0)
    cols = [c for c in daily.columns if c.split("|")[1].split(" ")[0] in SHORT]
    sub = Wa[cols]
    sw = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    contrib = sw * R[cols] * CAP
    out = contrib.T.groupby(lambda c: c.split("|")[0]).sum().T
    out.index = pd.to_datetime(out.index)
    out = out.loc["2022-01-04":"2026-10-30"]
    return out


def load_turtle_products() -> pd.DataFrame:
    cache = OUT / "turtle_products_pnl.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
        d.index = pd.to_datetime(d.index)
        return d
    panel = load_panel(UNION)
    sp, _, _ = specs()
    cols = {}
    for p, g in panel.items():
        mult = float(sp.at[p, "mult"]) if p in sp.index else 10.0
        tick = float(sp.at[p, "tick"]) if p in sp.index else 1.0
        r = run_product(p, g, mult, tick, Config())
        cols[p] = r.pnl
        print(f"  turtle {p} {len(g)} bars, pnl {r.pnl.sum()/1e4:,.0f} 万", flush=True)
    d = pd.concat(cols, axis=1).sort_index().fillna(0.0)
    d.to_parquet(cache)
    return d


# ------------------------------------------------------------------ 指标
def stat(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {}
    nav = (1 + r).cumprod()
    yrs = len(r) / ANN
    ann = nav.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(ANN)
    mdd = float((nav / nav.cummax() - 1).min())
    return {"年化%": round(ann * 100, 2), "波动%": round(vol * 100, 2),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(ANN), 2) if r.std() > 0 else np.nan,
            "最大回撤%": round(mdd * 100, 2),
            "Calmar": round(ann / abs(mdd), 2) if mdd < 0 else np.nan,
            "最差日%": round(r.min() * 100, 2), "天数": len(r)}


def vol_norm(r: pd.Series, target: float = 0.10) -> pd.Series:
    v = r.std() * np.sqrt(ANN)
    return r * (target / v) if v > 0 else r


def leg_pair(sv: pd.DataFrame, tu: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, pd.Series]:
    """取子池，返回两条腿的原始日收益（未缩放，元/1000万 → 收益率）。"""
    s = sv.reindex(columns=cols).fillna(0.0).sum(axis=1) / CAP
    t = tu.reindex(columns=cols).fillna(0.0).sum(axis=1) / CAP
    idx = s.index.intersection(t.index)
    return s.reindex(idx).fillna(0.0), t.reindex(idx).fillna(0.0)


def combine(s: pd.Series, t: pd.Series, tag: str) -> dict:
    """两条腿缩放到 10% 波动，网格搜索最优 Calmar。"""
    S, T = vol_norm(s), vol_norm(t)
    rows = []
    for w in np.arange(0.05, 0.951, 0.05):
        p = w * S + (1 - w) * T
        rows.append({"w_sv": round(float(w), 2), **stat(p)})
    R = pd.DataFrame(rows)
    best = R.sort_values("Calmar", ascending=False).iloc[0].to_dict()
    best_sharpe = R.sort_values("Sharpe", ascending=False).iloc[0].to_dict()
    # ERC（逆波动；缩放后两腿波动都是 10%，即 50/50）
    erc = R.iloc[(R["w_sv"] - 0.5).abs().argmin()].to_dict()
    # 50/50
    p50 = 0.5 * S + 0.5 * T
    # 风险贡献
    w = best["w_sv"]
    p = w * S + (1 - w) * T
    cov = np.cov(np.vstack([S, T]))
    var = np.var(p)
    rc_s = w * (w * cov[0, 0] + (1 - w) * cov[0, 1]) / var
    rc_t = (1 - w) * ((1 - w) * cov[1, 1] + w * cov[0, 1]) / var
    # 尾部
    q_t = T.quantile(0.10)
    q_s = S.quantile(0.10)
    tail_t = S[T <= q_t]
    tail_s = T[S <= q_s]
    corr = float(S.corr(T))
    corr_tail = float(S[T <= q_t].corr(T[T <= q_t]))
    div_ratio = (w * S.std() + (1 - w) * T.std()) / p.std()
    return {"scenario": tag,
            "S_raw": s, "T_raw": t,
            "sv_单腿": stat(S), "tu_单腿": stat(T),
            "corr": round(corr, 3), "corr_tail_tu最差10%": round(corr_tail, 3),
            "tu最差10%时卖方均值%": round(float(tail_t.mean() * 100), 3),
            "卖方最差10%时海龟均值%": round(float(tail_s.mean() * 100), 3),
            "diversification_ratio": round(float(div_ratio), 3),
            "最优Calmar权重": best, "最优Sharpe权重": best_sharpe,
            "ERC": erc, "50/50": stat(p50),
            "风险贡献_卖方": round(float(rc_s), 3), "风险贡献_海龟": round(float(rc_t), 3),
            "best_series": p, "S": S, "T": T, "grid": R}


def main() -> None:
    pd.set_option("display.width", 240)
    sv = load_sv_products()
    tu = load_turtle_products()
    idx = sv.index.intersection(tu.index)
    sv, tu = sv.reindex(idx), tu.reindex(idx)
    print(f"区间 {idx.min().date()} ~ {idx.max().date()}，{len(idx)} 日；卖方 {sv.shape[1]} 品种，海龟 {tu.shape[1]} 品种")

    # 卖方品种贡献（用于“各自最优”）
    sv_tot = sv.sum().sort_values(ascending=False)
    tu_cal = {p: stat((tu[p] / CAP).dropna()).get("Calmar", -9) for p in tu.columns}
    tu_cal = pd.Series(tu_cal).sort_values(ascending=False)
    print("\n卖方贡献（万元）:", (sv_tot / 1e4).round(0).head(10).to_dict())
    print("海龟单品种 Calmar:", tu_cal.head(10).round(2).to_dict())

    sv_top8 = list(sv_tot.head(8).index)
    sv_top15 = list(sv_tot.head(15).index)
    tu_top8 = list(tu_cal.head(8).index)
    tu_top15 = list(tu_cal.head(15).index)
    SC = [
        ("同池8", SAME8, SAME8),
        ("同池15", SELLER15, SELLER15),
        ("卖方8+海龟20", SAME8, TURTLE20),
        ("卖方15+海龟20", SELLER15, TURTLE20),
        ("卖方18+海龟8", SELLER18, SAME8),
        ("卖方18+海龟15", SELLER18, SELLER15),
        ("各自全池", SELLER18, TURTLE20),
        ("各自Top8", sv_top8, tu_top8),
        ("各自Top15", sv_top15, tu_top15),
    ]
    results = {}
    for tag, scols, tcols in SC:
        s = sv.reindex(columns=scols).fillna(0).sum(axis=1) / CAP
        t = tu.reindex(columns=tcols).fillna(0).sum(axis=1) / CAP
        idx2 = s.index.intersection(t.index)
        s, t = s.reindex(idx2).fillna(0), t.reindex(idx2).fillna(0)
        r = combine(s, t, tag)
        results[tag] = r
        b = r["最优Calmar权重"]
        print(f"{tag:14s} 卖方Calmar {r['sv_单腿']['Calmar']:5.2f}  海龟Calmar {r['tu_单腿']['Calmar']:5.2f}  "
              f"corr {r['corr']:+.3f}  最优w_sv {b['w_sv']:.2f}  "
              f"组合年化 {b['年化%']:6.2f}% 回撤 {b['最大回撤%']:7.2f}% Calmar {b['Calmar']:5.2f} "
              f"Sharpe {b['Sharpe']:4.2f}")

    # 保守口径：卖方可执行口径 Sharpe 1.81 / 研究口径 3.26 ≈ 0.55 折
    HAIRCUT = 0.55
    cons = {}
    for tag in ("同池8", "同池15", "卖方8+海龟20", "卖方15+海龟20",
                "卖方18+海龟8", "卖方18+海龟15", "各自全池", "各自Top8", "各自Top15"):
        r = results[tag]
        s_cons = r["S_raw"] - (1 - HAIRCUT) * r["S_raw"].mean()
        cons[tag] = combine(s_cons, r["T_raw"], tag + "_保守")

    # 汇总表
    def row_of(tag, r, caliber):
        b = r["最优Calmar权重"]
        return {"场景": tag, "口径": caliber, "卖方Calmar": r["sv_单腿"]["Calmar"],
                     "海龟Calmar": r["tu_单腿"]["Calmar"], "corr": r["corr"],
                     "corr_tail": r["corr_tail_tu最差10%"],
                     "卖方在最差10%日均值%": r["tu最差10%时卖方均值%"],
                     "diversification": r["diversification_ratio"],
                     "最优w_sv": b["w_sv"], "组合年化%": b["年化%"],
                     "组合波动%": b["波动%"], "组合回撤%": b["最大回撤%"],
                     "组合Calmar": b["Calmar"], "组合Sharpe": b["Sharpe"],
                     "风险贡献_卖方": r["风险贡献_卖方"], "风险贡献_海龟": r["风险贡献_海龟"],
                     "ERC_Calmar": r["ERC"]["Calmar"], "50/50_Calmar": r["50/50"]["Calmar"]}

    rows = [row_of(t, r, "研究") for t, r in results.items()]
    rows += [row_of(t, r, "保守(卖方×0.55)") for t, r in cons.items()]
    S = pd.DataFrame(rows)
    S.to_csv(REP / "场景汇总.csv", index=False, encoding="utf-8-sig")
    print("\n", S.to_string(index=False))

    # 网格明细
    with pd.ExcelWriter(REP / "权重网格.xlsx") as xw:
        for tag, r in results.items():
            r["grid"].to_excel(xw, sheet_name=tag[:28], index=False)

    # 日收益
    daily = pd.DataFrame({tag: r["best_series"] for tag, r in results.items()})
    daily.to_csv(REP / "最优组合日收益.csv", encoding="utf-8-sig")
    r0 = results["各自全池"]
    pd.DataFrame({"sv": r0["S"], "tu": r0["T"]}).to_csv(REP / "两条腿日收益_各自全池.csv",
                                                       encoding="utf-8-sig")

    # 分年
    yr = []
    for tag, r in results.items():
        p = r["best_series"]
        for y, g in p.groupby(p.index.year):
            yr.append({"场景": tag, "年份": y, "收益%": round(((1 + g).prod() - 1) * 100, 2)})
    pd.DataFrame(yr).to_csv(REP / "分年收益.csv", index=False, encoding="utf-8-sig")

    # 2025-2026 OOS：用 2022-2024 的波动缩放 + 选权重
    oos = []
    for tag, r in results.items():
        S_raw, T_raw = r["S_raw"], r["T_raw"]
        S24 = S_raw.loc[:"2024-12-31"]
        T24 = T_raw.loc[:"2024-12-31"]
        vs = S24.std() * np.sqrt(ANN)
        vt = T24.std() * np.sqrt(ANN)
        S24n, T24n = S24 * (0.10 / vs), T24 * (0.10 / vt)
        best = None
        for w in np.arange(0.05, 0.951, 0.05):
            m = stat(w * S24n + (1 - w) * T24n)
            if best is None or m.get("Calmar", -9) > best[0]:
                best = (m.get("Calmar", -9), w)
        w = best[1]
        S25n = S_raw.loc["2025-01-01":] * (0.10 / vs)
        T25n = T_raw.loc["2025-01-01":] * (0.10 / vt)
        p_oos = w * S25n + (1 - w) * T25n
        oos.append({"场景": tag, "训练最优w_sv": w, "训练Calmar": best[0], **stat(p_oos)})
    O = pd.DataFrame(oos)
    O.to_csv(REP / "OOS_2025_2026.csv", index=False, encoding="utf-8-sig")
    print("\nOOS 2025-2026（波动缩放与权重都用 2022-2024）")
    print(O.to_string(index=False))

    print(f"\n输出目录：{REP}")


    # 真 OOS：TopN 也只用 2022-2024 选
    oos2 = []
    sv_tr, tu_tr = sv.loc[:"2024-12-31"], tu.loc[:"2024-12-31"]
    for N in (8, 15):
        sv_top = list(sv_tr.sum().sort_values(ascending=False).head(N).index)
        tu_rank = pd.Series({p: stat((tu_tr[p] / CAP).dropna()).get("Calmar", -9)
                             for p in tu_tr.columns}).sort_values(ascending=False)
        tu_top = list(tu_rank.head(N).index)
        s = sv.reindex(columns=sv_top).fillna(0).sum(axis=1) / CAP
        t = tu.reindex(columns=tu_top).fillna(0).sum(axis=1) / CAP
        vs = s.loc[:"2024-12-31"].std() * np.sqrt(ANN)
        vt = t.loc[:"2024-12-31"].std() * np.sqrt(ANN)
        s24, t24 = s.loc[:"2024-12-31"] * (0.10 / vs), t.loc[:"2024-12-31"] * (0.10 / vt)
        best = None
        for w in np.arange(0.05, 0.951, 0.05):
            m = stat(w * s24 + (1 - w) * t24)
            if best is None or m.get("Calmar", -9) > best[0]:
                best = (m.get("Calmar", -9), w)
        w = best[1]
        p_oos = w * s.loc["2025-01-01":] * (0.10 / vs) + (1 - w) * t.loc["2025-01-01":] * (0.10 / vt)
        oos2.append({"场景": f"各自Top{N}(训练期选)", "卖方品种": "、".join(sv_top),
                     "海龟品种": "、".join(tu_top), "训练最优w_sv": w,
                     "训练Calmar": best[0], **stat(p_oos)})
    O2 = pd.DataFrame(oos2)
    O2.to_csv(REP / "OOS_2025_2026_TopN.csv", index=False, encoding="utf-8-sig")
    print()
    print("真 OOS 2025-2026（TopN 用 2022-2024 选）")
    print(O2.to_string(index=False))

if __name__ == "__main__":
    main()
