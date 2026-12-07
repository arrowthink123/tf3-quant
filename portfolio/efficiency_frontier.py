"""收益/回撤效率诊断与重配（2026-12-01）。

用户感觉：「收益率不够，回撤反而有点大」。这里把这句话拆成三个可以量化的问句：
1. 收益是被谁拖住的？（每条腿的「资金效率 / 风险效率 / 贡献占比」）
2. 想要更高收益，代价到底是什么？（在同样的回撤目标下，能做到多少年化）
3. 有没有免费的午餐？（加波动率买家腿、给趋势腿装刹车）

口径：月度收益（2022-08 ~ 2026-11，5 条腿：卖方/套利/选股/趋势/波动率买家），
      杠杆按「月度回撤达到目标」反推（cap 3x），所以回撤是月度口径，比日频略乐观。
产出：out/efficiency.json、figs/fig_eff_*、报告 06
用法：python -m portfolio.efficiency_frontier
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_lines, say

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.0}
CUR = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25, "volL": 0.0}
LEGS = ["sv", "arb", "cs", "trend", "volL"]
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000选股", "trend": "海龟趋势", "volL": "买跨式(便宜时才买)"}


def monthly_legs() -> pd.DataFrame:
    L = pd.read_parquet(OUT / "legs_trend.parquet")
    L.index = pd.to_datetime(L.index)
    M = (1 + L[["sv", "arb", "cs", "trend"]]).groupby(L.index.to_period("M")).prod() - 1
    M.index = M.index.to_timestamp("M")
    # 波动率买家腿：只在 IV<0.9RV 时建仓，按月取平均（没建仓的月份 = 0）
    T = pd.read_parquet(OUT / "vol_long_trades.parquet")
    T = T[T["iv_rv"] < 0.9].copy()
    T["entry"] = pd.to_datetime(T["entry"])
    v = T.groupby(T["entry"].dt.to_period("M"))["ret"].mean()
    v.index = v.index.to_timestamp("M")
    M["volL"] = v.reindex(M.index).fillna(0.0)
    # 买跨式的逐月收益是「权利金口径」（动辄 ±几十%），先缩放到 10% 年化波动，才和别的腿可比
    vol_ann = M["volL"].std() * np.sqrt(12)
    M["volL"] = M["volL"] * (0.10 / vol_ann)
    return M[LEGS]


def brake(r: pd.Series, thr=-0.08, scale=0.5, hold=3) -> pd.Series:
    """月度版回撤刹车：距 12 个月高点回撤超 thr → 之后 hold 个月仓位减半。"""
    eq = (1 + r).cumprod()
    dd = eq / eq.rolling(12, min_periods=6).max() - 1
    trig = (dd < thr)
    g = pd.Series(1.0, index=r.index)
    left = 0
    for i, t in enumerate(trig.to_numpy()):
        if t:
            left = hold
        if left > 0:
            g.iloc[i] = scale
            left -= 1
    return r * g


def mstat(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=cagr * 100, vol=r.std() * np.sqrt(12) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(12)) if r.std() > 0 else np.nan,
                worst_m=float(r.min() * 100))


def leverage_to_dd(r: pd.Series, target: float, cap=3.0) -> float:
    """找一个杠杆，使月度口径的最大回撤 = target（正数，如 0.05）。"""
    mdd = abs(mstat(r)["mdd"]) / 100
    if mdd <= 1e-9:
        return 1.0
    return float(min(cap, target / mdd))


def grid_weights(step=0.05, cap=0.60, vcap=0.15):
    n = int(round(1 / step))
    W = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                for d in range(n + 1 - a - b - c):
                    e = n - a - b - c - d
                    w = np.array([a, b, c, d, e], float) / n
                    if w.max() > cap + 1e-9 or w[4] > vcap + 1e-9:
                        continue
                    W.append(w)
    return np.array(W)


def main():
    M = monthly_legs()
    say(f"月度样本：{M.index.min().date()} ~ {M.index.max().date()}，{len(M)} 个月")
    say("")

    # ---------- 1) 每条腿的效率
    rows = []
    for k in LEGS:
        s = mstat(M[k])
        rows.append({"腿": CN[k], "key": k, "年化%": s["cagr"], "波动%": s["vol"],
                     "月度MDD%": s["mdd"], "Calmar": s["calmar"],
                     "每1%保证金产出pp": (s["cagr"] * CUR[k]) / (MARGIN[k] * 100) if MARGIN[k] > 0 else np.nan,
                     "当前贡献pp": s["cagr"] * CUR[k],
                     "当前权重%": CUR[k] * 100})
    E = pd.DataFrame(rows)
    say("① 每条腿的效率（2022-08 ~ 2026-11）")
    say(E.round(2).to_string(index=False))
    say(f"\n当前 45/20/10/25 合计年化 {E['当前贡献pp'].sum():.2f}%")

    # ---------- 2) 有效前沿：给定回撤目标，最多能拿多少年化
    W = grid_weights()
    R = M[LEGS].to_numpy()
    res = []
    for i in range(0, len(W), 2000):
        w = W[i:i + 2000]
        r = R @ w.T                                    # (T, n)
        eq = np.cumprod(1 + r, axis=0)
        cagr = eq[-1] ** (12 / len(r)) - 1
        mdd = (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
        res.append(np.column_stack([cagr * 100, mdd * 100, w]))
    D = pd.DataFrame(np.vstack(res), columns=["cagr", "mdd", *LEGS])
    D["calmar"] = np.where(D["mdd"] < 0, D["cagr"] / D["mdd"].abs(), np.nan)

    cur = mstat(M[LEGS] @ np.array([CUR[k] for k in LEGS]))
    say(f"\n② 现行配比（1x）：年化 {cur['cagr']:.2f}%  波动 {cur['vol']:.2f}%  "
        f"月度MDD {cur['mdd']:.2f}%  Calmar {cur['calmar']:.2f}")

    targets = [2.0, 3.0, 4.0, 5.0, 8.0]          # 单位：%
    front = []
    for t in targets:
        lev = leverage_to_dd(M[LEGS] @ np.array([CUR[k] for k in LEGS]), t / 100)
        front.append({"目标回撤": t, "方案": "现行配比", "杠杆": lev,
                      "年化": cur["cagr"] * lev, "回撤": cur["mdd"] * lev,
                      "配比": "45/20/10/25/0"})
        sub = D.assign(lev=lambda d: np.minimum(3.0, t / d["mdd"].abs()),
                       lev_cagr=lambda d: d["cagr"] * np.minimum(3.0, t / d["mdd"].abs()))
        best = sub.sort_values("lev_cagr", ascending=False).iloc[0]
        front.append({"目标回撤": t, "方案": "最优配比（样本内）", "杠杆": best["lev"],
                      "年化": best["lev_cagr"], "回撤": best["mdd"] * best["lev"],
                      "配比": "/".join(f"{best[k] * 100:.0f}" for k in LEGS)})
    F = pd.DataFrame(front)
    say("\n③ 同样的回撤目标，能做到多少年化（样本内最优）")
    say(F.round(2).to_string(index=False))

    # ---------- 3) 三个候选方案（可解释，不是纯优化结果）
    cand = {
        "现行 45/20/10/25": {"sv": .45, "arb": .20, "cs": .10, "trend": .25, "volL": 0},
        "A 砍死钱 30/10/10/45/5": {"sv": .30, "arb": .10, "cs": .10, "trend": .45, "volL": .05},
        "B 趋势为主 20/10/10/55/5": {"sv": .20, "arb": .10, "cs": .10, "trend": .55, "volL": .05},
        "C 只留趋势+选股 0/0/20/75/5": {"sv": 0, "arb": 0, "cs": .20, "trend": .75, "volL": .05},
    }
    rows = []
    for nm, w in cand.items():
        r = M[LEGS] @ np.array([w[k] for k in LEGS])
        s = mstat(r)
        lev4 = leverage_to_dd(r, 0.04)
        lev8 = leverage_to_dd(r, 0.08)
        rows.append({"方案": nm, "1x年化%": s["cagr"], "1x回撤%": s["mdd"], "Calmar": s["calmar"],
                     "4%回撤下杠杆": lev4, "4%回撤下年化": s["cagr"] * lev4,
                     "8%回撤下杠杆": lev8, "8%回撤下年化": s["cagr"] * lev8})
    C = pd.DataFrame(rows)
    say("\n④ 四个候选方案")
    say(C.round(2).to_string(index=False))

    # ---------- 4) 趋势腿装刹车 + 20 年压力下的折扣
    trend_full = 12.74      # 2006-2026 全年化
    trend_full_mdd = -16.32
    say(f"\n⑤ 20 年口径的现实检查：趋势腿全历史 {trend_full:.2f}% / {trend_full_mdd:.2f}%")
    stress = []
    for nm, w in cand.items():
        for lev in (1.0, 2.0):
            # 假设非趋势腿在最坏月份不赚钱（悲观），趋势腿按全历史 MDD 打到
            dd = w["trend"] * trend_full_mdd * lev
            stress.append({"方案": nm, "杠杆": lev, "趋势腿贡献的回撤%": dd,
                           "叠两倍杠杆": dd * 1.0})
    S = pd.DataFrame(stress)
    say(S.round(2).to_string(index=False))

    # ---------- 5) 样本外：2022-08~2024-12 选，2025-01 起验证
    is_idx = M.index <= pd.Timestamp("2024-12-31")
    oos_idx = M.index > pd.Timestamp("2024-12-31")
    oos = []
    for nm, w in cand.items():
        r = M[LEGS] @ np.array([w[k] for k in LEGS])
        oos.append({"方案": nm, **{f"IS_{k}": v for k, v in mstat(r[is_idx]).items()},
                    **{f"OOS_{k}": v for k, v in mstat(r[oos_idx]).items()}})
        rb = brake(M["trend"])
        r2 = pd.concat([M.drop(columns=["trend"]), rb.rename("trend")], axis=1)[LEGS] @ np.array([w[k] for k in LEGS])
        oos.append({"方案": nm + "＋刹车",
                    **{f"IS_{k}": v for k, v in mstat(r2[is_idx]).items()},
                    **{f"OOS_{k}": v for k, v in mstat(r2[oos_idx]).items()}})
    O = pd.DataFrame(oos)
    say("\n⑥ 样本内（2022-08~2024-12） / 样本外（2025-01~2026-11）")
    say(O[["方案", "IS_cagr", "IS_mdd", "IS_calmar", "OOS_cagr", "OOS_mdd", "OOS_calmar"]]
        .round(2).to_string(index=False))

    # ---------- 4b) 决策表：不同杠杆下的收益与两种回撤估计
    dec = []
    for nm, w in cand.items():
        for brk in (False, True):
            M2 = M.copy()
            if brk:
                M2["trend"] = brake(M["trend"])
            r = M2[LEGS] @ np.array([w[k] for k in LEGS])
            s1 = mstat(r)
            occ = sum(w[k] * MARGIN[k] for k in LEGS)
            lev70 = min(3.0, 0.70 / occ) if occ > 0 else 1.0
            trend_mdd = -12.25 if brk else -16.32        # 20 年趋势腿 MDD（刹车前后）
            for lev in (1.5, 2.03, 2.5, lev70):
                dec.append({"方案": nm + ("＋刹车" if brk else ""),
                            "杠杆": round(lev, 2),
                            "年化%": s1["cagr"] * lev,
                            "月度回撤%": s1["mdd"] * lev,
                            "坏年份估计%": w["trend"] * trend_mdd * lev,
                            "占保证金%": occ * lev * 100})
    DEC = pd.DataFrame(dec)
    DEC = DEC[DEC["占保证金%"] <= 100.0]
    DEC.to_csv(OUT / "efficiency_decision.csv", index=False, encoding="utf-8-sig")
    say("")
    say("④c 决策表（占保证金 ≤100% 的组合；「坏年份估计」只算趋势那块的 20 年最差）")
    sel = DEC[DEC["杠杆"].isin([1.5, 2.03, 2.5])]
    say(sel.round(2).to_string(index=False))

    # ---------- 图
    eqs = {}
    for nm, w in cand.items():
        r = M[LEGS] @ np.array([w[k] for k in LEGS])
        lev = leverage_to_dd(r, 0.08)
        eqs[f"{nm}（杠杆{lev:.2f}x→8%回撤）"] = (1 + r * lev).cumprod()
    f1 = plot_lines(eqs, FIG / "fig_eff_frontier.png",
                    "同样把回撤放大到 8%：四个方案谁赚得多（月度，起点 1.00）")
    f2 = plot_lines({CN[k]: (1 + M[k]).cumprod() for k in LEGS},
                    FIG / "fig_eff_legs.png", "五条腿各自的净值（1x，不放大）")

    res = dict(monthly_sample=[str(M.index.min().date()), str(M.index.max().date()), len(M)],
               legs=E.round(3).to_dict("records"), cur=cur,
               frontier=F.round(3).to_dict("records"),
               cand=C.round(3).to_dict("records"), stress=S.round(3).to_dict("records"),
               is_oos=O.round(3).to_dict("records"),
               decision=DEC.round(3).to_dict("records"),
               trend_full=[trend_full, trend_full_mdd],
               figs=[str(f1), str(f2)])
    (OUT / "efficiency.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                    default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "efficiency.json"))
    return res


if __name__ == "__main__":
    main()
