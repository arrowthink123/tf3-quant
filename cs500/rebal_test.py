"""调仓周期测试：月度 vs 周度 vs 「跑输指数 0.5% 就调」——逐日事件驱动（2026-12-06）。

三种方案（同一套选股规则：池内按分数取前 N%、缓冲带 buffer、市值权重配平、单边 12bp）
    M  月度调仓：每月最后一个交易日调
    W  周度调仓：每 5 个交易日调一次
    T  触发调仓：每个交易日检查「当日篮子 − 指数 ≤ −0.5%」→ 次日按最新预测重构组合
       （另外给一个 T' 变体：只在触发时调，且触发后至少隔 10 个交易日才允许再触发，避免抖动）

口径
    · 决策在收盘后（用不晚于当日的预测），收益从次日开始计；
    · 权重在两次调仓之间不再平衡（自然漂移）；
    · 篮子当日收益 = Σ w_i × 个股当日收益（用后复权价）；
    · 指数用 000905（中证500）/ 000852（中证1000）。

产出
    cs500/out/rebal_{univ}_{mode}.csv      日频：篮子里/指数/差异/是否调仓
    cs500/out/rebal_summary.json
用法
    python -X utf8 -m cs500.rebal_test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cs500.backtest_cs import load_all, perf  # noqa: E402

O5 = BASE / "cs500" / "out"
ANN = 244
COST = 0.0012
IDX_SYM = {"cq500": "sh000905", "cq1000": "sh000852"}


def say(*a):
    print(*a, flush=True)


def simulate(univ: str, model: str, mode: str, top=0.35, rank_col="slope",
             buffer=0.80, cost=COST, thr=-0.005, cooldown=0):
    P, U, px, idxs, fut = load_all(univ, model)
    by_date = {d: g.set_index("code") for d, g in P.groupby("date")}
    pdays = np.array(sorted(by_date))
    udates = np.array(sorted(U["date"].unique()))
    U_by_date = {d: g.set_index("code")["weight"] for d, g in U.groupby("date")}

    ret = px.pct_change(fill_method=None)
    idx_ret = idxs.pct_change()

    days = px.index[(px.index >= pdays.min()) & (px.index <= px.index.max())]
    w, prev_w = None, None
    rows = []
    last_rebal_i, n_reb = -10 ** 6, 0
    month_seen = {}

    for i, d in enumerate(days[:-1]):
        d_next = days[i + 1]
        # 当日实现的篮子/指数收益（用上一日收盘的权重）
        if w is None:
            r_b = 0.0
            r_i = float(idx_ret.get(d, 0.0) or 0.0)
            diff = 0.0
        else:
            r_b = float((ret.loc[d, w.index].fillna(0.0) * w).sum())
            r_i = float(idx_ret.get(d, 0.0) or 0.0)
            diff = r_b - r_i

        # 是否调仓（在 d 收盘做决策）
        do = False
        if w is None:
            do = True                                     # 首次建仓
        elif mode == "M":
            nxt_d = days[i + 1]
            do = pd.Period(nxt_d, "M") != pd.Period(d, "M")   # 月末最后一个交易日
        elif mode == "W":
            do = (i - last_rebal_i) >= 5
        elif mode == "T":
            do = (diff <= thr) and (i - last_rebal_i) >= cooldown

        cost_today = 0.0
        if do:
            src = pdays[pdays <= np.datetime64(d)]
            if len(src):
                g = by_date[src[-1]]
                prior = udates[udates <= np.datetime64(d)]
                if len(prior):
                    uni = U_by_date[prior[-1]]
                    g = g[g.index.isin(uni.index)]
                    if len(g) >= 50:
                        k = max(50, int(round(len(g) * top)))
                        sc = g[rank_col]
                        pct = sc.rank(pct=True)
                        if prev_w is not None and buffer:
                            keep = [c for c in prev_w.index if c in pct.index and pct[c] >= 1 - buffer]
                            room = k - len(keep)
                            add = sc.drop(index=[c for c in keep if c in sc.index], errors="ignore") \
                                    .nlargest(max(room, 0)).index
                            sel = list(keep) + list(add)
                        else:
                            sel = list(sc.nlargest(k).index)
                        wt = uni.reindex(sel).dropna()
                        ok = wt.index.isin(px.columns)
                        wt = wt[ok]
                        if len(wt) >= 50:
                            wt = wt / wt.sum()
                            turn = 1.0 if prev_w is None else float(
                                np.abs(wt.values - prev_w.reindex(wt.index).fillna(0.0).values).sum())
                            cost_today = turn * cost
                            w, prev_w = wt, wt
                            last_rebal_i = i
                            n_reb += 1
        rows.append(dict(date=d, r_basket=r_b - cost_today, r_index=r_i,
                         diff=r_b - r_i - cost_today, rebal=int(do), n_hold=0 if w is None else len(w)))
    B = pd.DataFrame(rows).set_index("date")
    B["excess"] = B["r_basket"] - B["r_index"]
    return B, dict(mode=mode, univ=univ, model=model, top=top, rank_col=rank_col,
                   rebalances=n_reb, avg_hold=int(round(np.mean(B["n_hold"]))))


def stats(B: pd.DataFrame) -> dict:
    x = B["excess"].dropna() * 100          # 百分点
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    t = mu / sd * np.sqrt(len(x))
    from scipy.stats import skew, kurtosis, norm
    p_neg = float((x < 0).mean())
    return dict(days=int(len(x)), mean_bp=round(mu * 100, 2), std_bp=round(sd * 100, 2),
                ann_mean=round(mu * ANN, 2), ann_vol=round(sd * np.sqrt(ANN), 2),
                ir=round(mu / sd * np.sqrt(ANN), 2), t=round(t, 2),
                neg_days_pct=round(p_neg * 100, 1),
                min_pct=round(float(x.min()), 2), max_pct=round(float(x.max()), 2),
                skew=round(float(skew(x)), 2), kurt=round(float(kurtosis(x)), 2),
                norm_5pct_theory=round(mu - 1.645 * sd, 2),
                norm_5pct_actual=round(float(x.quantile(0.05)), 2),
                long=perf(B["r_basket"]), bench=perf(B["r_index"]))


VARIANTS = [
    ("M_score50", "M", dict(top=0.50, rank_col="score")),
    ("W_score50", "W", dict(top=0.50, rank_col="score")),
    ("T05_score50", "T", dict(top=0.50, rank_col="score", thr=-0.005)),
    ("T03_score50", "T", dict(top=0.50, rank_col="score", thr=-0.003)),
    ("T10_score50", "T", dict(top=0.50, rank_col="score", thr=-0.010)),
    ("T05cool_score50", "T", dict(top=0.50, rank_col="score", thr=-0.005, cooldown=10)),
    ("M_slope35", "M", dict(top=0.35, rank_col="slope")),
    ("W_slope35", "W", dict(top=0.35, rank_col="slope")),
    ("T05_slope35", "T", dict(top=0.35, rank_col="slope", thr=-0.005)),
]


def main() -> None:
    out = {}
    for univ in ("cq1000", "cq500"):
        for label, mode, kw in VARIANTS:
            B, meta = simulate(univ, "ftasl2", mode, **kw)
            tag = f"{univ}|{label}"
            B.to_csv(O5 / f"rebal_{univ}_{label}.csv", encoding="utf-8-sig")
            s = stats(B)
            out[tag] = dict(meta=meta, **s)
            say(f"[{tag:22s}] 调仓 {meta['rebalances']:3d} 次 | 篮子 {s['long']['cagr']:6.2f}% "
                f"指数 {s['bench']['cagr']:6.2f}% | 日均差异 {s['mean_bp']:+6.2f}bp（σ {s['std_bp']:6.2f}bp）"
                f" 年化 {s['ann_mean']:+6.2f}% IR {s['ir']:+5.2f} t {s['t']:+5.2f}")
    (O5 / "rebal_matrix.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {O5/'rebal_matrix.json'}")


if __name__ == "__main__":
    main()
