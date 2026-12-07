"""选股引擎 + 信号/组合搜索（2026-12-06）。

一次回测：给定「每日打分表」（date, code, signal）与配置，逐日事件驱动地模拟
「池内取前 N% → 权重 → 月度/触发调仓 → 与指数比」。

配置维度
    rebal   M（月末）/ T（触发：单日跑输 ≥thr 就调，默认 −0.5%）
    top     0.10 / 0.20 / 0.35 / 0.50
    wmode   mcap（池内市值权重）/ equal（等权）/ score（按分数加权）
    buffer  0.0（不设缓冲带）/ 0.8（老票留在前 80% 分位就不卖）
    cost    单边 0.0012
产出
    daily DataFrame：r_basket / r_index / excess / rebal
"""
from __future__ import annotations

import numpy as np
import pandas as pd


_CACHE = {}


def _prep(px, idxs):
    key = (id(px), id(idxs))
    if key in _CACHE:
        return _CACHE[key]
    ret = px.pct_change(fill_method=None)
    R = ret.to_numpy(dtype=np.float64, copy=False)
    col = {c: i for i, c in enumerate(px.columns)}
    day = {d: i for i, d in enumerate(px.index)}
    idx_ret = idxs.pct_change().reindex(px.index).fillna(0.0).to_numpy()
    out = (R, col, day, idx_ret, px.index)
    _CACHE.clear()
    _CACHE[key] = out
    return out


def simulate_scores(scores: pd.DataFrame, px: pd.DataFrame, idxs: pd.Series,
                    uni: pd.DataFrame, mode="M", top=0.35, wmode="mcap",
                    buffer=0.80, cost=0.0012, thr=-0.005, cooldown=0,
                    max_triggers_per_month=99) -> pd.DataFrame:
    """scores: date/code/signal；uni: date/code/weight（月度）。"""
    R, COL, DAY, IRET, ALLD = _prep(px, idxs)
    idx_ret = idxs.pct_change()
    by_date = {d: g.set_index("code")["signal"] for d, g in scores.groupby("date")}
    pdays = np.array(sorted(by_date))
    uni_d = np.array(sorted(uni["date"].unique()))
    U_by = {d: g.set_index("code")["weight"] for d, g in uni.groupby("date")}

    days = ALLD[(ALLD >= min(pdays)) & (ALLD <= ALLD.max())]
    dpos = [DAY[d] for d in days]
    w, prev_w = None, None
    rows, last_i, n_reb = [], -10 ** 6, 0
    trig_month, cur_month = 0, None

    wv, wi = None, None
    for i, d in enumerate(days[:-1]):
        if wv is not None:
            v = R[dpos[i], wi]
            r_b = float(np.nansum(np.where(np.isnan(v), 0.0, v) * wv))
        else:
            r_b = 0.0
        r_i = float(IRET[dpos[i]])
        diff = r_b - r_i

        m = (d.year, d.month)
        if m != cur_month:
            cur_month, trig_month = m, 0

        do = False
        if w is None:
            do = True
        elif mode == "M":
            do = pd.Period(days[i + 1], "M") != pd.Period(d, "M")
        elif mode == "W":
            do = (i - last_i) >= 5
        elif mode == "T":
            do = (diff <= thr) and (i - last_i) >= cooldown and trig_month < max_triggers_per_month

        c = 0.0
        if do:
            src = pdays[pdays <= np.datetime64(d)]
            prior = uni_d[uni_d <= np.datetime64(d)]
            if len(src) and len(prior):
                sc = by_date[src[-1]]
                uw = U_by[prior[-1]]
                sc = sc[sc.index.isin(uw.index)]
                if len(sc) >= 50:
                    k = max(50, int(round(len(sc) * top)))
                    pct = sc.rank(pct=True)
                    if prev_w is not None and buffer > 0:
                        keep = [x for x in prev_w.index if x in pct.index and pct[x] >= 1 - buffer]
                        room = k - len(keep)
                        add = sc.drop(index=[x for x in keep if x in sc.index], errors="ignore") \
                                .nlargest(max(room, 0)).index
                        sel = list(keep) + list(add)
                    else:
                        sel = list(sc.nlargest(k).index)
                    base_w = uw.reindex(sel).dropna()
                    if len(base_w) >= 50:
                        if wmode == "equal":
                            wt = pd.Series(1.0, index=base_w.index)
                        elif wmode == "score":
                            s2 = sc.reindex(base_w.index).clip(lower=sc.quantile(0.01))
                            s2 = s2 - s2.min() + 1e-9
                            wt = s2 / s2.sum()
                        else:
                            wt = base_w
                        wt = wt / wt.sum()
                        turn = 1.0 if prev_w is None else float(
                            np.abs(wt.values - prev_w.reindex(wt.index).fillna(0.0).values).sum())
                        c = turn * cost
                        w, prev_w, last_i, n_reb = wt, wt, i, n_reb + 1
                        wi = np.array([COL[c] for c in wt.index])
                        wv = wt.to_numpy()
                        if mode == "T":
                            trig_month += 1
        rows.append((d, r_b - c, r_i, r_b - r_i - c, int(do), 0 if w is None else len(w)))

    B = pd.DataFrame(rows, columns=["date", "r_basket", "r_index", "excess", "rebal", "n_hold"]).set_index("date")
    B.attrs["rebalances"] = n_reb
    return B


def perf(r: pd.Series, ann=244) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ann
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ann))
    return dict(cagr=cagr * 100, mdd=mdd * 100, vol=vol * 100,
                calmar=cagr * 100 / abs(mdd * 100) if mdd < 0 else np.nan)


def excess_stats(B: pd.DataFrame, ann=244) -> dict:
    x = B["excess"].dropna() * 100
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    return dict(mean_bp=mu * 100, std_bp=sd * 100, ann=mu * ann, ir=mu / sd * np.sqrt(ann),
                t=mu / sd * np.sqrt(len(x)), neg=float((x < 0).mean() * 100),
                rebalances=int(B.attrs.get("rebalances", 0)),
                long=perf(B["r_basket"], ann), bench=perf(B["r_index"], ann))
