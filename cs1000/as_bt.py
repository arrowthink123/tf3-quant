"""中证1000 股指增强回测：微调/零样本 的「斜率选前 30% + 指数权重配平 + IM 对冲 delta=0」。

口径
    决策     每个周频决策日 d 收盘出信号（预测只用 ≤d 的数据）
    选股     当期 1000 只成分里按「预测斜率 slope5」排序，取前 top（默认 30%）
    权重     选中集合内按**指数复刻权重**（流通市值口径 rebal.parquet）归一化
    多头收益 后复权收盘价（含股息再投）close→close，期内权重随价漂移
    对冲     空 IM 主力，delta=0 ⇒ 名义 ≈ 组合市值（整手取整）；PnL 用 roll-adjusted 收益
    成本     换手 × 单边费率（默认 12bp of 换手额；双边约 24bp）
    不含     涨跌停/停牌不可成交、冲击成本建模；不赌基差方向

用法
    python -X utf8 cs1000/as_bt.py
    python -X utf8 cs1000/as_bt.py --start 2026-01-01 --detail
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
DB = BASE / "db" / "tables"

MULT = 200          # IM 合约乘数 200 元/点
N = 1e7             # 组合名义 1000 万
TD = 244


def say(*a):
    print(*a, flush=True)


def load():
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    rebal["date"] = pd.to_datetime(rebal["date"])
    px = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    im = pd.read_parquet(DB / "main_close.parquet")
    im = im[im["prod"] == "IM"].set_index("date").sort_index()
    rep = pd.read_parquet(OUT / "replica_ret.parquet")["rep"]
    return rebal, px, idx, im, rep


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 10:
        return {}
    nav = (1 + r).cumprod()
    tot = float(nav.iloc[-1] - 1)
    yrs = len(r) / TD
    ann = (1 + tot) ** (1 / yrs) - 1 if yrs > 0 else np.nan
    mdd = float((nav / nav.cummax() - 1).min())
    wk = r.resample("W-FRI").sum()
    return dict(total=tot * 100, annual=ann * 100, vol=float(r.std() * np.sqrt(TD)) * 100,
                sharpe=float(r.mean() / r.std() * np.sqrt(TD)) if r.std() > 0 else np.nan,
                mdd=mdd * 100, calmar=(ann * 100) / (abs(mdd) * 100) if mdd < 0 else np.nan,
                win_week=float((wk > 0).mean() * 100), days=len(r))


def run(rebal, px, idx, im, model="ftas", top=0.30, cost=0.0012, lag=0,
        beta_neutral=False, hedge="im", rank_col=None, n_int=True, wmode="idx", N=N,
        horizon=5):
    """horizon: 持有期（交易日）。5 = 原口径（每期换仓）；10/20 = 降低换手（step=2/4 个截面）。"""
    P = pd.read_parquet(OUT / f"as_preds_{model}.parquet")
    P["date"] = pd.to_datetime(P["date"])
    for _h, _c in ((5, "p5"), (10, "p10"), (20, "p20")):
        P[f"slope{_h}"] = P[_c] - P["last"]
    if rank_col is None:
        rank_col = f"slope{horizon}"
    step = max(int(round(horizon / 5)), 1)
    dates = sorted(P["date"].unique())
    reb_dates = np.array(sorted(rebal["date"].unique()))
    days = px.index

    rows, per, prev_w = [], [], None
    for i in range(0, len(dates) - 1, step):
        d = pd.Timestamp(dates[i])
        d_next = pd.Timestamp(dates[min(i + step, len(dates) - 1)])
        prior = reb_dates[reb_dates <= np.datetime64(d)]
        if len(prior) == 0:
            continue
        w_all = rebal[rebal["date"] == prior[-1]].set_index("code")["weight"]
        g = P[P["date"] == d].set_index("code")
        g = g[g.index.isin(w_all.index)]
        if len(g) < 100:
            continue
        k = max(50, int(round(len(g) * top)))
        sel = g.nlargest(k, rank_col).index

        s_day = days[days.searchsorted(d, side="right")] if lag else d
        e_day = days[days.searchsorted(d_next, side="right")] if lag else d_next
        if s_day > days[-1] or e_day > days[-1]:
            continue
        p0 = px.loc[s_day, sel]
        ok = p0.notna() & (p0 > 0)
        sel, p0 = sel[ok], p0[ok]
        if len(sel) < 50:
            continue
        w = pd.Series(1.0 / len(sel), index=sel) if wmode == "eq" else w_all.reindex(sel).dropna()
        w = w / w.sum()

        seg = days[(days >= s_day) & (days <= e_day)]
        vals = (px.loc[seg, w.index].div(p0, axis=1)).mul(w, axis=1).sum(axis=1)
        r_long = vals.pct_change().fillna(0.0)

        turn = np.nan if prev_w is None else float(
            np.abs(w.values - prev_w.reindex(w.index).fillna(0.0).values).sum())
        prev_w = w

        beta = 1.0
        if beta_neutral:
            past = px.loc[:d, w.index].tail(80).pct_change().dropna()
            if len(past) > 40:
                rb = (past * w).sum(axis=1)
                ri = idx["close"].pct_change().reindex(rb.index)
                cv = np.cov(rb.values, ri.values)
                if cv[1, 1] > 0:
                    beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))

        r_h, m, notional = pd.Series(0.0, index=seg), 0.0, 0.0
        if hedge == "im":
            f0 = float(im["price"].loc[:d].iloc[-1])
            target = N * beta / (f0 * MULT)
            m = float(np.round(target)) if n_int else float(target)
            notional = m * MULT * f0              # 实际空头名义（按当日合约价）
            adj = im["adj_close"].reindex(seg).ffill()
            # 2026-12-02 修：期货 P&L = 手数 × 乘数 × 点数变化，分母应固定为期初价，
            # 不能用逐日 pct_change 再求和（20 日持有期在 ±10% 月份会偏 5pp 以上）。
            r_h = -notional * (adj.diff().fillna(0.0) / adj.iloc[0]) / N
        elif hedge == "index":
            c = idx["close"].reindex(seg).ffill()
            r_h = -beta * (c.diff().fillna(0.0) / c.iloc[0])

        r_c = pd.Series(0.0, index=seg)
        if not np.isnan(turn):
            r_c.iloc[1] = turn * cost

        rows.append(pd.DataFrame({"long": r_long, "hedge": r_h, "cost": r_c}))
        per.append(dict(date=d, n_sel=len(w), turnover=turn, beta=beta, contracts=m,
                        hedge_ratio=notional / N, w_top=float(w.max())))

    B = pd.concat(rows)
    B = B[~B.index.duplicated(keep="first")].sort_index()
    B["ls"] = B["long"] + B["hedge"] - B["cost"]
    return B, pd.DataFrame(per).set_index("date")


def nav_of(r):
    nav = (1 + r.fillna(0)).cumprod()
    return nav / nav.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-11-18")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--tag", default="2026")
    ap.add_argument("--horizon", type=int, default=5, choices=[5, 10, 20],
                    help="持有期（交易日）：5=原口径，10/20=降低换手")
    a = ap.parse_args()
    rebal, px, idx, im, rep = load()
    lo, hi = pd.Timestamp(a.start), pd.Timestamp(a.end)

    tag0 = f"slope{a.horizon}"
    variants = [
        (f"主口径 {tag0}·前30%·IM对冲·12bp", dict()),
        ("成本 6bp", dict(cost=0.0006)),
        ("成本 24bp", dict(cost=0.0024)),
        ("T+1 成交", dict(lag=1)),
        ("β中性（非 delta=0）", dict(beta_neutral=True)),
        ("空指数（无基差）", dict(hedge="index")),
        ("不做空（纯多头篮子）", dict(hedge="none")),
        ("等权选前30%（不用指数权重）", dict(wmode="eq")),
        ("按 score 排序（斜率/σ）", dict(rank_col="score")),
        ("选前 20%", dict(top=0.20)),
        ("选前 50%", dict(top=0.50)),
    ]

    navs, summ = {}, []
    for name, kw in variants:
        for model in ("base", "ftas"):
            B, per = run(rebal, px, idx, im, model=model, horizon=a.horizon, **kw)
            Bw = B.loc[(B.index >= lo) & (B.index <= hi)]
            if len(Bw) < 30:
                continue
            navs[(name, model)] = nav_of(Bw["ls"])
            if name == variants[0][0]:
                Bw.to_parquet(OUT / f"as_bt_daily_{a.tag}_{model}.parquet")
            m = metrics(Bw["ls"])
            au = per.loc[(per.index >= lo) & (per.index <= hi)]
            # 与同期「复刻指数」逐日对齐后的多头 α
            rq = rep.reindex(Bw.index).fillna(0.0)
            nl = nav_of(Bw["long"]).iloc[-1] - 1
            nrep = nav_of(rq).iloc[-1] - 1
            alpha = float(nl - nrep) * 100
            nh = nav_of(Bw["hedge"]).iloc[-1] - 1
            summ.append(dict(variant=name, model=model,
                             long_excess=alpha,
                             long_total=nl * 100,
                             replica_total=nrep * 100,
                             hedge_pnl=nh * 100,
                             cost=Bw["cost"].sum() * 100,
                             ar_long=Bw["long"].sum() * 100,
                             ar_hedge=Bw["hedge"].sum() * 100,
                             ar_total=Bw["ls"].sum() * 100,
                             n_sel=au["n_sel"].mean(), turnover=au["turnover"].mean(),
                             hedge_ratio=au["hedge_ratio"].mean(), contracts=au["contracts"].mean(),
                             periods=len(au), **m))

    # 与 horizon 无关的对冲口径：固定手数、不做重置（避免「每期重设 notional」的路径差）
    imw = im.loc[(im.index >= lo) & (im.index <= hi), "adj_close"]
    hedge_fixed = float(-(imw.iloc[-1] / imw.iloc[0] - 1) * 100) if len(imw) > 2 else np.nan
    S0 = pd.DataFrame(summ)
    sel = S0["model"].isin(["base", "ftas"])
    S0.loc[sel, "hedge_fixed"] = hedge_fixed
    S0.loc[sel, "total_fixed"] = S0.loc[sel, "long_total"] - S0.loc[sel, "cost"] + hedge_fixed
    yrs = max((hi - lo).days / 365.25, 1e-6)
    S0.loc[sel, "annual_fixed"] = S0.loc[sel, "total_fixed"] / (yrs * 100) * 100
    summ = S0.to_dict("records")
    say(f"[hedge] 固定手数不重置口径：空 IM {hedge_fixed:+.2f}%（窗口 {lo.date()}~{hi.date()}）")

    # 基准（与策略同一天序列）
    base_idx = {("000852 价格指数", "bench"): idx["close"],
                ("H00852 全收益指数", "bench"): idx["close_tr"],
                ("复刻指数(全1000只,含股息)", "bench"): None}
    any_k = list(navs)[0]
    for (nm, tag), s in base_idx.items():
        if s is None:
            r = rep.copy()
        else:
            r = s.reindex(px.index).ffill().pct_change()
        r = r.loc[(r.index >= lo) & (r.index <= hi)].fillna(0.0)
        navs[(nm, tag)] = nav_of(r)
        summ.append(dict(variant=nm, model=tag, long_excess=np.nan, long_total=np.nan,
                         replica_total=np.nan, hedge_pnl=np.nan, cost=np.nan,
                         ar_long=np.nan, ar_hedge=np.nan, ar_total=np.nan, n_sel=np.nan, turnover=np.nan,
                         hedge_ratio=np.nan, contracts=np.nan, periods=len(r), **metrics(r)))
    # 选股纯 α：多头 − 复刻指数（两边都是几何）
    navs[("选股纯α（多头−复刻指数）", "bench")] = None

    S = pd.DataFrame(summ)
    S.to_csv(OUT / f"as_bt_summary_{a.tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in navs.items() if v is not None}).to_parquet(
        OUT / f"as_bt_nav_{a.tag}.parquet")
    (OUT / f"as_bt_meta_{a.tag}.json").write_text(json.dumps(
        dict(window=[str(lo.date()), str(hi.date())], N=N, mult=MULT), ensure_ascii=False),
        encoding="utf-8")

    say("")
    say(f"=== 净值（几何累计 %）　窗口 {a.start} ~ {a.end}　horizon={a.horizon} ===")
    show = S[["variant", "model", "total", "annual", "vol", "sharpe", "mdd", "calmar", "win_week"]]
    say(show.round(2).to_string(index=False))
    say("")
    sub = S[S["model"].isin(["base", "ftas"])]
    say("=== 分项 ===")
    say(sub[["variant", "model", "replica_total", "long_total", "long_excess", "hedge_pnl",
             "cost", "turnover", "hedge_ratio", "periods"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
