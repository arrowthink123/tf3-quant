"""实验 D：把 B2（IV 期限结构斜率）做成可交易的日历价差中性策略。

两层测试：
  D1 信号层 —— 以「波动率点」计的 P&L（不含路径细节），对照 3 个基准：
       carry（永远做空陡峭端）、z-score 均值回复、TimesFM 预测。
  D2 交易层 —— 真·ATM 日历价差：vega 中性、每日 delta 对冲（IF 期货）、
       按当日观测 ATM IV 做 BSM 重定价，双边 tick + 手续费 + 对冲冲击成本。

两个持有期（腿的选择都是「因果」的，只用到当天已知的到期日）：
  W（周度）  近月 dte ≥ 12 最近的一档 / 次月 距近月 ≥ 20 天，H=5
  M（月度）  近月 dte ≥ 22 最近的一档 / 次月 距近月 ≥ 20 天，H=20
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

CTX = 480
TEST_START = "2022-04-01"
COST_VOLPT = 0.40        # 信号层：一次往返换手成本（波动率点）
OPT_TICK = 0.2           # IO 最小变动价位（指数点）
COMM_PER_LOT = 15.0      # IO 单边手续费（元/张）
FUT_COST_BP = 0.3        # IF 对冲成本（bp）
MARGIN_RATE = 0.15       # 期权保证金率（占名义）
MULT = 100               # IO 合约乘数
PO = ["iv_n", "iv_f", "rv20", "abs_ret", "vrp", "skew"]


# ------------------------------------------------------------------ 数据
def build(min_near_dte, min_gap=20):
    ivp = L.load_iv_panel().dropna(subset=["iv_atm"]).copy()   # 清洗后
    ivp = ivp.sort_values(["date", "dte"]).reset_index(drop=True)

    # 每天每档到期的 ATM IV / dte（按到期日索引，回测期间可以直接查同一张合约）
    piv_iv = ivp.pivot_table(index="date", columns="expiry", values="iv_atm", aggfunc="first")
    piv_dte = ivp.pivot_table(index="date", columns="expiry", values="dte", aggfunc="first")
    expiries = list(piv_iv.columns)

    recs = []
    for dt in piv_iv.index:
        d = piv_dte.loc[dt].to_numpy(float)
        ok = np.where(np.isfinite(d) & (d >= min_near_dte))[0]
        if len(ok) < 2:
            continue
        j = ok[0]
        far = [k for k in ok[1:] if d[k] >= d[j] + min_gap]
        if not far:
            continue
        k = far[0]
        recs.append(dict(date=dt, exp_n=expiries[j], exp_f=expiries[k],
                         dte_n=d[j], dte_f=d[k]))
    legs = pd.DataFrame(recs)

    S = ivp.groupby("date")["S"].first()
    sk = ivp.groupby("date").agg(skew=("skew25", "mean"), curv=("curv", "mean"))
    idx = pd.read_parquet(os.path.join(L.GQ, "index_300_daily.parquet"))
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.sort_values("date").reset_index(drop=True)
    r = idx["close"].pct_change()
    idx["rv20"] = np.sqrt((r ** 2).rolling(20).mean()) * np.sqrt(252) * 100
    idx["abs_ret"] = r.abs() * 100

    ivmap = ivp.set_index(["date", "expiry"])["iv_atm"]
    legs["iv_n"] = [ivmap.get((d, e), np.nan) * 100 for d, e in zip(legs.date, legs.exp_n)]
    legs["iv_f"] = [ivmap.get((d, e), np.nan) * 100 for d, e in zip(legs.date, legs.exp_f)]
    df = (legs.set_index("date").join(S).join(sk)
            .join(idx.set_index("date")[["close", "rv20", "abs_ret"]]))
    df["slope"] = df.iv_f - df.iv_n
    df["vrp"] = df.iv_n - df.rv20
    df = df.dropna(subset=["S", "slope", "rv20", "iv_n", "iv_f"]).reset_index()
    return df, ivmap


# ------------------------------------------------------------------ 信号层
def signal_layer(tag, df, origins, hold, fc, ivmap):
    Y = df.slope.to_numpy(np.float64)
    fwd = []
    for i in origins:
        j = min(i + hold, len(df) - 1)
        d0 = pd.Timestamp(df.date.iloc[i])
        en, ef = df.exp_n.iloc[i], df.exp_f.iloc[i]
        a = ivmap.get((d0, en), np.nan) * 100
        b = ivmap.get((d0, ef), np.nan) * 100
        s_now = b - a if np.isfinite(a) and np.isfinite(b) else Y[i]
        d1 = pd.Timestamp(df.date.iloc[j])
        a2 = ivmap.get((d1, en), np.nan) * 100
        b2 = ivmap.get((d1, ef), np.nan) * 100
        s_fut = b2 - a2 if np.isfinite(a2) and np.isfinite(b2) else Y[j]
        fwd.append(s_fut - s_now)
    fwd = np.array(fwd)
    now = np.array([Y[i] for i in origins])
    y = pd.Series(Y)
    dstd = y.diff().rolling(60).std().to_numpy()[origins]
    sigs = {
        "carry: always short steep end": np.full(len(origins), -1.0),
        "z-score mean reversion": np.clip(-(now - y.rolling(60).mean().to_numpy()[origins]) / dstd, -1, 1),
        "TimesFM forecast change": np.clip((fc - now) / np.nanstd(np.diff(Y)) / np.sqrt(hold), -1, 1),
    }
    rows, curves = [], []
    for nm, pos in sigs.items():
        pnl = pos * fwd - np.abs(pos) * COST_VOLPT
        rows.append(dict(case=tag, signal=nm, n=len(pos), avg_pos=float(np.nanmean(np.abs(pos))),
                         avg_trade=float(np.nanmean(pnl)), total=float(np.nansum(pnl)),
                         t=float(np.nanmean(pnl) / (np.nanstd(pnl) / np.sqrt(len(pnl)))),
                         hit=float(np.nanmean((pos * fwd) > 0) * 100),
                         sharpe=float(np.nanmean(pnl) / np.nanstd(pnl) * np.sqrt(250 / hold))))
        curves.append(pd.DataFrame(dict(case=tag, signal=nm,
                                        date=[df.date.iloc[i + hold] for i in origins],
                                        cum=np.cumsum(pnl))))
    return rows, curves


# ------------------------------------------------------------------ BSM
def _ncdf(x):
    from math import erf
    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, float) / np.sqrt(2.0)))


def bsm_straddle(S, K, T, iv):
    S, K, T, iv = (np.asarray(v, float) for v in (S, K, T, iv))
    T = np.maximum(T, 1e-4)
    v = np.maximum(iv, 1e-4) * np.sqrt(T)
    d1 = np.log(S / K) / v + v / 2
    d2 = d1 - v
    call = S * _ncdf(d1) - K * _ncdf(d2)
    put = K * _ncdf(-d2) - S * _ncdf(-d1)
    delta = 2 * _ncdf(d1) - 1.0
    vega = 2 * S * np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi) * np.sqrt(T) / 100.0
    return call + put, delta, vega


# ------------------------------------------------------------------ 交易层
def trade_layer(tag, df, origins, hold, pos, ivmap, verbose=True):
    S = df.S.to_numpy(float)
    dates = df.date.to_numpy()
    rows = []
    for k, i in enumerate(origins):
        dirn = 1.0 if pos[k] > 1e-9 else (-1.0 if pos[k] < -1e-9 else 0.0)
        if dirn == 0:
            continue
        en, ef = df.exp_n.iloc[i], df.exp_f.iloc[i]
        S0, K = S[i], S[i]
        T1, T2 = df.dte_n.iloc[i] / 252.0, df.dte_f.iloc[i] / 252.0
        ivn0, ivf0 = df.iv_n.iloc[i] / 100, df.iv_f.iloc[i] / 100
        px1, dlt1, v1 = bsm_straddle(S0, K, T1, ivn0)
        px2, dlt2, v2 = bsm_straddle(S0, K, T2, ivf0)
        if not (np.isfinite(v1) and np.isfinite(v2) and v1 > 1e-6 and v2 > 1e-6):
            continue
        q2 = dirn * 1.0                  # far 腿 1 张
        q1 = -dirn * (v2 / v1)           # near 腿按 vega 配平 -> 组合 vega ≈ 0
        opt_cost = (abs(q1) + abs(q2)) * (OPT_TICK * MULT * 2 + COMM_PER_LOT * 2)
        cap = MARGIN_RATE * S0 * MULT * (abs(q1) + abs(q2))
        pnl, hedge, hcost = 0.0, -(q1 * dlt1 + q2 * dlt2) * MULT, 0.0
        vig1, vig2 = q1 * v1, q2 * v2          # 以指数点计的 vega 暴露（每 1 波动率点）
        pnl_vega = 0.0
        hedge_pnl = 0.0
        p1, p2 = px1, px2
        ivn_prev, ivf_prev = df.iv_n.iloc[i], df.iv_f.iloc[i]
        for d in range(1, hold + 1):
            j = min(i + d, len(df) - 1)
            dt = pd.Timestamp(dates[j])
            ivn = ivmap.get((dt, en), np.nan) * 100
            ivf = ivmap.get((dt, ef), np.nan) * 100
            if not np.isfinite(ivn) or not np.isfinite(ivf):
                ivn = (ivn if np.isfinite(ivn) else df.iv_n.iloc[j])
                ivf = (ivf if np.isfinite(ivf) else df.iv_f.iloc[j])
            i1 = max(df.dte_n.iloc[i] - d, 0.5) / 252.0
            i2 = max(df.dte_f.iloc[i] - d, 0.5) / 252.0
            n1, nd1, _ = bsm_straddle(S[j], K, i1, ivn / 100)
            n2, nd2, _ = bsm_straddle(S[j], K, i2, ivf / 100)
            pnl += (q1 * (n1 - p1) + q2 * (n2 - p2)) * MULT
            hp = hedge * (S[j] - S[j - 1])
            pnl += hp
            hedge_pnl += hp
            pnl_vega += (vig1 * (ivn - ivn_prev) + vig2 * (ivf - ivf_prev)) * MULT
            ivn_prev, ivf_prev = ivn, ivf
            new_hedge = -(q1 * nd1 + q2 * nd2) * MULT
            hcost += abs(new_hedge - hedge) * S[j] * FUT_COST_BP * 1e-4
            hedge, p1, p2 = new_hedge, n1, n2
        pnl -= opt_cost + hcost
        rows.append(dict(case=tag, date=pd.Timestamp(dates[i]), dirn=dirn,
                         slope=df.slope.iloc[i], pnl=pnl, cap=cap, roc=pnl / cap * 100,
                         cost=cost_pct(opt_cost + hcost, cap),
                         pnl_vega=pnl_vega, pnl_resid=pnl - pnl_vega,
                         pnl_hedge=hedge_pnl, d_slope=df.slope.iloc[min(i + hold, len(df) - 1)] - df.slope.iloc[i]))
    R = pd.DataFrame(rows)
    if verbose and len(R):
        L.say(f"  [{tag}] trades {len(R)}  avg ROC {R.roc.mean():+.3f}%  "
              f"win {(R.roc > 0).mean() * 100:.0f}%  total {R.roc.sum():+.1f}%  "
              f"cost {R.cost.mean():.2f}%/trade")
    return R


def cost_pct(c, cap):
    return c / cap * 100 if cap > 0 else np.nan


def main():
    L.say("=" * 100)
    L.say("EXPERIMENT D — IV term-structure slope → calendar-spread neutral strategy")
    L.say("=" * 100)
    cases = [("W h=5", 5, 12), ("M h=20", 20, 22)]
    sig_rows, trade_all, curves = [], [], []
    for tag, hold, min_near in cases:
        df, ivmap = build(min_near)
        n = len(df)
        i_start = max(int(df.index[df.date >= pd.Timestamp(TEST_START)][0]), CTX + 25)
        origins = list(range(i_start, n - hold, hold))
        L.say(f"\n[{tag}] bars {n}  legs near dte {df.dte_n.min():.0f}~{df.dte_n.max():.0f} / "
              f"far {df.dte_f.min():.0f}~{df.dte_f.max():.0f}  slope sd {df.slope.std():.2f} vol pts")
        L.say(f"  origins {len(origins)}  {df.date.iloc[origins[0]].date()} -> "
              f"{df.date.iloc[origins[-1]].date()}")

        Y = df.slope.to_numpy(float)
        cpath = os.path.join(L.OUT, f"expD_fc_{hold}.csv")
        if os.path.exists(cpath):
            fc = pd.read_csv(cpath)["fc"].to_numpy(float)
            L.say(f"  forecast loaded from cache ({len(fc)})")
        else:
            model = L.get_model()
            t0 = time.time()
            preds, _l, _h = L.predict(model, L.build_ctx(Y, origins, CTX),
                                      L.build_cov(df[PO].to_numpy(np.float32), origins, CTX),
                                      None, hold)
            fc = np.array([np.asarray(p, float)[:hold].mean() for p in preds])
            pd.DataFrame(dict(date=[df.date.iloc[i] for i in origins], fc=fc)).to_csv(
                cpath, index=False, encoding="utf-8")
            L.say(f"  forecast {time.time() - t0:.0f}s")

        srows, scur = signal_layer(tag, df, origins, hold, fc, ivmap)
        sig_rows.extend(srows)
        curves.extend(scur)
        y = pd.Series(Y)
        pos_ts = np.clip((fc - Y[origins]) / np.nanstd(np.diff(Y)) / np.sqrt(hold), -1, 1)
        pos_z = np.clip(-(Y[origins] - y.rolling(60).mean().to_numpy()[origins])
                        / y.diff().rolling(60).std().to_numpy()[origins], -1, 1)
        for nm, pos in [("TimesFM", pos_ts), ("TimesFM reversed", -pos_ts),
                        ("z-score mean rev", pos_z)]:
            T = trade_layer(tag, df, origins, hold, pos, ivmap, verbose=False)
            T["signal"] = nm
            T["case"] = f"{tag} | {nm}"
            trade_all.append(T)

    S = pd.DataFrame(sig_rows)
    S.to_csv(os.path.join(L.OUT, "expD_signal.csv"), index=False, encoding="utf-8")
    L.say("")
    L.say("=" * 100)
    L.say("D1 信号层：以波动率点计的 P&L（已扣 0.4 波动率点/次往返成本）")
    L.say(f"{'case':<10}{'signal':<34}{'avgP&L':>9}{'total':>9}{'t':>7}{'hit%':>7}{'Sharpe':>8}")
    for _, r in S.iterrows():
        L.say(f"{r['case']:<10}{r['signal']:<34}{r.avg_trade:>+9.2f}{r.total:>+9.1f}"
              f"{r.t:>+7.2f}{r.hit:>7.0f}{r.sharpe:>+8.2f}")

    T = pd.concat(trade_all, ignore_index=True)
    T.to_csv(os.path.join(L.OUT, "expD_trades.csv"), index=False, encoding="utf-8")
    L.say("")
    L.say("D2 交易层：vega 中性 + 每日 delta 对冲的 ATM 日历价差（含全部成本）")
    L.say(f"{'case':<10}{'trades':>7}{'avg ROC':>10}{'win%':>7}{'total ROC':>11}"
          f"{'Sharpe':>8}{'MDD%':>8}{'cost/trade':>11}")
    L.say(f"{'case | signal':<32}{'trades':>7}{'avg ROC':>10}{'win%':>7}{'total':>9}"
          f"{'Sharpe':>8}{'MDD%':>8}{'vega/unit':>11}{'resid/unit':>12}{'avgPos':>8}")
    for tag in T.case.unique():
        g = T[T.case == tag].sort_values("date")
        hold = 5 if "h=5" in tag else 20
        eq = np.r_[0, np.cumsum(g.roc.to_numpy() / 100)]
        mdd = float(np.min(eq - np.maximum.accumulate(eq)) * 100)
        ap = g.dirn.abs().mean()
        L.say(f"{tag:<32}{len(g):>7}{g.roc.mean():>+9.3f}%{(g.roc > 0).mean() * 100:>6.0f}%"
              f"{g.roc.sum():>+8.1f}%{g.roc.mean() / g.roc.std() * np.sqrt(250 / hold):>+8.2f}"
              f"{mdd:>7.1f}{g.pnl_vega.sum() / g.cap.mean() * 100 / ap:>+10.1f}%"
              f"{g.pnl_resid.sum() / g.cap.mean() * 100 / ap:>+11.1f}%{ap:>8.2f}")
    L.say("")
    L.say("盈亏平衡成本（毛收益 = 0 时的往返成本，波动率点）")
    for _, r in S[S.signal.str.startswith("TimesFM")].iterrows():
        L.say(f"  {r['case']:<22} 毛收益 {r.avg_trade + COST_VOLPT:+.2f} 波动率点/次 "
              f"-> 往返成本超过 ~{r.avg_trade + COST_VOLPT:.2f} 点就亏（当前假设 {COST_VOLPT:.2f}）")
    C = pd.concat(curves, ignore_index=True)
    C.to_csv(os.path.join(L.OUT, "expD_curves.csv"), index=False, encoding="utf-8")
    L.say("")
    L.say("saved -> outputs/expD_signal.csv / expD_trades.csv / expD_curves.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
