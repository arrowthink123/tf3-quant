"""P0：把「买跨式」这条腿做实 —— 用 options_daily 全历史逐日盯市（2026-12-05）。

为什么重做
    现在的 `portfolio/out/vol_long_trades.parquet` 只有 **53 笔**交易（2019-05~2026-09），
    却要放 10% 权重。样本太薄，Calmar 0.35 不可信。
    `db/tables/options_daily.parquet` 有 **13.2 M 行 / 51 个产品 / 2017-04~2026-11**，
    带 iv / delta / F / settle —— 足够做「每个产品-日都能开一笔」的逐日盯市回测。

规则（可复现、无未来信息）
    开仓：DTE 20~45 的最近月；ATM（行权价最接近 F）的 call + put
    过滤：入口 IV_atm < ratio × RV20（默认 0.9；对照组 ratio=∞ 即「不看贵贱，每周都买」）
    平仓：DTE ≤ 7 强制平；或浮盈 ≥ take（默认 1.5× 权利金）；或浮亏 ≤ stop（默认 0.5×）
    一个产品同时只持 1 笔
    成本：单边 0.3% 权利金（合计 1.2%/笔，含买卖四次）
    收益：以「权利金支出」为本金，逐日盯市 → 得到日频收益序列

输出
    portfolio/out/vol_long_full_trades.parquet     逐笔
    portfolio/out/vol_long_full_daily.parquet      日频（多空仓平均口径）
    portfolio/out/vol_long_full_stats.json
用法
    python -X utf8 -m portfolio.vol_long_full
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
ANN = 252
COST_SIDE = 0.003          # 单边 0.3% 权利金


def say(*a):
    print(*a, flush=True)


def rv_panel() -> pd.DataFrame:
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    P = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last").sort_index()
    r = np.log(P.where(P > 0)).diff()
    return r.rolling(20, min_periods=15).std() * np.sqrt(ANN)


def load_options() -> pd.DataFrame:
    d = pd.read_parquet(BASE / "db/tables/options_daily.parquet",
                        columns=["date", "prod", "yyyymm", "expiry_date", "dte", "cp",
                                 "strike", "F", "close", "settle", "iv", "mult"])
    d["prod"] = d["prod"].astype(str).str.upper()
    d["px"] = d["close"].where(d["close"] > 0, d["settle"])
    d = d[(d["px"] > 0) & (d["dte"] >= 5) & (d["dte"] <= 60)]
    d["contract"] = (d["prod"] + "_" + d["yyyymm"].astype(str) + "_"
                     + d["cp"] + "_" + d["strike"].astype(str))
    return d


def run_one(d: pd.DataFrame, prod: str, rv_prod: pd.Series, ratio=0.9,
            dte_lo=20, dte_hi=45, take=1.5, stop=0.5, dte_exit=7) -> pd.DataFrame:
    g = d[d["prod"] == prod]
    if g.empty:
        return pd.DataFrame()
    val = g.pivot_table(index="date", columns="contract", values="px", aggfunc="last").sort_index()
    dates = val.index
    meta = (g.drop_duplicates("contract")
             .set_index("contract")[["yyyymm", "expiry_date", "cp", "strike", "iv", "F"]])
    trades = []
    busy_until = None
    for dt in dates:
        if busy_until is not None and dt <= busy_until:
            continue
        row = g[(g["date"] == dt) & (g["dte"] >= dte_lo) & (g["dte"] <= dte_hi)]
        if row.empty:
            continue
        # 取最近月（DTE 最小且 ≥ dte_lo）
        yymm = row.sort_values("dte")["yyyymm"].iloc[0]
        r2 = row[row["yyyymm"] == yymm]
        C = r2[r2["cp"] == "C"].set_index("strike")
        P = r2[r2["cp"] == "P"].set_index("strike")
        ks = C.index.intersection(P.index)
        if len(ks) < 2:
            continue
        F = float(r2["F"].iloc[0])
        k = min(ks, key=lambda s: abs(s - F))
        c_id, p_id = C.loc[k, "contract"], P.loc[k, "contract"]
        if c_id not in val.columns or p_id not in val.columns:
            continue
        prem = float(C.loc[k, "px"] + P.loc[k, "px"])
        if not np.isfinite(prem) or prem <= 0:
            continue
        iv = float(np.nanmean([C.loc[k, "iv"], P.loc[k, "iv"]]))
        rv = float(rv_prod.get(dt, np.nan))
        if np.isfinite(ratio) and np.isfinite(rv) and np.isfinite(iv):
            if iv >= ratio * rv:
                continue
        # 持有路径
        path = (val[c_id] + val[p_id]).loc[dt:]
        dte_path = g[g["date"].isin(path.index)].groupby("date")["dte"].min().reindex(path.index).ffill()
        cost_prem = prem * (1 + COST_SIDE)
        exit_dt, exit_val, why = None, None, ""
        track = []
        for t, v in path.items():
            if np.isfinite(v):
                track.append((t, float(v) * (1 - COST_SIDE) / cost_prem - 1.0))
            if not np.isfinite(v):
                continue
            v_net = v * (1 - COST_SIDE)
            if v_net >= take * cost_prem:
                exit_dt, exit_val, why = t, v_net, "take"
                break
            if v_net <= stop * cost_prem:
                exit_dt, exit_val, why = t, v_net, "stop"
                break
            if pd.notna(dte_path.get(t, np.nan)) and dte_path.get(t) <= dte_exit:
                exit_dt, exit_val, why = t, v_net, "dte"
                break
        if exit_dt is None:
            # 数据末端：用最后有效价
            vv = path.dropna()
            if vv.empty:
                continue
            exit_dt, exit_val, why = vv.index[-1], float(vv.iloc[-1]) * (1 - COST_SIDE), "end"
        ret = exit_val / cost_prem - 1
        days = int(np.searchsorted(dates, exit_dt) - np.searchsorted(dates, dt))
        busy_until = exit_dt
        keep = [(t, x) for t, x in track if t <= exit_dt]
        if not keep:
            keep = [(dt, 0.0)]
        trades.append(dict(prod=prod, entry=dt, exit=exit_dt, strike=k, iv=iv, rv=rv,
                           iv_rv=iv / rv if np.isfinite(rv) and rv > 0 else np.nan,
                           prem=prem, cost_prem=cost_prem, exit_val=exit_val, ret=ret,
                           days=days, why=why, F=F, path=keep))
    return pd.DataFrame(trades)


def daily_pnl(tr: pd.DataFrame, all_dates: pd.DatetimeIndex, size: float = 0.002) -> pd.Series:
    """固定风险预算口径：每一笔的「权利金支出」= size × 资金（默认 0.2%），
    当日 P&L = size × Σ 在仓交易的盯市变动（以权利金归一）。不按权利金复利。"""
    pnl = pd.Series(0.0, index=all_dates)
    for _, r in tr.iterrows():
        pts = [(pd.Timestamp(t), x) for t, x in r["path"]]
        if len(pts) < 2:
            continue
        for (t0, x0), (t1, x1) in zip(pts[:-1], pts[1:]):
            if t1 in pnl.index:
                pnl.loc[t1] += size * (x1 - x0)
        if pts[0][0] in pnl.index and pts[0][1] != 0:
            pnl.loc[pts[0][0]] += size * pts[0][1]      # 建仓当日的浮盈（相对 0）
    return pnl


def scale_to_vol(r: pd.Series, target=0.10, win=252, minp=120) -> pd.Series:
    vol = r.rolling(win, min_periods=minp).std() * np.sqrt(ANN)
    k = (target / vol).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(1e-4, 1e4)
    return r * k


def perf(r) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 30:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(cagr=cagr * 100, vol=r.std() * np.sqrt(ANN) * 100, mdd=mdd * 100,
                calmar=cagr * 100 / abs(mdd * 100) if mdd < 0 else np.nan,
                sharpe=cagr / (r.std() * np.sqrt(ANN)) if r.std() > 0 else np.nan, days=len(r))


def main() -> None:
    rv = rv_panel()
    d = load_options()
    say(f"[data] 期权 {len(d):,} 行 / {d['prod'].nunique()} 产品 / {d.index.size}")

    prods = sorted(d["prod"].unique())
    out, daily_all = {}, {}
    GRID = [(0.85, 1.5, 0.5, "iv085"), (0.90, 1.5, 0.5, "iv09"),
            (0.95, 1.5, 0.5, "iv095"), (1.00, 1.5, 0.5, "iv100"),
            (np.inf, 1.5, 0.5, "always"), (0.90, 3.0, 0.7, "iv09_wide"),
            (0.90, 2.0, 0.4, "iv09_tight")]
    for ratio, take, stop, tag in GRID:
        trs = []
        for p in prods:
            rvp = rv[p] if p in rv.columns else pd.Series(dtype=float)
            t = run_one(d, p, rvp, ratio=ratio, take=take, stop=stop)
            if len(t):
                trs.append(t)
        T = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
        if T.empty:
            say(f"[{tag}] 没有交易")
            continue
        T.drop(columns=["path"]).to_parquet(OUT / f"vol_long_full_trades_{tag}.parquet")
        alld = pd.DatetimeIndex(sorted(d["date"].unique()))
        raw = daily_pnl(T, alld, size=0.002)
        eq = 1 + raw.cumsum()
        out[tag] = dict(trades=int(len(T)), win=round(float((T.ret > 0).mean() * 100), 1),
                        eq_end=round(float(eq.iloc[-1]), 3),
                        avg_ret=round(float(T.ret.mean() * 100), 2),
                        med_days=float(T.days.median()),
                        per_year=round(len(T) / ((T.entry.max() - T.entry.min()).days / 365), 1),
                        raw=perf(raw),
                        raw_note="原始 = 每笔权利金 0.2% 资金，不复利",
                        window=[str(T.entry.min().date()), str(T.exit.max().date())])
        daily_all[tag] = raw          # 原始（每笔 0.2% 资金）日频；缩放版在高波动期会爆仓，不用
        say(f"[{tag}] 交易 {len(T)} 笔（{out[tag]['per_year']} 笔/年）胜率 {out[tag]['win']}% "
            f"均值 {out[tag]['avg_ret']}% 持仓中位 {out[tag]['med_days']:.0f} 天 | "
            f"原始 {out[tag]['raw']}")

    if daily_all:
        D = pd.DataFrame(daily_all)
        D.to_parquet(OUT / "vol_long_full_daily.parquet")
        # 与卖方腿相关性
        try:
            L5 = pd.read_parquet(OUT / "legs5_all.parquet")
            L5.index = pd.to_datetime(L5.index)
            for c in D.columns:
                cc = D[c].reindex(L5.index)
                say(f"[corr] {c} vs sv {cc.corr(L5['sv']):+.3f} / trend {cc.corr(L5['trend']):+.3f} "
                    f"/ cs {cc.corr(L5['cs']):+.3f}")
        except Exception as e:                                    # noqa: BLE001
            say(f"[warn] 相关性算不了：{e}")
    (OUT / "vol_long_full_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT/'vol_long_full_stats.json'}")


if __name__ == "__main__":
    main()
