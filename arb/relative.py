"""非严格套利的相对价值腿：日历（期限结构）+ 偏斜（25Δ 风险反转）。

单独风险预算，不与严格套利混在一起。固定持有 10 个交易日（或近月 DTE<=7 提前了结），
用股指期货做 delta 对冲（允许小数手，实盘需按整数手取整）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

OUT = C.OUT / "relative"
OUT.mkdir(parents=True, exist_ok=True)
UNDER = {"IO": "IF", "HO": "IH", "MO": "IM"}
FM = {"IF": 300, "IH": 300, "IM": 200}
OM = 100.0
CAP = 10_000_000.0
ANN = 252


def load_opts() -> pd.DataFrame:
    p = C.DATA / "rel_options.parquet"
    if p.exists():
        return pd.read_parquet(p)
    cols = ["date", "prod", "yyyymm", "expiry_date", "dte", "contract", "cp", "strike",
            "close", "settle", "volume", "oi", "iv", "delta", "mult"]
    o = pd.read_parquet(C.DB / "options_daily.parquet", columns=cols,
                        filters=[("prod", "in", ["IO", "HO", "MO"])])
    o["date"] = pd.to_datetime(o["date"])
    o["expiry_date"] = pd.to_datetime(o["expiry_date"])
    o["px"] = o["close"].where(o["close"] > 0, o["settle"])
    o = o[(o["px"] > 0) & (o["dte"] > 0) & o["iv"].notna() & o["delta"].notna()]
    o.to_parquet(p, index=False)
    return o


def load_fut() -> pd.DataFrame:
    f = pd.read_parquet(C.DATA / "futures_cffex.parquet")
    f = f.rename(columns={"prod": "fprod", "settle": "fsettle", "close": "fclose",
                          "mult": "fmult", "volume": "fvol"})
    f["fut"] = f["fclose"].where(f["fclose"] > 0, f["fsettle"])
    f["date"] = pd.to_datetime(f["date"])
    return f


def build_panel() -> pd.DataFrame:
    """每个 (date, prod) 一行：近/次月 ATM IV、25Δ RR、合约。"""
    o = load_opts()
    o = o[(o["date"] >= pd.Timestamp("2022-01-04")) & (o["volume"] > 0)]
    f = load_fut()
    o["fprod"] = o["prod"].map(UNDER)
    x = o.merge(f[["date", "fprod", "yyyymm", "fut", "fmult"]],
                on=["date", "fprod", "yyyymm"], how="left")
    rows = []
    for (d, p), g in x.groupby(["date", "prod"], sort=False):
        g = g[g["dte"] >= 7]
        if g.empty:
            continue
        exps = g.groupby("yyyymm")["dte"].min().sort_values()
        if len(exps) < 2:
            continue
        near_ym, far_ym = exps.index[0], exps.index[1]
        near = g[g["yyyymm"] == near_ym]
        far = g[g["yyyymm"] == far_ym]
        fut = float(near["fut"].dropna().iloc[0]) if near["fut"].notna().any() else np.nan
        if not np.isfinite(fut) or fut <= 0:
            continue
        # 近月 ATM call/put（同一 K，取两边都有报价的）
        nc = near.pivot_table(index="strike", columns="cp", values="iv", aggfunc="last")
        if not {"C", "P"}.issubset(nc.columns):
            continue
        nc = nc.dropna()
        if nc.empty:
            continue
        K = float(nc.index[np.argmin(np.abs(nc.index.to_numpy() - fut))])
        nC = near[(near["strike"] == K) & (near["cp"] == "C")]
        nP = near[(near["strike"] == K) & (near["cp"] == "P")]
        if nC.empty or nP.empty:
            continue
        # 远月同 K（没有则取最接近）
        fc = far[far["cp"] == "C"]
        if fc.empty:
            continue
        Kf = float(fc["strike"].iloc[np.argmin(np.abs(fc["strike"].to_numpy() - K))])
        fC = fc[fc["strike"] == Kf].iloc[0]
        nC, nP = nC.iloc[0], nP.iloc[0]
        # 25Δ 风险反转（近月）
        c25 = near[(near["cp"] == "C") & (near["delta"].between(0.15, 0.40))]
        p25 = near[(near["cp"] == "P") & (near["delta"].between(-0.40, -0.15))]
        c25 = c25.iloc[(c25["delta"] - 0.25).abs().argsort()[:1]] if len(c25) else c25
        p25 = p25.iloc[(p25["delta"] + 0.25).abs().argsort()[:1]] if len(p25) else p25
        rows.append(dict(
            date=d, prod=p, yyyymm=near_ym, dte=float(near["dte"].min()), K=K, fut=fut,
            nc=nC["contract"], np_=nP["contract"], fc=fC["contract"],
            nc_px=float(nC["px"]), np_px=float(nP["px"]), fc_px=float(fC["px"]),
            nc_d=float(nC["delta"]), np_d=float(nP["delta"]), fc_d=float(fC["delta"]),
            iv_near_c=float(nC["iv"]), iv_near_p=float(nP["iv"]),
            iv_far_c=float(fC["iv"]), term=float(nC["iv"] - fC["iv"]),
            c25=c25["contract"].iloc[0] if len(c25) else None,
            p25=p25["contract"].iloc[0] if len(p25) else None,
            c25_px=float(c25["px"].iloc[0]) if len(c25) else np.nan,
            p25_px=float(p25["px"].iloc[0]) if len(p25) else np.nan,
            c25_d=float(c25["delta"].iloc[0]) if len(c25) else np.nan,
            p25_d=float(p25["delta"].iloc[0]) if len(p25) else np.nan,
            c25_iv=float(c25["iv"].iloc[0]) if len(c25) else np.nan,
            p25_iv=float(p25["iv"].iloc[0]) if len(p25) else np.nan,
            fmult=float(near["fmult"].iloc[0]),
        ))
    P = pd.DataFrame(rows).sort_values(["prod", "date"]).reset_index(drop=True)
    P["term_z"] = P.groupby("prod")["term"].transform(
        lambda s: (s - s.rolling(60, min_periods=30).mean())
        / s.rolling(60, min_periods=30).std())
    P["rr"] = P["c25_iv"] - P["p25_iv"]
    P["rr_z"] = P.groupby("prod")["rr"].transform(
        lambda s: (s - s.rolling(60, min_periods=30).mean())
        / s.rolling(60, min_periods=30).std())
    P.to_parquet(C.DATA / "rel_panel.parquet", index=False)
    return P


def build_signals(P: pd.DataFrame, z_thr: float = 1.5, hold: int = 10) -> pd.DataFrame:
    cal = pd.DatetimeIndex(sorted(P["date"].unique()))
    rows = []
    for p in P["prod"].unique():
        for strat in ("calendar", "skew"):
            key = "term_z" if strat == "calendar" else "rr_z"
            g = P[P["prod"] == p].sort_values("date")
            sig = g[g[key].abs() > z_thr]
            for r in sig.itertuples(index=False):
                i = cal.searchsorted(r.date)
                exit_d = cal[min(i + hold, len(cal) - 1)]
                if strat == "calendar":
                    q1, q2 = (-1, 1) if r.term_z > 0 else (1, -1)
                    c1, c2 = r.nc, r.fc
                    p1, p2 = r.nc_px, r.fc_px
                    d1, d2 = r.nc_d, r.fc_d
                    z = float(r.term_z)
                else:
                    if not (isinstance(r.c25, str) and isinstance(r.p25, str)):
                        continue
                    q1, q2 = (-1, 1) if r.rr_z > 0 else (1, -1)
                    c1, c2 = r.c25, r.p25
                    p1, p2 = r.c25_px, r.p25_px
                    d1, d2 = r.c25_d, r.p25_d
                    z = float(r.rr_z)
                n = 5
                h = -(q1 * d1 + q2 * d2) * n * OM / r.fmult
                rows.append(dict(entry=r.date, exit=exit_d, prod=r.prod,
                                 strategy=strat, z=z, c1=c1, c2=c2, q1=q1, q2=q2,
                                 n=n, h=float(h), p1=p1, p2=p2, f0=r.fut,
                                 fmult=r.fmult, K=r.K, near_dte=r.dte))
    S = pd.DataFrame(rows).sort_values("entry").reset_index(drop=True) if rows else pd.DataFrame()
    if S.empty:
        return S
    keep = []
    for (p, st), g in S.groupby(["prod", "strategy"]):
        last = pd.Timestamp("1900-01-01")
        for r in g.sort_values("entry").itertuples(index=False):
            if r.entry > last:
                keep.append(r)
                last = r.exit
    S = pd.DataFrame(keep).sort_values("entry").reset_index(drop=True)
    S["tid"] = np.arange(len(S))
    return S


def backtest(S: pd.DataFrame, cap: float = CAP, margin_cap: float = 0.30) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = load_opts()
    op = {c: g.set_index("date")["settle"].sort_index()
          for c, g in o.groupby("contract", sort=False)}
    f = load_fut()
    fu = {c: g.set_index("date")["fut"].sort_index()
          for c, g in f.groupby("contract", sort=False)}
    days = pd.DatetimeIndex(sorted(set(o["date"]) | set(f["date"])))
    days = days[(days >= S["entry"].min()) & (days <= S["exit"].max())]
    pnl_parts, marg_parts, pos, tr = [], [], [], []
    for r in S.itertuples(index=False):
        idx = days[(days >= r.entry) & (days <= r.exit)]
        if len(idx) < 2:
            continue
        c1 = op.get(r.c1); c2 = op.get(r.c2)
        fc = fu.get(C.UNDER[r.prod] + f"{pd.Timestamp(r.entry).year%100:02d}{pd.Timestamp(r.entry).month:02d}")
        # 直接找同到期月期货合约：用 f 表按 ym 匹配
        ym = int(pd.Timestamp(r.entry).year) * 100 + int(pd.Timestamp(r.entry).month)
        # 期货合约用近月（entry 时活跃的）
        ff = f[(f["fprod"] == C.UNDER[r.prod]) & (f["date"] == r.entry)]
        if ff.empty:
            continue
        fc = fu.get(ff.sort_values("fvol", ascending=False)["contract"].iloc[0])
        if c1 is None or c2 is None or fc is None:
            continue
        c1s = c1.reindex(idx).ffill(); c2s = c2.reindex(idx).ffill(); fs = fc.reindex(idx).ffill()
        if c1s.isna().any() or c2s.isna().any() or fs.isna().any():
            continue
        mult = OM
        val = (r.q1 * r.n * mult * (c1s - r.p1) + r.q2 * r.n * mult * (c2s - r.p2)
               + r.h * r.fmult * (fs - r.f0))
        pnl = val.diff(); pnl.iloc[0] = val.iloc[0]
        # 成本：开仓+平仓，期权 2 腿 × n × (15+20)，期货手续费+滑点
        fee = 2 * r.n * (15 + 20) + (0.000023 * r.f0 * r.fmult + 60)
        pnl.iloc[0] -= fee
        pnl.iloc[-1] -= fee
        # 保证金：空头期权 + 期货
        short_q = -min(r.q1, r.q2)  # 1 表示有一腿为空
        prem = c1s if r.q1 < 0 else c2s
        otm = np.maximum(0, r.K - fs) if (r.strategy == "skew" and r.q1 < 0) else 0.0
        m_opt = short_q * r.n * (prem * mult + np.maximum(0.12 * fs - otm, 0.07 * fs) * mult)
        m_fut = abs(r.h) * 0.12 * fs * r.fmult
        margin = m_opt + m_fut
        if margin.max() > margin_cap * cap:
            tr.append(dict(**r._asdict(), accepted=0, pnl=0.0))
            continue
        pnl_parts.append(pnl.rename(int(r.tid)))
        marg_parts.append(pd.Series(margin, index=idx).rename(int(r.tid)))
        pos.append(pd.DataFrame({"date": idx, "tid": int(r.tid), "prod": r.prod,
                                 "strategy": r.strategy, "margin": margin}))
        tr.append(dict(**r._asdict(), accepted=1, pnl=float(val.iloc[-1] - 2 * fee),
                       margin_max=float(margin.max()), exit_actual=idx[-1]))
    if not pnl_parts:
        return pd.DataFrame(), pd.DataFrame(tr)
    pnl = pd.concat(pnl_parts, axis=1).reindex(days).fillna(0).sum(axis=1)
    margin = pd.concat(marg_parts, axis=1).reindex(days).fillna(0).sum(axis=1)
    eq = cap + pnl.cumsum()
    d = pd.DataFrame({"pnl": pnl, "margin": margin, "equity": eq})
    d["daily_ret"] = d["pnl"] / d["equity"].shift(1).fillna(cap)
    d["margin_usage"] = d["margin"] / d["equity"]
    return d, pd.DataFrame(tr)


def perf(d: pd.DataFrame, cap: float = CAP) -> dict:
    if d.empty:
        return {}
    r = d["daily_ret"].fillna(0); n = len(r)
    ann = (d["equity"].iloc[-1] / cap) ** (ANN / n) - 1
    dd = (d["equity"] / d["equity"].cummax() - 1).min()
    return dict(days=n, total=d["equity"].iloc[-1] / cap - 1, ann=float(ann),
                vol=float(r.std() * np.sqrt(ANN)),
                sharpe=float(r.mean() / r.std() * np.sqrt(ANN)) if r.std() else np.nan,
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan,
                margin_avg=float(d["margin_usage"].mean()),
                margin_max=float(d["margin_usage"].max()), pnl=float(d["pnl"].sum()))


def main() -> None:
    P = build_panel()
    S = build_signals(P)
    d, tr = backtest(S)
    d.to_parquet(OUT / "daily.parquet")
    tr.to_csv(OUT / "trades.csv", index=False, encoding="utf-8-sig")
    p = perf(d)
    (OUT / "summary.json").write_text(json.dumps(p, ensure_ascii=False, indent=2,
                                                 default=float), encoding="utf-8")
    print(json.dumps(p, ensure_ascii=False, indent=2, default=float))
    if not tr.empty:
        print(tr.groupby("strategy").agg(n=("pnl", "size"), pnl=("pnl", "sum"),
                                         win=("pnl", lambda s: (s > 0).mean())).round(0).to_string())


if __name__ == "__main__":
    main()
