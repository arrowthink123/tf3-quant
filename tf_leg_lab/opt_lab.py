"""期权卖方 + 期权套利：用「预测波动」管开仓和风控，比较零样本 vs 微调。

策略 A：期权卖方（25Δ 宽跨，商品期权，opt_front）
    * 每月新到期日、DTE 20~60 建仓，DTE≤7 或换月平仓；权利金 0.5% 单边成本
    * 基础仓位：每笔最坏损失 ≤0.5% 本金、单品种名义 ≤20%
    * 模型三件事：
        1) 开仓过滤：预测 RV20 < 0.95 × ATM IV，且 预测/当前 < 1.15（不预期波动放大）
        2) 仓位缩放：×clip(扩张中位数(预测)/当前预测, 0.5, 2)
        3) 动态减仓：持仓期间 预测/当前 > 1.25 → 砍到一半
    * 止损：亏到 1× 初始权利金 → 平仓

策略 B：期权套利（IO/MO/HO 反向宽跨，复用 arb/out/trades_cr.csv 的成交清单）
    * 同样的过滤/缩放/风控，只是套用到已建好的套利成交上（P&L 按持有天数均摊）
    * 标的价格：IO→IF、MO→IM、HO→IH

样本：2026-01-02 ~ 2026-11-18（模型训练截止 2025-12-31）
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\opt_lab.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "tf_leg_lab" / "out"

import numpy as np
import pandas as pd
from scipy.stats import norm

from shortterm.data import specs

ANN = 244
EQUITY = 1e7
RISK = 0.005
COST = 0.005
START, END = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-11-18")
D1_25 = norm.ppf(0.25)
D1_75 = norm.ppf(0.75)
VARIANTS = ["none", "base", "ft", "base_flt", "ft_flt", "base_size", "ft_size"]
CN = {"none": "不用模型", "base": "零样本（过滤+仓位+减仓）", "ft": "微调（过滤+仓位+减仓）",
      "base_flt": "零样本，只用开仓过滤", "ft_flt": "微调，只用开仓过滤",
      "base_size": "零样本，只调仓位/减仓", "ft_size": "微调，只调仓位/减仓"}
UNDER = {"IO": "IF", "MO": "IM", "HO": "IH"}


def say(*a):
    print(*a, flush=True)


def b76(F, K, T, sig, cp):
    if T <= 1e-8 or sig <= 0:
        return max(F - K, 0) if cp == "C" else max(K - F, 0)
    v = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return F * norm.cdf(d1) - K * norm.cdf(d2) if cp == "C" else K * norm.cdf(-d2) - F * norm.cdf(-d1)


def strikes(F, T, iv_c, iv_p):
    Kc = F * np.exp(-D1_25 * iv_c * np.sqrt(T) + 0.5 * iv_c ** 2 * T)
    Kp = F * np.exp(-D1_75 * iv_p * np.sqrt(T) + 0.5 * iv_p ** 2 * T)
    return Kc, Kp


def load_front():
    d = pd.read_parquet(BASE / "db/tables/opt_front.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].str.upper()
    d = d.dropna(subset=["F1", "iv_c25_1", "iv_p25_1", "iv_atm_1", "dte1"])
    d = d[(d["F1"] > 0) & d["dte1"].between(1, 90)]
    d = d[(d["iv_c25_1"].between(0.03, 3.0)) & (d["iv_p25_1"].between(0.03, 3.0))]
    d = d[(d["n_strikes_1"] >= 8) & (d["oi_sum_1"] >= 1000)]
    return d.sort_values(["prod", "date"]).reset_index(drop=True)


def load_fc():
    f = pd.read_parquet(OUT / "opt_fc_daily.parquet")
    out = {}
    for m in ("base", "ft"):
        g = f[f["model"] == m]
        out[m] = dict(rv20=g.pivot_table(index="date", columns="prod", values="rv20"),
                      rv_now=g.pivot_table(index="date", columns="prod", values="rv_now"))
    return out


def size_scale(rv_hat_hist: pd.Series, rv_hat: float) -> float:
    med = rv_hat_hist.shift(1).expanding(min_periods=10).median().iloc[-1] if len(rv_hat_hist) else np.nan
    if not np.isfinite(med) or not np.isfinite(rv_hat) or rv_hat <= 0:
        return 1.0
    return float(np.clip(med / rv_hat, 0.5, 2.0))


def sv_backtest(front: pd.DataFrame, FC, variant: str, scale_norm: float = 1.0) -> tuple[pd.Series, pd.DataFrame]:
    use_filter = variant in ("base", "ft", "base_flt", "ft_flt")
    use_size = variant in ("base", "ft", "base_size", "ft_size")
    model = "ft" if variant.startswith("ft") else "base"
    sp, _, _ = specs()
    pnl = {}
    trades = []
    attempts = {"n": 0}
    for p, g in front.groupby("prod"):
        if p not in sp.index and p not in ("IO", "MO", "HO"):
            continue
        mult = 100.0 if p in ("IO", "MO", "HO") else float(sp.at[p, "mult"])
        rv20 = FC[model]["rv20"][p] if p in FC[model]["rv20"].columns else None
        rvn = FC[model]["rv_now"][p] if p in FC[model]["rv_now"].columns else None
        pos = None
        last_exp = None
        for _, r in g.iterrows():
            dt, exp, dte, F = r["date"], r["exp1"], float(r["dte1"]), float(r["F1"])
            if dt < START or dt > END:
                last_exp = exp
                continue
            ivc, ivp, iv_atm = float(r["iv_c25_1"]), float(r["iv_p25_1"]), float(r["iv_atm_1"])
            Tt = dte / 365.0
            if pos is None:
                new_exp = (last_exp is None) or (exp != last_exp)
                if new_exp and 20 <= dte <= 60:
                    Kc, Kp = strikes(F, Tt, ivc, ivp)
                    val = b76(F, Kc, Tt, ivc, "C") + b76(F, Kp, Tt, ivp, "P")
                    worst = max(max(0.0, F * 1.25 - Kc), max(0.0, Kp - F * 0.75)) * mult
                    if val <= 0 or worst <= 0:
                        last_exp = exp
                        continue
                    attempts["n"] += 1
                    sig_hat = float(rv20.reindex([dt]).ffill().iloc[0]) if rv20 is not None else np.nan
                    sig_now = float(rvn.reindex([dt]).ffill().iloc[0]) if rvn is not None else np.nan
                    ok = True
                    if use_filter:
                        ok = np.isfinite(sig_hat) and sig_hat < 0.95 * iv_atm and \
                             (not np.isfinite(sig_now) or sig_hat < 1.15 * sig_now)
                    if not ok:
                        last_exp = exp
                        continue
                    qty = min(RISK * EQUITY / worst, 0.20 * EQUITY / (F * mult))
                    sc = 1.0
                    if use_size and rv20 is not None:
                        hist = rv20.reindex(g["date"][g["date"] <= dt]).dropna()
                        sc = size_scale(hist, sig_hat)
                        qty *= sc * scale_norm
                    if qty <= 0:
                        last_exp = exp
                        continue
                    pos = dict(exp=exp, Kc=Kc, Kp=Kp, ivc=ivc, ivp=ivp, entry=val,
                               qty0=qty, qty=qty, prev=val, entry_date=dt, cut=False, stop=False)
                    pnl[dt] = pnl.get(dt, 0.0) - COST * val * qty * mult
                    trades.append(dict(prod=p, entry=dt, expiry=exp, iv=iv_atm, sig=sig_hat, qty=qty,
                                       prem=val, worst=worst * qty, filt=1, scale=sc))
                last_exp = exp
                continue
            if exp != pos["exp"]:
                pnl[dt] = pnl.get(dt, 0.0) - COST * pos["entry"] * pos["qty"] * mult
                pos = None
                last_exp = exp
                continue
            C = b76(F, pos["Kc"], Tt, pos["ivc"], "C")
            P = b76(F, pos["Kp"], Tt, pos["ivp"], "P")
            val = C + P
            pnl[dt] = pnl.get(dt, 0.0) + (pos["prev"] - val) * pos["qty"] * mult
            pos["prev"] = val
            loss_mult = (val - pos["entry"]) / pos["entry"]
            if loss_mult >= 1.0 and not pos["stop"]:
                pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
                trades[-1].update(exit=dt, reason="止损",
                                  pnl=(pos["entry"] - val) * pos["qty0"] * mult,
                                  ret=(val - pos["entry"]) / pos["entry"])
                pos = None
                last_exp = exp
                continue
            if use_size and not pos["cut"] and rv20 is not None and rvn is not None:
                s_hat = float(rv20.reindex([dt]).ffill().iloc[0])
                s_now = float(rvn.reindex([dt]).ffill().iloc[0])
                if np.isfinite(s_hat) and np.isfinite(s_now) and s_now > 0 and s_hat / s_now > 1.25 \
                        and pos["qty"] > 0.5 * pos["qty0"]:
                    cut = pos["qty"] - 0.5 * pos["qty0"]
                    pnl[dt] -= COST * pos["entry"] * cut * mult
                    pos["qty"] = 0.5 * pos["qty0"]
                    pos["cut"] = True
            if dte <= 7:
                pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
                trades[-1].update(exit=dt, reason="到期/换月",
                                  pnl=(pos["entry"] - val) * pos["qty0"] * mult,
                                  ret=(val - pos["entry"]) / pos["entry"])
                pos = None
            last_exp = exp
    s = pd.Series(pnl).sort_index()
    s = s.groupby(level=0).sum()
    T = pd.DataFrame(trades)
    T.attrs["attempts"] = attempts["n"]
    return s, T


def arb_overlay(FC):
    """套利腿：用已有的日频 MTM 曲线（arb/out/daily_cr.parquet），把模型波动当「风险预算」缩放。"""
    leg = pd.read_parquet(BASE / "arb/out/daily_cr.parquet")["daily_ret"]
    leg.index = pd.to_datetime(leg.index)
    leg = leg.loc[START:END]
    out = {}
    for v in ("none", "base", "ft"):
        if v == "none":
            out[v] = leg
            continue
        rv20 = FC[v]["rv20"]
        cols = [c for c in ("IF", "IM", "IH") if c in rv20.columns]
        s_hat = rv20[cols].median(axis=1)
        s_hat = s_hat.reindex(leg.index.union(s_hat.index)).ffill().reindex(leg.index)
        ref = s_hat.expanding(min_periods=10).median().shift(1)
        m = (ref / s_hat).clip(0.5, 2.0)
        m = m / m.expanding(min_periods=10).mean().shift(1)
        out[v] = leg * m.shift(1).fillna(1.0)
    return pd.DataFrame(out)


def arb_filter_check(FC):
    """成交层面的过滤能不能生效：33 笔指数期权套利里，有多少笔满足「预测 RV < 0.95×IV」。"""
    t = pd.read_csv(BASE / "arb/out/trades_cr.csv")
    t["entry"] = pd.to_datetime(t["entry"])
    t = t[(t["accepted"] == 1) & (t["entry"] >= START) & (t["entry"] <= END)].copy()
    t["und"] = t["prod"].map(UNDER)
    t["iv"] = (t["volC"] + t["volP"]) / 2 / 100
    res = {}
    for v in ("base", "ft"):
        rv = FC[v]["rv20"]
        ok = []
        for r in t.itertuples():
            if r.und not in rv.columns:
                ok.append(False)
                continue
            s = float(rv[r.und].reindex([r.entry]).ffill().iloc[0])
            ok.append(bool(np.isfinite(s) and s < 0.95 * r.iv))
        res[v] = int(np.sum(ok))
    return dict(n=len(t), **res)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 20:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / ANN
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(ANN) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, worst_day=r.min() * 100, days=len(r))


def main():
    front = load_front()
    FC = load_fc()
    say(f"[data] opt_front 2026 行 {len(front[(front['date']>=START)&(front['date']<=END)]):,}，"
        f"品种 {front['prod'].nunique()}；预测面板 {FC['base']['rv20'].shape}")

    sv_res, sv_tr = {}, {}
    for v in VARIANTS:
        s0, T0 = sv_backtest(front, FC, v)
        # 仓位系数归一到「中位数 = 1」，保证三版平均杠杆一致（只影响杠杆，不影响时机）
        norm = 1.0
        if len(T0) and v != "none" and "scale" in T0:
            med = float(T0["scale"].median())
            if np.isfinite(med) and med > 0:
                norm = 1.0 / med
        s, T = sv_backtest(front, FC, v, scale_norm=norm)
        T["qty"] = T["qty"] / norm
        d = (s / EQUITY).groupby(level=0).sum()
        sv_res[v], sv_tr[v] = d, T
        say(f"[sv] {v}: 交易 {len(T)} 笔，仓位归一 {norm:.3f}")
    sv = pd.DataFrame({v: sv_res[v] for v in VARIANTS}).fillna(0.0)
    sv.to_parquet(OUT / "opt_sv_daily.parquet")

    AR = arb_overlay(FC)
    AR.to_parquet(OUT / "opt_arb_daily.parquet")
    arb_chk = arb_filter_check(FC)
    say(f"[arb] 过滤检查：{arb_chk}")
    rows = []
    for v in VARIANTS:
        st = perf(sv[v])
        T = sv_tr[v]
        rows.append(dict(book="卖方", variant=v, **st, n_trades=len(T),
                         win=(T["pnl"] > 0).mean() * 100 if len(T) and "pnl" in T else np.nan))
    for v in ("none", "base", "ft"):
        st = perf(AR[v])
        rows.append(dict(book="套利", variant=v, **st, n_trades=np.nan, win=np.nan))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "opt_stats.csv", index=False, encoding="utf-8-sig")
    say(S.round(3).to_string(index=False))

    # 组合：卖方 70% + 套利 30%（风险资金口径）
    port = {}
    for v in ("none", "base", "ft"):
        svv = sv[v] if v in sv.columns else sv["none"]
        arr = AR[v] if v in AR.columns else AR["none"]
        idx = svv.index.union(arr.index)
        port[v] = (0.7 * svv.reindex(idx).fillna(0) + 0.3 * arr.reindex(idx).fillna(0)).loc[START:END]
    P = pd.DataFrame(port)
    P.to_parquet(OUT / "opt_port_daily.parquet")
    prow = []
    for v in ("none", "base", "ft"):
        prow.append(dict(port=v, **perf(P[v])))
    PS = pd.DataFrame(prow)
    PS.to_csv(OUT / "opt_port_stats.csv", index=False, encoding="utf-8-sig")
    say(PS.round(3).to_string(index=False))

    # 月度
    M = pd.DataFrame({v: (1 + P[v]).resample("ME").prod() - 1 for v in ("none", "base", "ft")}) * 100
    M.to_csv(OUT / "opt_monthly.csv", encoding="utf-8-sig")

    # bootstrap
    rng = np.random.default_rng(9)

    def boot(a, b, n=2000, block=10):
        a = pd.Series(a).dropna(); b = pd.Series(b).reindex(a.index).fillna(0)
        nb = int(np.ceil(len(a) / block)); d = []
        for _ in range(n):
            st = rng.integers(0, len(a) - block + 1, nb)
            ii = np.concatenate([np.arange(s, s + block) for s in st])[:len(a)]
            ca = perf(pd.Series(a.to_numpy()[ii], index=a.index[ii]))["calmar"]
            cb = perf(pd.Series(b.to_numpy()[ii], index=b.index[ii]))["calmar"]
            d.append(cb - ca)
        d = np.array(d)
        return dict(mean=float(d.mean()), p05=float(np.percentile(d, 5)),
                    p95=float(np.percentile(d, 95)), pos=float((d > 0).mean() * 100))

    bt = dict(sv_ft_vs_base=boot(sv["base"], sv["ft"]),
              sv_base_vs_none=boot(sv["none"], sv["base"]),
              arb_ft_vs_base=boot(AR["base"], AR["ft"]),
              port_ft_vs_base=boot(P["base"], P["ft"]),
              port_ft_vs_none=boot(P["none"], P["ft"]))
    (OUT / "opt_boot.json").write_text(json.dumps(bt, ensure_ascii=False, indent=1), encoding="utf-8")
    say(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in bt.items()}, ensure_ascii=False))

    # 过滤影响
    meta = dict(n_front=int(len(front[(front['date'] >= START) & (front['date'] <= END)])),
                sv_trades={v: int(len(sv_tr[v])) for v in VARIANTS},
                sv_attempts={v: int(sv_tr[v].attrs.get("attempts", 0)) for v in VARIANTS},
                arb_filter=arb_chk)
    (OUT / "opt_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(json.dumps(meta, ensure_ascii=False))
    say(f"→ {OUT}")


if __name__ == "__main__":
    main()
