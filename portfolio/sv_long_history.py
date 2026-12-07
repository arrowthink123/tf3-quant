"""期权卖方长历史回测：2018/2020 → 2026

数据
----
`db/tables/opt_front.parquet`：2017-04 起，按品种的前两个到期日的 ATM/25Δ IV、F、DTE、持仓/成交。
`db/tables/options_daily.parquet`：2017-04 起，逐合约价格/IV/delta（用于校验）。

策略
----
每个品种每月卖一次 **25Δ 宽跨**（卖 25Δ call + 卖 25Δ put），持有到 DTE≤7 或到期。
- 25Δ 行权价用 Black-76 从 `iv_c25_1`/`iv_p25_1` 反解；
- 入场：新到期日、DTE 20~60、流动性过滤（n_strikes≥8、oi≥1000）；
- 出场：DTE≤7 或到期日切换；
- 成本：单边 0.5% 权利金；
- 仓位：每笔最大损失（±25% 标的）≤ 0.5% 权益，单品种名义 ≤20% 权益；
- 规则：baseline / 硬止损 1× / 2 步减仓（0.5× 砍半、1.0× 清）/ 3 步减仓。

用法
----
    .venv\Scripts\python.exe -m portfolio.sv_long_history
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from shortterm.data import specs

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "db" / "tables"
OUT = ROOT / "portfolio" / "out"
REP = ROOT / "报告归档_20261125e_卖方长历史回撤"
REP.mkdir(parents=True, exist_ok=True)
EQUITY = 10_000_000.0
RISK = 0.005
COST = 0.005
ANN = 244
D1_25 = norm.ppf(0.25)   # -0.6745
D1_75 = norm.ppf(0.75)   # +0.6745


def load_front() -> pd.DataFrame:
    d = pd.read_parquet(T / "opt_front.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].str.upper()
    d = d.dropna(subset=["F1", "iv_c25_1", "iv_p25_1", "dte1"])
    d = d[(d["F1"] > 0) & (d["dte1"] >= 1) & (d["dte1"] <= 90)]
    d = d[(d["iv_c25_1"].between(0.03, 3.0)) & (d["iv_p25_1"].between(0.03, 3.0))]
    d = d[(d["n_strikes_1"] >= 8) & (d["oi_sum_1"] >= 1000)]
    return d.sort_values(["prod", "date"]).reset_index(drop=True)


def b76(F, K, T, sig, cp):
    if T <= 1e-8 or sig <= 0:
        return max(F - K, 0) if cp == "C" else max(K - F, 0)
    v = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return F * norm.cdf(d1) - K * norm.cdf(d2) if cp == "C" else K * norm.cdf(-d2) - F * norm.cdf(-d1)


def strikes(F, T, iv_c, iv_p):
    Kc = F * np.exp(-D1_25 * iv_c * np.sqrt(T) + 0.5 * iv_c * iv_c * T)
    Kp = F * np.exp(-D1_75 * iv_p * np.sqrt(T) + 0.5 * iv_p * iv_p * T)
    return Kc, Kp


def mult_of(p, sp):
    return 100.0 if p in ("IO", "MO", "HO") else float(sp.at[p, "mult"]) if p in sp.index else np.nan


def backtest_product(g: pd.DataFrame, p: str, sp, rule: str = "base",
                     risk: float = RISK, mode: str = "strangle") -> pd.Series:
    mult = mult_of(p, sp)
    if not np.isfinite(mult):
        return pd.Series(dtype=float)
    pnl = {}
    pos = None
    last_exp = None
    for _, r in g.iterrows():
        dt, exp, dte, F = r["date"], r["exp1"], float(r["dte1"]), float(r["F1"])
        ivc, ivp = float(r["iv_c25_1"]), float(r["iv_p25_1"])
        Tt = dte / 365.0
        if pos is None:
            new_exp = (last_exp is None) or (exp != last_exp)
            if new_exp and 20 <= dte <= 60:
                if mode == "atm":
                    Kc = Kp = F
                    ivc = ivp = float(r["iv_atm_1"])
                else:
                    Kc, Kp = strikes(F, Tt, ivc, ivp)
                C, P = b76(F, Kc, Tt, ivc, "C"), b76(F, Kp, Tt, ivp, "P")
                val = C + P
                if val <= 0:
                    last_exp = exp
                    continue
                worst = max(max(0.0, F * 1.25 - Kc), max(0.0, Kp - F * 0.75)) * mult
                if worst <= 0:
                    last_exp = exp
                    continue
                qty = min(risk * EQUITY / worst, 0.20 * EQUITY / (F * mult))
                if qty <= 0:
                    last_exp = exp
                    continue
                pos = dict(exp=exp, Kc=Kc, Kp=Kp, ivc=ivc, ivp=ivp, entry=val,
                           qty0=qty, qty=qty, prev=val, entry_date=dt)
                pnl[dt] = pnl.get(dt, 0.0) - COST * val * qty * mult
            last_exp = exp
            continue

        # 到期日切换：用上一日 mark 平掉
        if exp != pos["exp"]:
            pnl[dt] = pnl.get(dt, 0.0) - COST * pos["entry"] * pos["qty"] * mult
            pos = None
            last_exp = exp
            continue

        C = b76(F, pos["Kc"], Tt, pos["ivc"], "C")
        P = b76(F, pos["Kp"], Tt, pos["ivp"], "P")
        val = C + P
        # 当日 MTM（按当日开始时的 qty）
        pnl[dt] = pnl.get(dt, 0.0) + (pos["prev"] - val) * pos["qty"] * mult
        pos["prev"] = val
        loss_mult = (val - pos["entry"]) * pos["qty0"] * mult / (pos["entry"] * pos["qty0"] * mult)
        # 规则
        if rule == "stop1":
            if loss_mult >= 1.0:
                pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
                pos = None
        elif rule == "ladder2":
            if loss_mult >= 1.0:
                pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
                pos = None
            elif loss_mult >= 0.5 and pos["qty"] > 0.5 * pos["qty0"] + 1e-12:
                cut = pos["qty"] - 0.5 * pos["qty0"]
                pnl[dt] -= COST * pos["entry"] * cut * mult
                pos["qty"] -= cut
        elif rule == "ladder3":
            if loss_mult >= 1.5:
                pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
                pos = None
            elif loss_mult >= 1.0 and pos["qty"] > pos["qty0"] / 3 + 1e-12:
                cut = pos["qty"] - pos["qty0"] / 3
                pnl[dt] -= COST * pos["entry"] * cut * mult
                pos["qty"] -= cut
            elif loss_mult >= 0.5 and pos["qty"] > 2 * pos["qty0"] / 3 + 1e-12:
                cut = pos["qty"] - 2 * pos["qty0"] / 3
                pnl[dt] -= COST * pos["entry"] * cut * mult
                pos["qty"] -= cut
        # DTE≤7 或到期
        if pos is not None and dte <= 7:
            pnl[dt] -= COST * pos["entry"] * pos["qty"] * mult
            pos = None
        last_exp = exp

    if pos is not None:
        pnl[pos["entry_date"]] = pnl.get(pos["entry_date"], 0.0)
    return pd.Series(pnl).sort_index()


def run(front: pd.DataFrame, rule: str, start: str = "2018-01-01",
        end: str = "2026-11-30", products: list[str] | None = None,
        mode: str = "strangle") -> pd.DataFrame:
    sp, _, _ = specs()
    prods = products or sorted(front["prod"].unique())
    out = {}
    for p in prods:
        g = front[(front["prod"] == p) & (front["date"] >= start) & (front["date"] <= end)]
        if len(g) < 100:
            continue
        s = backtest_product(g, p, sp, rule=rule, mode=mode)
        if len(s):
            out[p] = s
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, axis=1).sort_index().fillna(0.0)
    return d


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    ann = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(ANN)
    mdd = float((eq / eq.cummax() - 1).min())
    return {"年化%": round(ann * 100, 2), "波动%": round(vol * 100, 2),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(ANN), 2),
            "最大回撤%": round(mdd * 100, 2),
            "Calmar": round(ann / abs(mdd), 2) if mdd < 0 else np.nan,
            "最差日%": round(r.min() * 100, 2),
            "最差月%": round(r.resample("ME").apply(lambda x: (1 + x).prod() - 1).min() * 100, 2),
            "天数": len(r)}


def vol_target(r: pd.Series, target: float = 0.05) -> pd.Series:
    v = r.rolling(60, min_periods=30).std() * np.sqrt(ANN)
    lev = (target / v).clip(0, 3).shift(1).fillna(0)
    return r * lev


def main() -> None:
    pd.set_option("display.width", 240)
    front = load_front()
    print("front", front.shape, front["date"].min().date(), front["date"].max().date())
    print("products", front.groupby("prod")["date"].agg(["min", "max", "count"]).to_string())

    # 长历史：2018-09 起有 SR/CU/RU/CF；2020-01 起 13 个；2022-08 起 18 个
    uni13 = ["SR", "CU", "RU", "CF", "MA", "TA", "AU", "IO", "RM", "ZC", "AL", "ZN", "SC"]
    uni18 = uni13 + ["MO", "HO", "OI", "PK", "RB", "AG", "SA"]
    rows = []
    daily = {}
    for tag, prods, start in [("18品种_2022", uni18, "2022-08-01"),
                              ("13品种_2020", uni13, "2020-01-01"),
                              ("4品种_2018", ["SR", "CU", "RU", "CF"], "2018-09-01")]:
        for mode in ("strangle", "atm"):
            for rule in ("base", "stop1", "ladder2", "ladder3"):
                d = run(front, rule, start=start, products=prods, mode=mode)
                if d.empty:
                    continue
                raw = d.sum(axis=1) / EQUITY
                r = vol_target(raw, 0.05)
                m = metrics(r)
                rows.append({"池": tag, "结构": mode, "规则": rule, "品种数": d.shape[1], **m})
                daily[f"{tag}|{mode}|{rule}"] = r
                print(tag, mode, rule, {k: m[k] for k in ("年化%", "最大回撤%", "Calmar", "最差月%")})
    S = pd.DataFrame(rows)
    S.to_csv(REP / "长历史_规则汇总.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily).to_csv(REP / "长历史_日收益.csv", encoding="utf-8-sig")
    print()
    print(S.to_string(index=False))

    # 校验：2022-08 起与 qiquan sv 的相关/波动
    try:
        q = pd.read_csv(ROOT / "portfolio" / "out" / "daily.csv", parse_dates=["date"]).set_index("date")
        qsv = q.loc["2022-08-31":"2026-10-30", "sv"].fillna(0) / EQUITY
        for mode in ("strangle", "atm"):
          for rule in ("base", "ladder2"):
            r = daily.get(f"18品种_2022|{mode}|{rule}")
            if r is None:
                continue
            idx = qsv.index.intersection(r.index)
            print(f"vs qiquan sv {mode}/{rule}: corr {qsv.reindex(idx).corr(r.reindex(idx)):.2f}, "
                  f"vol {r.reindex(idx).std()*np.sqrt(ANN)*100:.2f}% vs {qsv.std()*np.sqrt(ANN)*100:.2f}%")
    except Exception as e:
        print("qiquan compare skipped", e)
    print()
    print(f"输出目录：{REP}")


if __name__ == "__main__":
    main()
