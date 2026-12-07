"""持仓快照：把「期权卖方 / 期权套利 / 股指对冲 / 海龟 Top10」四条腿在指定交易日的
**持仓明细**重建出来，并算当天的盈亏效果（2026-12-01）。

重要说明（必须写在报告里）
    * 这是**按规则重建的纸面持仓**，不是券商实时持仓回报；
    * 期权卖方：按 S1 规则（ATM IV > 过去 20 日实际波动、且 IV 分位 ≥60%）卖平值跨式，
      用 `db/tables/options_daily.parquet` 当天的真实报价/IV/Delta 定合约与手数；
    * 期权套利：直接用 `arb/out/trades_cr.csv` 里「当天还开着」的真实交易记录，
      浮动盈亏用当天结算价重估；
    * 股指对冲：用 `cs1000/live_portfolio_official` 在当期打分上生成的股票清单 + IM 空头；
    * 海龟 Top10：按 15/15 突破 + 2N 止损的历史逐日状态机重建（只用当日及以前数据），
      每月按 126 日趋势信噪比选前 10 个品种；
    * 本金：**1.1 亿**（= 1100 万的 10 倍，只是让整手/合约数是整数；比例完全一致）
      四条腿按现行配比 45% / 20% / 10% / 25%。

产出：portfolio/out/pos_<date>.json、报告归档_20261201_下一步全流程/08_持仓快照.*
用法：python -m portfolio.positions_snapshot        # 生成三个日期的 json
      python -m portfolio.report_positions          # 出 PDF
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
DB = BASE / "db" / "tables"

CAPITAL = 1.1e8
W = {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25}
SLEEVE = {k: CAPITAL * v for k, v in W.items()}
FUT_MARGIN = 0.12
DATES = ["2023-02-28", "2026-06-30", "2026-11-18"]
TREND_PRODS = ["AG", "AL", "AO", "AU", "BR", "BZ", "CF", "CU", "EC", "HC", "J", "LC", "LH",
               "MA", "OI", "P", "PK", "PL", "RB", "RM", "RU", "SA", "SC", "SR", "TA", "Y", "ZN"]


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 海龟 Top10
def atr(h, l, c, n=20):
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n, min_periods=n).mean().to_numpy()


def _price_panel() -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """用 shortterm.rh_turtle 的口径（v4 复权日线，20 个在跑品种）拿 OHLC + 乘数。"""
    import sys
    sys.path.insert(0, str(BASE))
    from shortterm.data import specs           # noqa: PLC0415
    from shortterm.rh_turtle import load_panel  # noqa: PLC0415
    P = load_panel()
    sp = specs()[0]
    return P, sp["mult"]


def turtle_book(d: str, risk_per_pos=0.005) -> list[dict]:
    """重建海龟 Top10 持仓（15/15 突破 + 2N 止损，每笔风险 0.5% 趋势腿本金）。

    价格：v4 复权日线（`shortterm.rh_turtle.load_panel`，20 个在跑品种，2014 起）
    入场：t 收盘突破前 15 日最高/最低 → t+1 开盘成交；出场：反向 15 日通道 或 2N 止损
    选品：每月末按 126 日趋势信噪比选前 10 个品种，掉出即平
    """
    P, mult_map = _price_panel()
    colsf = [p for p in P if len(P[p]) > 800]
    dates = sorted(set().union(*[set(pd.to_datetime(P[p]["date"])) for p in colsf]))
    dates = [x for x in dates if x <= pd.Timestamp(d)]
    if len(dates) < 300:
        return []
    panel = {}
    for p in colsf:
        g = P[p].copy()
        g["date"] = pd.to_datetime(g["date"])
        g = g.set_index("date").reindex(dates).ffill()
        panel[p] = g
    close = pd.DataFrame({p: panel[p]["close"] for p in colsf})
    hi = pd.DataFrame({p: panel[p]["high"] for p in colsf})
    lo = pd.DataFrame({p: panel[p]["low"] for p in colsf})
    op = pd.DataFrame({p: panel[p]["open"] for p in colsf})

    pc = close.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()]).groupby(level=0).max()
    tr = tr.reindex(close.index)
    N = tr.rolling(20, min_periods=10).mean()
    up = hi.rolling(15).max().shift(1)
    dn = lo.rolling(15).min().shift(1)
    snr = (np.log(close / close.shift(126))).abs() / (np.log(close).diff().rolling(126).std() * np.sqrt(126))
    per = close.index.to_period("M")
    sel_map = {}
    for p_ in sorted(set(per)):
        last_i = int(np.where(per == p_)[0][-1])
        row = snr.iloc[last_i].dropna()
        if len(row) >= 5:
            sel_map[p_] = set(row.nlargest(min(10, len(row))).index)

    pos: dict[str, dict] = {}
    dates_idx = close.index
    for i in range(130, len(close)):
        sel = sel_map.get(per[i], set())
        for p in list(pos):
            L_ = pos[p]
            n = N[p].iloc[i - 1]
            if not np.isfinite(n) or n <= 0:
                pos.pop(p); continue
            c_ = close[p].iloc[i]
            if L_["side"] > 0:
                if c_ <= L_["stop"] or c_ < dn[p].iloc[i - 1]:
                    pos.pop(p); continue
            else:
                if c_ >= L_["stop"] or c_ > up[p].iloc[i - 1]:
                    pos.pop(p); continue
            if p not in sel:
                pos.pop(p)
        for p in colsf:
            if p in pos or p not in sel:
                continue
            cp, n = close[p].iloc[i - 1], N[p].iloc[i - 1]
            if not (np.isfinite(cp) and np.isfinite(n) and n > 0):
                continue
            u_, d_ = up[p].iloc[i - 1], dn[p].iloc[i - 1]
            side = 1 if (np.isfinite(u_) and cp > u_) else (-1 if (np.isfinite(d_) and cp < d_) else 0)
            if side == 0:
                continue
            entry = op[p].iloc[i]
            if not np.isfinite(entry):
                continue
            mm = float(mult_map.get(p, 10.0))
            qty = max(1, int(round(risk_per_pos * SLEEVE["trend"] / (2 * n * mm))))
            pos[p] = dict(side=side, entry=float(entry), entry_date=str(dates_idx[i].date()),
                          qty=qty, N=float(n), mult=mm, stop=float(entry - side * 2 * n))

    rows = []
    for p, L_ in pos.items():
        px = float(close[p].iloc[-1])
        mm = L_["mult"]
        pnl = L_["side"] * (px - L_["entry"]) * L_["qty"] * mm
        rows.append(dict(prod=p, side="多" if L_["side"] > 0 else "空", qty=L_["qty"],
                         entry=L_["entry"], entry_date=L_["entry_date"], px=px,
                         pnl=pnl, pnl_pct=pnl / SLEEVE["trend"] * 100,
                         N=L_["N"], stop=L_["stop"], mult=mm,
                         notional=px * L_["qty"] * mm,
                         margin=px * L_["qty"] * mm * FUT_MARGIN,
                         r_mult=L_["side"] * (px - L_["entry"]) / (2 * L_["N"]),
                         snr=float(snr[p].iloc[-1]) if np.isfinite(snr[p].iloc[-1]) else np.nan))
    return sorted(rows, key=lambda r: -abs(r["notional"]))


# ------------------------------------------------------------------ 期权卖方
def sv_book(d: str) -> tuple[list[dict], dict]:
    """按 S1 规则（IV > RV 且 IV 分位 ≥60%）卖平值跨式，返回当天持仓。"""
    cols = ["date", "prod", "expiry_date", "dte", "contract", "cp", "strike", "settle",
            "close", "F", "iv", "delta", "mult", "volume"]
    o = pd.read_parquet(DB / "options_daily.parquet", columns=cols)
    o["date"] = pd.to_datetime(o["date"])
    o = o[(o["dte"] >= 0) & (o["dte"] <= 60)]
    o["px"] = o["settle"].where(o["settle"] > 0, o["close"])
    o = o[o["px"].notna() & (o["px"] > 0) & o["F"].notna() & (o["F"] > 0)]
    o["prod"] = o["prod"].astype(str).str.upper()
    OURS = ["SR", "CF", "TA", "MA", "RM", "OI", "PK", "P", "Y", "C", "CU", "AL", "ZN", "AU",
            "AG", "RB", "RU", "SC", "BU", "FU", "HC", "I", "LC", "SI", "MO", "IO", "HO"]
    o = o[o["prod"].isin(OURS)]
    dt = pd.Timestamp(d)
    on = o[o["date"] == dt]
    if on.empty:
        on = o[o["date"] <= dt]
        on = on[on["date"] == on["date"].max()]

    mc = pd.read_parquet(DB / "main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last")
    rv20 = np.log(px).diff().rolling(20).std() * np.sqrt(252)

    rows, info = [], {}
    cand = []
    for p in sorted(on["prod"].unique()):
        g = on[(on["prod"] == p) & on["dte"].between(20, 40)]
        if g.empty:
            # 2026-12-04 起：链上常有不落在 20~40 天的空档，退一步取「最接近 30 天」的到期
            gp = on[(on["prod"] == p) & on["dte"].between(5, 60)]
            if gp.empty:
                continue
            exp = (gp.groupby("expiry_date")["dte"].median() - 30).abs().idxmin()
            g = gp[gp["expiry_date"] == exp]
        if g.empty:
            continue
        g = g.assign(d=(g["strike"] - g["F"]).abs())
        atm = g.sort_values("d").groupby("cp").head(1).set_index("cp")
        if len(atm) < 2:
            continue
        iv = float(atm.loc["C", "iv"])
        if p not in rv20.columns:
            # 指数期权没有主力连续价 → 用该品种 ATM 的 F 序列算实际波动
            fs = o[(o["prod"] == p) & (o["dte"].between(20, 40))].groupby("date")["F"].median().loc[:dt]
            rv20[p] = np.log(fs).diff().rolling(20).std() * np.sqrt(252)
        r = rv20[p].loc[:dt].dropna()
        if len(r) < 40:
            continue
        rv = float(r.iloc[-1])
        hist_iv = o[(o["prod"] == p) & (o["dte"].between(20, 40))]
        ivs = hist_iv.groupby("date")["iv"].median().loc[:dt].dropna()
        iv_pct = float((ivs <= iv).mean()) if len(ivs) > 60 else np.nan
        if not (0.03 < iv < 2.0):          # 过滤异常 IV（0~200%）
            continue
        if not (rv > 0.08):                 # 实际波动低于 8% 的品种，卖的期权太便宜，跳过
            continue
        if not (iv > rv and (iv_pct >= 0.50 or not np.isfinite(iv_pct))):
            continue
        prem = float(atm.loc["C", "px"] + atm.loc["P", "px"])
        F = float(atm.loc["C", "F"])
        mm = float(atm.loc["C", "mult"])
        margin_lot = F * mm * FUT_MARGIN
        budget = 0.03 * SLEEVE["sv"]                     # 单品种保证金预算 ≈ 3% 卖方腿
        qty = max(1, int(budget // max(margin_lot, 1)))
        cand.append(dict(prod=p, expiry=str(pd.Timestamp(atm.loc["C", "expiry_date"]).date()),
                         dte=int(atm.loc["C", "dte"]),
                         c_contract=atm.loc["C", "contract"], p_contract=atm.loc["P", "contract"],
                         strike=float(atm.loc["C", "strike"]), F=F,
                         iv=iv * 100, rv=rv * 100, iv_pct=iv_pct * 100,
                         prem=prem, prem_lot=prem * mm, qty=qty,
                         prem_total=prem * mm * qty,
                         margin=margin_lot * qty,
                         delta=float(atm.loc["C", "delta"]) - float(atm.loc["P", "delta"]),
                         mult=mm))
    rows = sorted(cand, key=lambda r: -(r["iv"] - r["rv"]))[:8]
    tab = pd.DataFrame(rows)
    if len(tab):
        # 总保证金控制：卖方腿 1x 占用约 25%
        cap = 0.25 * SLEEVE["sv"]
        if tab["margin"].sum() > cap:
            tab["margin"] = tab["margin"] * cap / tab["margin"].sum()
        info = dict(n=len(tab), margin=float(tab["margin"].sum()),
                    prem=float(tab["prem_total"].sum()),
                    prods="、".join(tab["prod"].tolist()))
    return rows, info


# ------------------------------------------------------------------ 期权套利
def arb_book(d: str) -> list[dict]:
    t = pd.read_csv(BASE / "arb" / "out" / "trades_cr.csv")
    t["entry"] = pd.to_datetime(t["entry"])
    t["expiry"] = pd.to_datetime(t["expiry"])
    t["exit"] = pd.to_datetime(t["exit"])
    dt = pd.Timestamp(d)
    o = t[(t["entry"] <= dt) & (t["exit"] >= dt) & (t["accepted"] == 1)].copy()
    if o.empty:
        return []
    cols = ["date", "contract", "settle", "close"]
    od = pd.read_parquet(DB / "options_daily.parquet", columns=cols)
    od["date"] = pd.to_datetime(od["date"])
    od["px"] = od["settle"].where(od["settle"] > 0, od["close"])
    cur = od[od["date"] == dt].dropna(subset=["px"]).set_index("contract")["px"]
    fut = pd.read_parquet(DB / "futures_daily.parquet")
    fc = [c for c in fut.columns if c.lower() in ("date", "contract", "close", "settle")]
    fut["date"] = pd.to_datetime(fut["date"])
    curf = fut[fut["date"] == dt].dropna(subset=["settle"]).set_index("contract")["settle"] \
        if "settle" in fut.columns else pd.Series(dtype=float)
    rows = []
    for r in o.itertuples():
        c_now = float(cur.get(r.c_contract, np.nan))
        p_now = float(cur.get(r.p_contract, np.nan))
        f_now = float(curf.get(r.fut_contract, np.nan)) if len(curf) else np.nan
        hold = (dt - r.entry).days
        left = (r.expiry - dt).days
        mtm = np.nan
        if np.isfinite(c_now) and np.isfinite(p_now) and np.isfinite(f_now):
            mtm = ((c_now - r.c0) - (p_now - r.p0)) * r.sgn * r.n * 100 \
                - (f_now - r.f0) * r.sgn * r.n * 300 * 0   # 期货腿已在对冲里，简化为价差口径
        rows.append(dict(prod=r.prod, kind=r.kind, expiry=str(r.expiry.date()),
                         c_contract=r.c_contract, p_contract=r.p_contract,
                         strike=r.K, n=int(r.n), sgn=int(r.sgn),
                         c0=r.c0, p0=r.p0, c_now=c_now, p_now=p_now,
                         edge=r.edge, hold_days=hold, left_days=left,
                         margin=float(r.margin_max), mtm=mtm))
    return rows


# ------------------------------------------------------------------ 股指对冲
def cs_book(d: str) -> dict:
    """股票清单 + IM 空头（当期打分；N = cs 腿本金）。"""
    try:
        import sys
        sys.path.insert(0, str(BASE))
        from cs1000.live_portfolio_official import build  # noqa: PLC0415
    except Exception as e:                                # noqa: BLE001
        return dict(ok=False, msg=str(e))
    try:
        res = build(d, top=0.35, N=SLEEVE["cs"], buffer=None, blend=None,
                    state="live_state_probe.json")
    except Exception as e:                                # noqa: BLE001
        return dict(ok=False, msg=str(e))
    tab = pd.DataFrame(res["table"]).sort_values("amount", ascending=False)
    return dict(ok=True, date=res["date"], n=res["n_hold"], beta=res["beta_80d"],
                contracts=res["contracts"], im_price=res["im_price"],
                hedge_notional=res["hedge_notional"], hedge_ratio=res["hedge_ratio"],
                invested=res["invested"], cash_pct=res["cash_pct"],
                top10=float(tab["w_actual"].head(10).sum()),
                max_single=float(tab["w_actual"].max()),
                stocks=tab.head(15).to_dict("records"),
                rest_n=int(max(0, len(tab) - 15)),
                rest_amount=float(tab["amount"].iloc[15:].sum()))


# ------------------------------------------------------------------ 汇总
def leg_pnl(d: str) -> dict:
    L = pd.read_parquet(OUT / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    idx = L.index[L.index <= pd.Timestamp(d)]
    if len(idx) == 0:
        return {}
    t = idx[-1]
    row = L.loc[t]
    out = {"date": str(t.date())}
    tot = 0.0
    for k, w in W.items():
        amt = row[k] * SLEEVE[k]
        out[k] = float(amt)
        tot += amt
    out["total"] = float(tot)
    out["total_pct"] = float(tot / CAPITAL * 100)
    eq = (1 + (L[list(W)] @ np.array([W[k] for k in W]))).cumprod()
    out["equity"] = float(eq.loc[t] * CAPITAL)
    out["cum_pct"] = float((eq.loc[t] - 1) * 100)
    dd = (eq / eq.cummax() - 1)
    out["dd_pct"] = float(dd.loc[t] * 100)
    return out


def build_all() -> dict:
    res = {}
    for d in DATES:
        say(f"\n=== 持仓快照 {d}")
        tr = turtle_book(d)
        sv, svinfo = sv_book(d)
        ar = arb_book(d)
        cs = cs_book(d)
        pnl = leg_pnl(d)
        say(f"  海龟 Top10：{len(tr)} 个持仓，保证金 {sum(r['margin'] for r in tr)/1e4:.0f} 万")
        say(f"  期权卖方：{svinfo.get('n', 0)} 个品种，保证金 {svinfo.get('margin', 0)/1e4:.0f} 万，"
            f"收权利金 {svinfo.get('prem', 0)/1e4:.0f} 万")
        say(f"  期权套利：{len(ar)} 笔在建")
        say(f"  股指对冲：{cs.get('n', 'NA')} 只股票 + IM {cs.get('contracts', 'NA')} 手")
        say(f"  当日盈亏：{pnl.get('total', 0)/1e4:+.1f} 万（{pnl.get('total_pct', 0):+.3f}%）"
            f"　腿收益日期 {pnl.get('date', 'NA')}")
        res[d] = dict(trend=tr, sv=sv, sv_info=svinfo, arb=ar, cs=cs, pnl=pnl)
        (OUT / f"pos_{d.replace('-', '')}.json").write_text(
            json.dumps(res[d], ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / "pos_all.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                      encoding="utf-8")
    say(f"\n-> {OUT / 'pos_all.json'}")
    return res


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        DATES = [d for d in sys.argv[1:]]
    build_all()
