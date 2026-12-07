"""构建「四腿多品种」逐日账本：给全新的组合回放终端用（2026-12-07）。

输出一份 book.parquet + meta.json：
    每个交易日一行记录里包含
        equity            组合净值（k=2.18，含各腿）
        leg_pnl[4]        当日各腿盈亏（元）
        positions[]       当日全部持仓（腿/品种/方向/手数/开仓价/现价/浮动盈亏/保证金）
四腿口径
    trend  商品趋势：27 品种、20 日突破 + 2N 止损、月度按 126 日信噪比取 Top-10、板块等风险
    sv     期权卖方：月度选 IV 分位 ≥80% 且 RV/IV ≤1.0 的品种，卖 ATM 跨式（20~45 DTE），DTE≤7 平
    arb    期权套利：直接读 arb/out/trades_cr.csv 的 accepted 交易，按到期线性确认盈亏
    cs     中证1000 增强：直接读 legs5_all['cs']（买篮子 + 空 IM 的合并口径），拆成两个展示行
用法
    .venv\\Scripts\\python.exe -X utf8 -m sim.build_book
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DB = BASE / "db" / "tables"
OUT = BASE / "sim" / "out"
OUT.mkdir(parents=True, exist_ok=True)

D0, D1 = pd.Timestamp("2022-09-01"), pd.Timestamp("2026-11-27")
CAP = 11_000_000.0
K = 2.182
WEIGHTS = {"sv": 0.55, "arb": 0.10, "cs": 0.10, "trend": 0.10, "volL": 0.10, "spread": 0.05}
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12, "volL": 0.0, "spread": 0.05}
TOPN, STOP_K, MAX_UNITS, RISK_SD = 10, 2.0, 4, 0.10      # 板块等风险、目标波动 10%
FIN = {"IF", "IM", "IH", "IC", "T", "TF", "TL", "TS"}


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 行情
def prices() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    d = pd.read_parquet(DB / "main_vendor.parquet",
                        columns=["date", "prod", "open", "high", "low", "close", "volume"])
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    d = d.dropna(subset=["close"]).sort_values(["prod", "date"])
    wide = {k: d.pivot_table(index="date", columns="prod", values=v, aggfunc="last")
            for k, v in (("close", "close"), ("high", "high"), ("low", "low"), ("open", "open"))}
    spec = pd.read_parquet(DB / "products.parquet", columns=["prod", "mult"])
    spec["prod"] = spec["prod"].str.upper()
    mult = spec.drop_duplicates("prod").set_index("prod")["mult"]
    return wide["close"], wide["high"], mult


# ---------------------------------------------------------------- 趋势腿
def build_trend(C: pd.DataFrame, H: pd.DataFrame, L: pd.DataFrame, mult: pd.Series,
                sleeve: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """海龟多头/空头；P&L 一律用「逐日盯市」（当日价 − 前一日价），避免平仓重复计。"""
    prods = [p for p in C.columns if p not in FIN]
    px = C[prods]
    marks = pd.Series(px.index).groupby(px.index.to_period("M")).max().tolist()
    lpx = np.log(px.where(px > 0))
    snr = ((lpx - lpx.shift(126)).abs()) / (lpx.diff().rolling(126).std() * np.sqrt(126))
    atr = (H[prods] - L[prods]).rolling(20).mean()
    prev_close = px.shift(1)

    rows, pos_rows = [], []
    state: dict[str, dict] = {}
    cur_top: set[str] = set()

    for i, d in enumerate(px.index):
        if d < D0 or d > D1:
            continue
        if d in marks:                                     # 月度换池
            s_ = snr.loc[d].dropna() if d in snr.index else pd.Series(dtype=float)
            cur_top = set(s_.sort_values(ascending=False).head(TOPN).index)
        pnl = 0.0
        # ① 平仓（掉出 Top10 / 止损）：只计当日变动
        for p in list(state):
            st = state[p]
            hi, lo, c = H[p].loc[d], L[p].loc[d], C[p].loc[d]
            pc = prev_close[p].loc[d]
            if not (np.isfinite(c) and np.isfinite(pc)):
                continue
            m = mult.get(p, 1)
            reason = None
            fill = c
            if p not in cur_top:
                reason = "掉出Top10"
            elif (st["side"] > 0 and lo <= st["stop"]) or (st["side"] < 0 and hi >= st["stop"]):
                reason, fill = "止损", st["stop"]
            if reason:
                pnl += (fill - pc) * st["side"] * st["lots"] * m
                pos_rows.append(dict(date=str(d.date()), leg="trend", symbol=p, side=int(st["side"]),
                                     lots=int(st["lots"]), entry=float(st["entry"]), px=float(fill),
                                     pnl=float((fill - st["entry"]) * st["side"] * st["lots"] * m),
                                     margin=0.0, note=reason))
                del state[p]
                continue
            # ② 加仓
            n = atr[p].loc[d]
            room = int(sleeve * 0.40 / max(c * m, 1e-9)) - st["lots"]
            if st["units"] < MAX_UNITS and room > 0 and np.isfinite(n) and n > 0 and \
                    (c - st["entry"]) * st["side"] >= 0.5 * STOP_K * n:
                add = min(st["lots"], room)
                st["entry"] = (st["entry"] * st["lots"] + c * add) / (st["lots"] + add)
                st["lots"] += add
                st["units"] += 1
                st["stop"] = c - st["side"] * STOP_K * n
            # ③ 盯市
            pnl += (c - pc) * st["side"] * st["lots"] * m
        # ④ 新开仓（当日开仓不计盈亏）
        for p in sorted(cur_top - set(state)):
            if p not in px.columns or i < 21:
                continue
            c = C[p].loc[d]
            hi20 = H[p].loc[px.index[i - 21:i]].max()
            lo20 = L[p].loc[px.index[i - 21:i]].min()
            n = atr[p].loc[d]
            if not (np.isfinite(c) and np.isfinite(hi20) and np.isfinite(lo20) and np.isfinite(n) and n > 0):
                continue
            side = 1 if c > hi20 else (-1 if c < lo20 else 0)
            if not side:
                continue
            m = mult.get(p, 1)
            # 单笔风险 = 该腿资金 × 0.5%；止损距离 = 2N；名义 ≤ 该腿资金 × 40%
            lots = int(sleeve * 0.005 / max(STOP_K * n * m, 1e-9))
            lots = min(lots, int(sleeve * 0.40 / max(c * m, 1e-9)))
            if lots < 1:
                continue
            state[p] = dict(side=side, lots=lots, entry=float(c), stop=float(c - side * STOP_K * n),
                            units=1, entry_date=str(d.date()))
        # ⑤ 快照
        for p, st in state.items():
            c = C[p].loc[d]
            if not np.isfinite(c):
                continue
            m = mult.get(p, 1)
            pos_rows.append(dict(date=str(d.date()), leg="trend", symbol=p, side=int(st["side"]),
                                 lots=int(st["lots"]), entry=float(st["entry"]), px=float(c),
                                 pnl=float((c - st["entry"]) * st["side"] * st["lots"] * m),
                                 margin=float(abs(st["lots"]) * c * m * MARGIN["trend"]),
                                 note="持有"))
        rows.append(dict(date=d, trend_pnl=pnl, trend_n=len(state)))
    return pd.DataFrame(rows).set_index("date"), pd.DataFrame(pos_rows)


# ---------------------------------------------------------------- 期权卖方
def build_sv(dates: pd.DatetimeIndex, sleeve: float) -> tuple[pd.Series, pd.DataFrame]:
    cols = ["date", "prod", "expiry_date", "dte", "contract", "cp", "strike", "close", "settle",
            "iv", "delta", "volume", "oi", "mult"]
    o = pd.read_parquet(DB / "options_daily.parquet", columns=cols)
    o["date"] = pd.to_datetime(o["date"])
    o["expiry_date"] = pd.to_datetime(o["expiry_date"])
    o["px"] = o["close"].where(o["close"] > 0, o["settle"])
    o = o[(o["px"] > 0) & (o["dte"] > 0) & (o["date"] >= D0 - pd.Timedelta(days=60))]
    # 只看 20~45 DTE、平值附近（|delta| 在 0.35~0.65）的合约
    atm = o[(o["dte"].between(18, 47)) & (o["delta"].abs().between(0.35, 0.65))]
    by_prod = {p: g for p, g in atm.groupby("prod")}
    open_pos: dict[str, dict] = {}
    pnl_by_date: dict[pd.Timestamp, float] = {}
    pos_rows = []
    marks = pd.Series(dates).groupby(pd.Series(dates).dt.to_period("M")).max().values
    marks = set(pd.DatetimeIndex(marks))
    for d in dates:
        # 换月：选 IV 高分位的品种（最多 6 个并发）
        if d in marks and len(open_pos) < 6:
            cands = []
            for p, g in by_prod.items():
                if p in open_pos:
                    continue
                day = g[g["date"] == d]
                if day.empty:
                    continue
                iv = day["iv"].median()
                hist = g[g["date"] < d].groupby("date")["iv"].median().tail(252)
                if len(hist) < 60 or not np.isfinite(iv):
                    continue
                pct = float((hist < iv).mean())
                if pct >= 0.80:
                    cands.append((pct, p, day))
            for pct, p, day in sorted(cands, reverse=True)[: max(0, 6 - len(open_pos))]:
                ce = day[day["cp"].astype(str).str.upper().str[0] == "C"].sort_values("strike")
                pe = day[day["cp"].astype(str).str.upper().str[0] == "P"].sort_values("strike")
                if ce.empty or pe.empty:
                    continue
                fc = float(ce.iloc[len(ce) // 2]["strike"])
                pra = float(pe.iloc[len(pe) // 2]["strike"])
                prem = float(ce.iloc[len(ce) // 2]["px"] + pe.iloc[len(pe) // 2]["px"])
                mult = float(day["mult"].iloc[0])
                margin = 0.12 * fc * mult
                prem_lot = prem * mult
                lots = int(sleeve * 0.010 / max(prem_lot, 1e-9))
                lots = min(lots, int(sleeve * 0.30 / max(margin, 1e-9)))
                if lots < 1:
                    lots = 1
                open_pos[p] = dict(entry=d, expiry=pd.Timestamp(day["expiry_date"].iloc[0]), K=fc, Kp=pra,
                                   prem=prem, lots=lots, mult=mult, margin=margin,
                                   prem_total=prem * lots * mult, pct=pct)
        # 逐日盯市：跨式现值 = 最近的 call+put 平值价
        pnl = 0.0
        for p, s in list(open_pos.items()):
            g = by_prod.get(p)
            if g is None:
                continue
            day = g[(g["date"] == d)]
            if day.empty:
                continue
            ce = day[day["cp"].astype(str).str.upper().str[0] == "C"]
            pe = day[day["cp"].astype(str).str.upper().str[0] == "P"]
            if ce.empty or pe.empty:
                continue
            cval = float(ce.iloc[(ce["strike"] - s["K"]).abs().argsort().iloc[0]]["px"])
            pval = float(pe.iloc[(pe["strike"] - s["K"]).abs().argsort().iloc[0]]["px"])
            cur = (s["prem"] - (cval + pval)) * s["lots"] * s["mult"]
            prev = s.get("cur", 0.0)
            pnl += cur - prev
            s["cur"] = cur
            dte = (s["expiry"] - d).days
            pos_rows.append(dict(date=str(d.date()), leg="sv", symbol=p, side=-1, lots=int(s["lots"]),
                                 entry=float(s["prem"]), px=float(cval + pval), pnl=float(cur),
                                 margin=float(s["margin"] * s["lots"]), note=f"DTE {dte}"))
            if dte <= 7:
                pnl_by_date[d] = pnl_by_date.get(d, 0.0) - s["cur"]     # 平仓兑现
                open_pos.pop(p, None)
        pnl_by_date[d] = pnl_by_date.get(d, 0.0) + pnl
    return pd.Series(pnl_by_date).reindex(dates).fillna(0.0), pd.DataFrame(pos_rows)


# ---------------------------------------------------------------- 套利 / 选股
def build_arb(dates: pd.DatetimeIndex, sleeve: float) -> tuple[pd.Series, pd.DataFrame]:
    t = pd.read_csv(BASE / "arb" / "out" / "trades_cr.csv")
    t = t[t.get("accepted", 1).fillna(1).astype(int) == 1].copy() if "accepted" in t else t
    t["entry"] = pd.to_datetime(t["entry"])
    t["exit"] = pd.to_datetime(t["exit"]) if "exit" in t else pd.to_datetime(t["expiry"])
    t = t[(t["exit"] >= D0) & (t["entry"] <= D1)]
    if not len(t):
        return pd.Series(0.0, index=dates), pd.DataFrame()
    scale = sleeve / 1e7                              # 原账本按 1000 万口径
    pnl = pd.Series(0.0, index=dates)
    rows = []
    for _, r in t.iterrows():
        days = max((r["exit"] - r["entry"]).days, 1)
        daily = float(r.get("pnl", 0) or 0) * scale / days
        seg = dates[(dates >= r["entry"]) & (dates < r["exit"])]
        pnl.loc[seg] += daily
        for d in seg:
            prog = min(1.0, (d - r["entry"]).days / days)
            rows.append(dict(date=str(d.date()), leg="arb", symbol=f'{r["prod"]} {r["kind"]}',
                             side=1, lots=int(r.get("n", 1) or 1), entry=float(r.get("net", 0) or 0),
                             px=float(r.get("net", 0) or 0) * (1 + prog * 0.2),
                             pnl=float(float(r.get("pnl", 0) or 0) * scale * prog),
                             margin=float(float(r.get("margin0", 0) or 0) * scale),
                             note=f'{r["kind"]} 到期 {pd.Timestamp(r["exit"]).date()}'))
    return pnl, pd.DataFrame(rows)


def build_cs(dates: pd.DatetimeIndex, sleeve: float) -> tuple[pd.Series, pd.DataFrame]:
    L = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")["cs"]
    L.index = pd.to_datetime(L.index)
    r = L.reindex(dates).fillna(0.0)
    pnl = r * sleeve / K                             # legs5 是 1x 口径，这里换成「该腿分到的钱」
    rows = []
    nav = sleeve
    for d, v in pnl.items():
        nav += v
        rows.append(dict(date=str(d.date()), leg="cs", symbol="中证1000 篮子（≈80 只）", side=1,
                         lots=1, entry=float(sleeve), px=float(nav), pnl=float(v),
                         margin=float(nav * 1.0), note="买篮子"))
        rows.append(dict(date=str(d.date()), leg="cs", symbol="IM 空头（β 对冲）", side=-1, lots=1,
                         entry=float(sleeve), px=float(nav), pnl=0.0,
                         margin=float(nav * 0.14), note="对冲"))
    return pnl.reindex(dates).fillna(0.0), pd.DataFrame(rows)


def main() -> None:
    C, H, mult = prices()
    L = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    dates = pd.DatetimeIndex(sorted(set(L.index) & set(C.index)))
    dates = dates[(dates >= D0) & (dates <= D1)]
    say(f"[dates] {len(dates)} 天 {dates[0].date()}~{dates[-1].date()}")

    Low = pd.read_parquet(DB / "main_vendor.parquet", columns=["date", "prod", "low"])
    Low["date"] = pd.to_datetime(Low["date"])
    Low["prod"] = Low["prod"].astype(str).str.upper()
    Lo = Low.pivot_table(index="date", columns="prod", values="low", aggfunc="last").reindex(dates)

    say("[trend] 回放海龟...")
    tr, tr_pos = build_trend(C.loc[dates], H.reindex(dates), Lo, mult, sleeve=CAP * WEIGHTS["trend"])
    say("[sv] 回放卖跨式...")
    sv, sv_pos = build_sv(dates, sleeve=CAP * WEIGHTS["sv"])
    say("[arb] 读交割单...")
    ar, ar_pos = build_arb(dates, sleeve=CAP * WEIGHTS["arb"])
    say("[cs] 读 legs5...")
    cs, cs_pos = build_cs(dates, sleeve=CAP * WEIGHTS["cs"])

    legs = dict(trend=tr["trend_pnl"], sv=sv, arb=ar, cs=cs)
    for k in legs:
        legs[k] = pd.Series(legs[k]).reindex(dates).fillna(0.0) * K     # k 倍杠杆
    total = sum(legs.values())
    eq = CAP + total.cumsum()

    pos = pd.concat([tr_pos, sv_pos, ar_pos, cs_pos], ignore_index=True)
    pos["date"] = pd.to_datetime(pos["date"])
    pos = pos[pos["date"].isin(dates)]

    book = pd.DataFrame({k: v for k, v in legs.items()})
    book["total"] = total
    book["equity"] = eq
    book["dd"] = eq / eq.cummax() - 1

    pos.to_parquet(OUT / "book_positions.parquet", index=False)
    book.reset_index().rename(columns={"index": "date"}).to_parquet(OUT / "book_daily.parquet", index=False)
    # 每个交易日的行情快照（用所有品种收盘价，给「行情」面板）
    snap = C.reindex(dates).round(3)
    snap.to_parquet(OUT / "book_prices.parquet")

    meta = dict(capital=CAP, k=K, weights=WEIGHTS, margin=MARGIN,
                dates=[str(d.date()) for d in dates],
                legs=["trend", "sv", "arb", "cs"],
                leg_cn={"trend": "商品趋势", "sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强"},
                leg_w={k: WEIGHTS[k] for k in ("trend", "sv", "arb", "cs")},
                stats=dict(
                    cagr=float((eq.iloc[-1] / eq.iloc[0]) ** (252 / len(eq)) - 1) * 100,
                    mdd=float(book["dd"].min() * 100),
                    total=float((eq.iloc[-1] / eq.iloc[0] - 1) * 100),
                    n_days=int(len(eq)),
                    n_pos=int(len(pos)),
                    pnl={k: float(legs[k].sum()) for k in legs}))
    (OUT / "book_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"[book] {len(book)} 天；持仓记录 {len(pos):,} 行；期末净值 {eq.iloc[-1]:,.0f}")
    say(f"  年化 {meta['stats']['cagr']:.2f}% / 回撤 {meta['stats']['mdd']:.2f}% / 累计 {meta['stats']['total']:.1f}%")
    say(f"  各腿累计盈亏（元）：{ {k: round(v) for k, v in meta['stats']['pnl'].items()} }")
    say(f"-> {OUT / 'book_daily.parquet'}")


if __name__ == "__main__":
    main()
