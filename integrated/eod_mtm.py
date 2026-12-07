"""逐日盯市 + 止盈止损 + 时间止损/移仓（在 eod_fast 基础上扩展）。

变体参数
    tp_credit / sl_credit : 卖方结构（收权利金）的止盈/止损，按权利金比例
    tp_debit  / sl_debit  : 买方结构（付权利金）
    time_stop             : 剩余期限 <= N 天时处理（None=不处理）
    roll                  : True=时间止损后立刻换到下一个到期月；False=平仓等待
    cooldown              : 止盈/止损后多少交易日不再开仓
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eod_fast import (FEE, FEE_EXERCISE, RUN, SLEEVES, Sleeve, slip_ticks)


def run(sleeves, chain, state, cfg=None, tp_credit=0.5, sl_credit=2.0,
        tp_debit=1.0, sl_debit=0.5, time_stop=None, roll=False, cooldown=5,
        use_tpsl=True, max_hold=None, verbose=False):
    if cfg:
        RUN.update(cfg)
    MULT, TICK, FEE_, MR = RUN["mult"], RUN["tick"], RUN["fee"], RUN["margin"]
    min_dte = RUN["min_dte"]

    px = chain.pivot_table(index="date", columns="instrumentid", values="settle",
                           aggfunc="last").sort_index().ffill(limit=3)
    strike_map = dict(zip(chain["instrumentid"], chain["strike"]))
    exp_map = dict(zip(chain["instrumentid"], chain["expiry"]))
    ym_map = dict(zip(chain["instrumentid"], chain["ym"]))
    by_date = {d: g for d, g in chain.groupby("date")}
    last_day = {sid: px[sid].last_valid_index() for sid in px.columns}
    dates = list(state["date"])
    st_map = state.set_index("date")
    daily = {s.name: pd.Series(0.0, index=dates) for s in sleeves}
    open_pos, trades = {}, []
    cool = {}

    def close(pos, s, d, px_now, reason):
        exit_px = {sid: float(px_now.get(sid, pos["entry_px"][sid])) for sid, _ in pos["legs"]}
        gross = sum(q * (exit_px[sid] - pos["entry_px"][sid]) for sid, q in pos["legs"]) * MULT
        if reason == "EXPIRY":
            cost = sum(abs(q) * FEE_EXERCISE for _, q in pos["legs"])
        else:
            cost = sum(abs(q) * (FEE_ + slip_ticks(strike_map.get(sid, 1), pos["fwd"]) * TICK * MULT)
                       for sid, _ in pos["legs"])
        trades.append(dict(sleeve=s.name, entry=pos["entry"], exit=d, legs=pos["legs"],
                           entry_px=pos["entry_px"], exit_px=exit_px,
                           pnl=gross - cost - pos["cost_entry"], cost=cost + pos["cost_entry"],
                           margin=pos["margin"], reason=reason))
        daily[s.name].at[d] -= cost
        return exit_px

    for i, d in enumerate(dates):
        c = by_date.get(d)
        if c is None:
            continue
        st = st_map.loc[d]
        for s in sleeves:
            # 日内族：不参与止盈止损
            if getattr(s, "intraday", False):
                continue
            pos = open_pos.get(s.name)
            if pos is not None:
                px_now = {}
                for sid, q in pos["legs"]:
                    p = px.at[d, sid] if sid in px.columns else np.nan
                    if not np.isfinite(p):
                        p = pos["last_px"].get(sid, pos["entry_px"][sid])
                    px_now[sid] = p
                mv = sum(q * (px_now[sid] - pos["last_px"].get(sid, pos["entry_px"][sid]))
                         for sid, q in pos["legs"])
                daily[s.name].at[d] = mv * MULT
                for sid, q in pos["legs"]:
                    pos["last_px"][sid] = px_now[sid]
                    pos["cur_px"][sid] = px_now[sid]

                prem = -sum(q * pos["entry_px"][sid] for sid, q in pos["legs"])
                gross = sum(q * (px_now[sid] - pos["entry_px"][sid]) for sid, q in pos["legs"])
                frac = gross / abs(prem) if abs(prem) > 1e-6 else 0.0
                credit = prem > 0
                tp_thr = tp_credit if credit else tp_debit
                sl_thr = sl_credit if credit else sl_debit

                dte = min((exp_map.get(sid, pos["entry"]) - d).days for sid, _ in pos["legs"])
                reason = None
                if max_hold is not None and i - pos.get("entry_i", i) >= max_hold:
                    reason = "HLD"
                tiny = abs(prem) < 0.002 * float(st["F"])   # 近零成本结构不设止盈止损
                if not use_tpsl or tiny:
                    pass
                elif reason is None and frac >= tp_thr:
                    reason = "TP"
                elif reason is None and frac <= -sl_thr:
                    reason = "SL"
                elif reason is None and time_stop is not None and dte <= time_stop:
                    reason = "TIME"

                if reason is not None:
                    close(pos, s, d, px_now, reason)
                    del open_pos[s.name]
                    if reason == "TIME" and roll:
                        cur_yms = {ym_map.get(sid) for sid, _ in pos["legs"]}
                        c2 = c[~c["ym"].isin(cur_yms)]
                        try:
                            legs = s.build(c2, st) if s.gate(st) else None
                        except Exception:
                            legs = None
                        if legs:
                            entry, cost, margin = {}, 0.0, 0.0
                            ok = True
                            for sid, q in legs:
                                if sid not in px.columns or not np.isfinite(px.at[d, sid]):
                                    ok = False
                                    break
                                entry[sid] = float(px.at[d, sid])
                                cost += abs(q) * (FEE_ + slip_ticks(strike_map.get(sid, 1), st["F"]) * TICK * MULT)
                                margin += (abs(q) * (entry[sid] * MULT + MR * st["F"] * MULT)
                                           if q < 0 else abs(q) * entry[sid] * MULT)
                            if ok:
                                daily[s.name].at[d] -= cost
                                open_pos[s.name] = dict(legs=legs, entry=d, entry_i=i,
                                                        entry_px=entry, last_px=dict(entry),
                                                        cur_px=dict(entry), cost_entry=cost,
                                                        fwd=float(st["F"]), margin=margin)
                    else:
                        cool[s.name] = i + cooldown
                # 到期了结（没被止盈止损提前平掉）
                elif any(d >= last_day.get(sid, d) for sid, _ in pos["legs"]):
                    close(pos, s, d, px_now, "EXPIRY")
                    del open_pos[s.name]
                continue

            # 空仓：冷却期内不开
            if cool.get(s.name, -1) >= i:
                continue
            try:
                if not s.gate(st):
                    continue
                legs = s.build(c, st)
            except Exception:
                legs = None
            if not legs:
                continue
            mult = float(s.size(st)) if s.size else 1.0
            if not np.isfinite(mult) or mult <= 0.05:
                continue
            legs = [(sid, q * mult) for sid, q in legs]
            entry, cost, margin = {}, 0.0, 0.0
            ok = True
            for sid, q in legs:
                if sid not in px.columns or not np.isfinite(px.at[d, sid]):
                    ok = False
                    break
                entry[sid] = float(px.at[d, sid])
                cost += abs(q) * (FEE_ + slip_ticks(strike_map.get(sid, 1), st["F"]) * TICK * MULT)
                margin += (abs(q) * (entry[sid] * MULT + MR * st["F"] * MULT)
                           if q < 0 else abs(q) * entry[sid] * MULT)
            if not ok:
                continue
            daily[s.name].at[d] -= cost
            open_pos[s.name] = dict(legs=legs, entry=d, entry_i=i, entry_px=entry,
                                    last_px=dict(entry), cur_px=dict(entry),
                                    cost_entry=cost, fwd=float(st["F"]), margin=margin)
    return dict(daily=pd.DataFrame(daily), trades=pd.DataFrame(trades))
