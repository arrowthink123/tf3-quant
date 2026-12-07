"""海龟 CTA（20 商品）→ 无限易 pythonGO 期货报单

规则（与 `v4/lab/106_turtle_params.py` 一致）
------------------------------------------------
入场：收盘突破前 15 日高/低 → 次日开盘入场（多头/空头）
出场：收盘反向突破 15 日通道 → 次日开盘出场
止损：入场价 ± 2.0N（N = ATR20）
仓位：1 Unit 风险 = 权益 × 0.5% / (2N × 合约乘数)

输出（`tf3.orders.v1`，期货腿 cp=None，策略侧按产品+到期月反查真实合约）
------------------------------------------------
    execution/out/live/orders_turtle_<trade_date>.json        pythonGO 读这个
    execution/out/live/orders_manifest_turtle_<trade_date>.csv 人工复核
    execution/out/turtle/turtle_signals_<signal_date>.csv     信号明细
    execution/out/turtle/turtle_state_<signal_date>.json      下一日对齐用的持仓

用法
------------------------------------------------
    :: 全量 20 品种，1000 万权益，按 0.5% 风险算手数
    .venv\\Scripts\\python.exe -m execution.turtle_live --trade-date 2026-11-24 --equity 10000000

    :: 仿真小额：每品种固定 1 手，只放 5 个品种
    .venv\\Scripts\\python.exe -m execution.turtle_live --trade-date 2026-11-24 --fixed-lots 1 --max-products 5

    :: 只出信号不写报单（先看今天该做什么）
    .venv\\Scripts\\python.exe -m execution.turtle_live --dry

注意
------------------------------------------------
1. 信号用的是 tf3 库里的日线（收盘后跑，次日开盘执行）；库数据有滞后时脚本会告警。
2. 这是「按目标持仓对齐」的报单：脚本拿 `turtle_state_<date>.json` 里的持仓和目标比，
   只发差异（开/平/反手）。第一次跑 = 建仓，腿会比较多。
3. 不做金字塔加仓（研究结论：加仓不改善 Calmar）、不做主力换月（到期前手动滚）。
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .live_bridge import OUT_LIVE, prod_meta

OUT_TURTLE = C.OUT / "turtle"
OUT_TURTLE.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 参数
ENTRY_N = 15          # 入场通道
EXIT_N = 15           # 出场通道
STOP_N = 2.0          # 止损倍数（×N）
RISK_PCT = 0.005      # 单 Unit 风险预算

# 20 个品种 = 稳健前 20（去掉 WR 流动性不合格、FG 参数不稳健）+ PL、AU
PRODUCTS = [
    "HC", "RB", "AL", "CU", "J", "SC", "P", "RU", "TA",          # 核心 9
    "SA", "CF", "Y",                                            # 可用 3
    "LC", "BZ", "EC", "BR", "LH", "AO",                         # 观察 6（上市短）
    "PL", "AU",                                                 # 补位 2
]

# 保证金率（拿不到就按 12%）
MARGIN_RATE_FALLBACK = 0.12
_SPECS_CSV = Path(__file__).resolve().parents[1] / "报告归档_20261122x_海龟品种排序" / "contract_specs_top20.csv"


# ------------------------------------------------------------------ 数据
def load_panels(start: str = "2005-01-01") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """实价主力连续面板（来自 main_sina，**未做复权**，可直接当报单参考价）。

    为什么不用 wide_long_clean：那是回测用的复权指数（RB 只有 1261），
    价格水平和 ATR 都不是真实合约单位，不能拿来算手数和报单。
    """
    s = pd.read_parquet(C.DB / "main_sina.parquet",
                        columns=["date", "prod", "open", "high", "low", "close", "oi"])
    s["prod"] = s["prod"].astype(str).str.upper()
    s = s[s["date"] >= pd.Timestamp(start)]
    out = {}
    for col in ("close", "open", "high", "low", "oi"):
        out[col] = s.pivot_table(index="date", columns="prod", values=col)
    c = out["close"].sort_index()
    return c, out["open"].reindex_like(c), out["high"].reindex_like(c), \
        out["low"].reindex_like(c), out["oi"].reindex_like(c)


def atr(high, low, close, n=20):
    tr = pd.concat([high - low, (high - close.shift()).abs(),
                    (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def margin_rates() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        d = pd.read_csv(_SPECS_CSV)
        for r in d.itertuples(index=False):
            out[str(r.prod).upper()] = float(r.margin_rate)
    except Exception:
        pass
    return out


def main_contracts(signal_date: pd.Timestamp) -> dict[str, dict]:
    """每个品种在信号日的真实主力合约（按持仓量最大）；库里没有的返回空，交给启发式。"""
    out: dict[str, dict] = {}
    # 1) main_adj（含 SHFE/INE/CFFEX 主力合约号）
    try:
        m = pd.read_parquet(C.DB / "main_adj.parquet",
                            columns=["date", "prod", "main_contract", "oi"])
        m["prod"] = m["prod"].astype(str).str.upper()
        m = m[(m["date"] <= signal_date) & m["main_contract"].notna()]
        if not m.empty:
            last = m["date"].max()
            for r in m[m["date"] == last].itertuples(index=False):
                code = str(r.main_contract)
                ym = re_month(code)
                if ym:
                    out[str(r.prod)] = {"contract": code, "yyyymm": ym,
                                        "oi": float(r.oi or 0), "date": last, "src": "main_adj"}
    except Exception as e:
        print(f"[警告] main_adj 读取失败: {e}")

    # 2) futures_daily（合约级，补 main_adj 没的品种）
    try:
        f = pd.read_parquet(C.DB / "futures_daily.parquet",
                            columns=["date", "prod", "yyyymm", "contract", "close", "oi", "mult"])
        f["prod"] = f["prod"].astype(str).str.upper()
        f = f[f["date"] <= signal_date]
        if not f.empty:
            last = f["date"].max()
            for prod, sub in f[f["date"] == last].sort_values("oi").groupby("prod"):
                k = str(prod)
                if k in out:
                    continue
                r = sub.iloc[-1]
                out[k] = {"contract": str(r["contract"]), "yyyymm": str(int(r["yyyymm"])),
                          "close": float(r["close"]), "mult": float(r["mult"] or 0),
                          "oi": float(r["oi"] or 0), "date": last, "src": "futures_daily"}
    except Exception as e:
        print(f"[警告] futures_daily 读取失败: {e}")
    return out


CYCLE = (1, 5, 9)      # 农产品/化工常见主力月：1/5/9


def guess_contract(prod: str, exch: str, sig_date: pd.Timestamp) -> tuple[str, str]:
    """库里没有合约级数据时，按 1/5/9 月推算下一个主力段（成交所在月）。"""
    y, m = sig_date.year, sig_date.month
    yy, mm = y, m
    for add in range(0, 15):
        yy = y + (m - 1 + add) // 12
        mm = (m - 1 + add) % 12 + 1
        if mm in CYCLE and (datetime(yy, mm, 15) - sig_date.to_pydatetime()).days >= 20:
            break
    yyyymm = f"{yy}{mm:02d}"
    if exch == "CZCE":
        return f"{prod}{yyyymm[-3:]}", yyyymm
    return f"{prod.lower()}{yyyymm[2:]}", yyyymm


def re_month(code: str) -> str | None:
    """'rb2701' / 'TA701' / '202701' -> '202701'"""
    d = "".join(ch for ch in str(code) if ch.isdigit())
    if len(d) == 6:
        return d
    if len(d) == 4:
        return "20" + d
    if len(d) == 3:
        y = 2020 + int(d[0])          # 郑商所 3 位月份：601 -> 202601
        return f"{y}{int(d[1:]):02d}"
    return None


# ------------------------------------------------------------------ 信号
def turtle_state(close: pd.Series, open_: pd.Series, high: pd.Series, low: pd.Series,
                 entry_n=ENTRY_N, exit_n=EXIT_N, stop_n=STOP_N, mult=10.0,
                 risk_money=5000.0) -> dict:
    """从头跑一遍海龟状态机，返回最后一根 K 线收盘后的状态。"""
    c, o, h, l = close.values, open_.values, high.values, low.values
    n = atr(high, low, close, 20).shift(1).values
    hi = high.rolling(entry_n).max().shift(1).values
    lo = low.rolling(entry_n).min().shift(1).values
    xe = low.rolling(exit_n).min().shift(1).values
    xe2 = high.rolling(exit_n).max().shift(1).values

    pos = 0
    entry = stop = 0.0
    N0 = np.nan
    qty = 0.0
    last_action, last_action_date = "flat", None

    for i in range(1, len(c)):
        if not (np.isfinite(c[i]) and np.isfinite(o[i])):
            continue
        dt = close.index[i]
        start = pos
        if pos != 0:
            if pos > 0 and np.isfinite(l[i]) and l[i] <= stop:
                pos = 0
                last_action, last_action_date = "stop_long", dt
            elif pos < 0 and np.isfinite(h[i]) and h[i] >= stop:
                pos = 0
                last_action, last_action_date = "stop_short", dt
            else:
                ex = False
                if pos > 0 and np.isfinite(xe[i - 1]) and c[i - 1] < xe[i - 1]:
                    ex = True
                if pos < 0 and np.isfinite(xe2[i - 1]) and c[i - 1] > xe2[i - 1]:
                    ex = True
                if ex:
                    last_action = "exit_long" if pos > 0 else "exit_short"
                    last_action_date = dt
                    pos = 0
        if pos == 0 and start == 0:
            if np.isfinite(hi[i - 1]) and np.isfinite(lo[i - 1]) and np.isfinite(n[i - 1]) and n[i - 1] > 0:
                if c[i - 1] > hi[i - 1]:
                    pos, entry, N0 = 1, float(o[i]), float(n[i - 1])
                    stop = entry - stop_n * N0
                    qty = risk_money / (stop_n * N0 * mult) if mult else 0
                    last_action, last_action_date = "breakout_long", dt
                elif c[i - 1] < lo[i - 1]:
                    pos, entry, N0 = -1, float(o[i]), float(n[i - 1])
                    stop = entry + stop_n * N0
                    qty = risk_money / (stop_n * N0 * mult) if mult else 0
                    last_action, last_action_date = "breakout_short", dt

    i = len(c) - 1
    return {
        "pos": pos,
        "entry": float(entry),
        "stop": float(stop),
        "N": float(N0) if np.isfinite(N0) else None,
        "qty": float(qty),
        "hi": float(hi[i]) if np.isfinite(hi[i]) else None,
        "lo": float(lo[i]) if np.isfinite(lo[i]) else None,
        "xe": float(xe[i]) if np.isfinite(xe[i]) else None,
        "xe2": float(xe2[i]) if np.isfinite(xe2[i]) else None,
        "last_action": last_action,
        "last_action_date": str(pd.Timestamp(last_action_date).date()) if last_action_date is not None else None,
        "bar_close": float(c[i]),
    }


def next_target(st: dict) -> tuple[int, str]:
    """根据最后状态给出「下一交易日」应持有的方向。"""
    pos, c = st["pos"], st["bar_close"]
    if pos == 0:
        if st["hi"] is not None and c > st["hi"]:
            return 1, "breakout_long"
        if st["lo"] is not None and c < st["lo"]:
            return -1, "breakout_short"
        return 0, "flat"
    if pos > 0 and st["xe"] is not None and c < st["xe"]:
        return 0, "exit_long"
    if pos < 0 and st["xe2"] is not None and c > st["xe2"]:
        return 0, "exit_short"
    return pos, "hold"


# ------------------------------------------------------------------ 报单
def make_leg(prod: str, contract: str, yyyymm: str, direction: str, offset: str,
             volume: int, price: float, tick: float, mult: float, leg_no: int = 1) -> dict:
    yy = yyyymm[2:]
    ex = prod_meta().get(prod, {}).get("exchange", "?")
    if ex in ("SHFE", "INE"):
        hint = f"{prod.lower()}{yy}"
    elif ex == "CZCE":
        hint = f"{prod.upper()}{yy[-3:]}"
    else:
        hint = f"{prod.lower()}{yy}"
    return {
        "leg": leg_no, "prod": prod, "exchange": ex, "yyyymm": yyyymm,
        "cp": None, "strike": None,
        "direction": direction, "offset": offset, "volume": int(volume),
        "ref_price": round(float(price), 4),
        "tick": float(tick or 0), "mult": float(mult or 0),
        "instrument_hint": hint, "expiry": None, "dte": None,
    }


def write_manifest(payload: dict, path: Path) -> None:
    rows = []
    for g in payload["groups"]:
        for l in g["legs"]:
            rows.append({
                "group": g["group_id"], "prod": l["prod"], "contract": l["instrument_hint"],
                "dir": l["direction"], "offset": l["offset"], "volume": l["volume"],
                "ref": l["ref_price"], "est_margin": g.get("est_margin"),
            })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="海龟 CTA 20 品种 → pythonGO 期货报单")
    ap.add_argument("--trade-date", default=None, help="成交日（默认信号日下一交易日）")
    ap.add_argument("--equity", type=float, default=10_000_000, help="账户权益（算手数用）")
    ap.add_argument("--risk", type=float, default=RISK_PCT, help="单 Unit 风险占权益比例")
    ap.add_argument("--entry", type=int, default=ENTRY_N)
    ap.add_argument("--exit", type=int, default=EXIT_N)
    ap.add_argument("--stop-n", type=float, default=STOP_N)
    ap.add_argument("--fixed-lots", type=int, default=0, help="固定每品种手数（>0 时不按风险算）")
    ap.add_argument("--min-lots", type=int, default=0, help="风险手数不足时是否至少 1 手（0=跳过）")
    ap.add_argument("--max-lots", type=int, default=20, help="单品种手数上限")
    ap.add_argument("--max-margin-pct", type=float, default=0.10,
                    help="单品种保证金上限/权益（默认 10%）")
    ap.add_argument("--max-products", type=int, default=0, help="最多几个品种（0=全部）")
    ap.add_argument("--only", default="", help="只做这些品种，逗号分隔")
    ap.add_argument("--state", default="", help="持仓快照 json（默认自动取最新 turtle_state_*.json）")
    ap.add_argument("--margin-budget", type=float, default=0.5, help="保证金上限/权益")
    ap.add_argument("--dry", action="store_true", help="只打印信号，不写报单")
    ap.add_argument("--channel", default="simnow",
                    help="通道名（simnow=无限易/pythonGO，ctp=直连）；决定持仓与报单文件名")
    args = ap.parse_args()

    prods = [p.strip().upper() for p in args.only.split(",") if p.strip()] or PRODUCTS
    if args.max_products:
        prods = prods[:args.max_products]

    print("[数据] 读取宽表面板 ...")
    close, open_, high, low, oi = load_panels()
    sig_date = close.index.max()
    print(f"[数据] 最新一根日线：{sig_date.date()}（{len(close.columns)} 品种）")
    stale = (pd.Timestamp.now().normalize() - sig_date).days
    if stale > 5:
        print(f"[警告] 库数据滞后 {stale} 天，信号是 {sig_date.date()} 的，"
              f"按次日开盘执行前请确认行情已更新")

    trade_date = args.trade_date or str((sig_date + pd.Timedelta(days=1)).date())
    mrates = margin_rates()
    mains = main_contracts(sig_date)
    meta = prod_meta()

    # 当前持仓（真相文件，只由 postclose 按成交回报改写）
    state_path = Path(args.state) if args.state else None
    channel = re.sub(r"[^0-9a-zA-Z_]", "", args.channel or "simnow")
    if state_path is None:
        p = OUT_TURTLE / f"turtle_positions_{channel}.json"
        state_path = p if p.exists() else None
    # 只用「真实持仓」文件；turtle_state_*.json 是目标快照，不能当持仓用

    prev = {}
    if state_path and state_path.exists():
        prev = json.loads(state_path.read_text(encoding="utf-8")).get("positions", {})
        print(f"[持仓] 基准 {state_path.name}（{len(prev)} 个品种）")
    else:
        print("[持仓] 没有持仓文件 → 按空仓处理（本次=建仓）")

    rows, legs_all = [], []
    margin_total = 0.0
    for prod in prods:
        if prod not in close.columns:
            print(f"[跳过] {prod} 不在面板里")
            continue
        m = mains.get(prod)
        if not m:
            exch = meta.get(prod, {}).get("exchange", "?")
            code, yyyymm = guess_contract(prod, exch, sig_date)
            m = {"contract": code, "yyyymm": yyyymm, "oi": 0.0, "date": sig_date,
                 "src": "guess"}
            print(f"[合约] {prod} 库里没有合约级数据，按 1/5/9 月推算 {code}")
        if pd.Timestamp(m["date"]) < sig_date - pd.Timedelta(days=7):
            print(f"[跳过] {prod} 合约数据停在 {pd.Timestamp(m['date']).date()}")
            continue
        c = close[prod].dropna()
        if c.empty or c.index.max() < sig_date - pd.Timedelta(days=7):
            print(f"[跳过] {prod} 日线断档（最后 {c.index.max().date() if len(c) else '-'}）")
            continue
        o = open_[prod].reindex(c.index)
        h = high[prod].reindex(c.index)
        lo_ = low[prod].reindex(c.index)

        mult = float(meta.get(prod, {}).get("mult") or m.get("mult") or 0)
        if mult <= 0:
            print(f"[跳过] {prod} 乘数未知")
            continue
        price = float(c.iloc[-1])
        mr = mrates.get(prod, MARGIN_RATE_FALLBACK)
        risk_money = args.equity * args.risk
        st = turtle_state(c, o, h, lo_, args.entry, args.exit, args.stop_n,
                          mult=mult, risk_money=risk_money)
        tgt, why = next_target(st)

        if args.fixed_lots:
            lots = args.fixed_lots
        else:
            lots = int(round(risk_money / max(1e-9, args.stop_n * (st["N"] or 0) * mult))) if st["N"] else 0
            lots = min(max(lots, args.min_lots), args.max_lots)
            # 单品种保证金上限（避免 CU/AU 这种一手几十万的把预算吃光）
            cap_lots = int(args.equity * args.max_margin_pct / max(1e-9, price * mult * mr))
            if cap_lots > 0:
                lots = min(lots, cap_lots)
        if tgt != 0 and lots <= 0:
            why += "·手数不足跳过"
            tgt = 0

        hold = prev.get(prod, {})
        cur = int(hold.get("pos", 0) or 0)
        cur_lots = int(hold.get("lots", 0) or 0)

        # 主力换月：旧合约还在持仓、今天的主力换了 → 先平旧、再开新
        # 注意：库里是 hc202701，报单 hint 是 hc2701，按「年月」比，不能按字符串比
        old_c = str(hold.get("contract") or "")
        old_ym = re_month(old_c) if old_c else None
        roll = bool(cur and old_c and old_ym and old_ym != m["yyyymm"])

        need_margin = price * mult * mr * lots

        action = "hold"
        legs = []
        if roll:
            legs.append(make_leg(prod, old_c, re_month(old_c) or m["yyyymm"],
                                 "sell" if cur > 0 else "buy", "close", cur_lots or 1,
                                 price, meta.get(prod, {}).get("tick", 0), mult, 1))
            action = f"roll_to_{m['contract']}"
            cur, cur_lots = 0, 0

        if not roll:
            if tgt == cur:
                action = "hold" if tgt != 0 else "flat"
            elif cur == 0:
                legs.append(make_leg(prod, m["contract"], m["yyyymm"],
                                     "buy" if tgt > 0 else "sell", "open", lots,
                                     price, meta.get(prod, {}).get("tick", 0), mult))
                action = f"open_{'long' if tgt > 0 else 'short'}"
            elif tgt == 0:
                legs.append(make_leg(prod, m["contract"], m["yyyymm"],
                                     "sell" if cur > 0 else "buy", "close", cur_lots or 1,
                                     price, meta.get(prod, {}).get("tick", 0), mult))
                action = "close"
            else:  # 反手
                legs.append(make_leg(prod, m["contract"], m["yyyymm"],
                                     "sell" if cur > 0 else "buy", "close", cur_lots or 1,
                                     price, meta.get(prod, {}).get("tick", 0), mult, 1))
                legs.append(make_leg(prod, m["contract"], m["yyyymm"],
                                     "buy" if tgt > 0 else "sell", "open", lots,
                                     price, meta.get(prod, {}).get("tick", 0), mult, 2))
                action = f"flip_{'long' if tgt > 0 else 'short'}"
        elif tgt != 0:                     # 换月后重新开仓
            legs.append(make_leg(prod, m["contract"], m["yyyymm"],
                                 "buy" if tgt > 0 else "sell", "open", lots,
                                 price, meta.get(prod, {}).get("tick", 0), mult, 2))

        if legs:
            margin_total += need_margin

        rows.append({
            "prod": prod, "contract": m["contract"], "close": price,
            "N": round(st["N"], 4) if st["N"] else None,
            "pos_now": cur, "pos_target": tgt, "action": action,
            "why": why, "last_action": st["last_action"],
            "lots": lots, "lots_now": cur_lots,
            "stop": round(st["stop"], 2) if st["stop"] else None,
            "entry": round(st["entry"], 2) if st["entry"] else None,
            "hi_break": round(st["hi"], 2) if st["hi"] else None,
            "lo_break": round(st["lo"], 2) if st["lo"] else None,
            "margin": round(need_margin, 0),
            "signal_date": str(sig_date.date()),
        })
        if legs:
            legs_all.append({
                "group_id": f"turtle|{prod}|{m['contract']}",
                "book": "turtle", "product": prod,
                "kind": f"海龟{args.entry}/{args.exit}/2N",
                "tid": None, "action": "open" if legs[0]["offset"] == "open" else "close",
                "all_or_none": False,
                "est_margin": round(need_margin, 2),
                "dte": None, "expiry": None,
                "note": f"{prod} {action}（{why}）",
                "legs": legs,
            })

    sig_df = pd.DataFrame(rows)
    print("\n" + sig_df.to_string(index=False) if len(sig_df) else "[空] 没有可用品种")

    if len(sig_df):
        sig_csv = OUT_TURTLE / f"turtle_signals_{sig_date.date()}.csv"
        sig_df.to_csv(sig_csv, index=False, encoding="utf-8-sig")
        print(f"\n[信号] {sig_csv}")

    equity = args.equity
    print(f"\n[汇总] 需要下单 {len(legs_all)} 组 / "
          f"{sum(len(g['legs']) for g in legs_all)} 腿；新增保证金约 {margin_total:,.0f} "
          f"({margin_total / equity:.1%} 权益, 上限 {args.margin_budget:.0%})")
    if margin_total > equity * args.margin_budget:
        print(f"[警告] 保证金超预算：建议 --max-products 或 --fixed-lots 1 先小规模跑")

    if args.dry or not legs_all:
        return 0

    payload = {
        "schema": "tf3.orders.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "signal_date": str(sig_date.date()),
        "trade_date": trade_date,
        "env": {"client": "InfiniTrader / PythonGO", "venue": "SimNow 或 CTP 仿真",
                "demo": False, "book": "turtle"},
        "policy": {"dry_run": False, "serial": True, "chase": True, "chase_ticks": 1,
                   "max_chase": 3, "tick_timeout_sec": 60, "close_before_dte": 7,
                   "all_or_none_default": False},
        "stats": {"groups": len(legs_all),
                  "legs": sum(len(g["legs"]) for g in legs_all),
                  "est_margin": round(margin_total, 2)},
        "groups": legs_all,
    }
    out = OUT_LIVE / f"orders_turtle_{channel}_{trade_date}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    man = OUT_LIVE / f"orders_manifest_turtle_{channel}_{trade_date}.csv"
    write_manifest(payload, man)
    print(f"[报单] {out}\n[清单] {man}")

    # 下一日基准持仓（按目标算，成交后以实际回报为准）
    # 注意：--max-products/--only 只跑了一部分品种时，其余品种沿用上一版状态
    newpos = dict(prev)
    for r in rows:
        if r["pos_target"] == 0:
            newpos.pop(r["prod"], None)
        else:
            newpos[r["prod"]] = {"pos": int(r["pos_target"]), "lots": int(r["lots"]),
                                  "contract": r["contract"],
                                  "entry": r["entry"], "stop": r["stop"], "N": r["N"]}
    st_out = OUT_TURTLE / f"turtle_state_{sig_date.date()}_{channel}.json"
    st_out.write_text(json.dumps({"as_of": str(sig_date.date()), "trade_date": trade_date,
                                  "partial": len(prods) < len(PRODUCTS),
                                  "positions": newpos}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"[持仓] {st_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
