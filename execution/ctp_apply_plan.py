# -*- coding: utf-8 -*-
"""按 plan_live.json 的清单去柜台报单（默认 dry-run，--yes 才真发）。

做的事
  1. （可选）先撤掉柜台上的未成交挂单，避免和新单搅在一起
  2. 行情口取盘口 → 把每笔单换算成「能成交的限价」（卖→买一价 - 2 跳，买→卖一价 + 2 跳）
  3. 交易口逐笔报单（间隔 0.7 秒避开 CTP 流控），每笔最多等 6 秒，没成交就撤掉
  4. 报完查一次资金/持仓/委托/成交，落 journal

用法
    :: 只看（打印每笔要报的价格）
    .venv\\Scripts\\python.exe -m execution.ctp_apply_plan

    :: 真报
    .venv\\Scripts\\python.exe -m execution.ctp_apply_plan --yes --cancel-open

产出
    execution/out/live/quotes_plan.json      报单前抓到的盘口
    execution/out/live/apply_<时间戳>.json    每笔的执行结果 + 报完的账户快照
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
CFG = LIVE / "ctp.json"
PLAN = LIVE / "plan_live.json"
QUOTES = LIVE / "quotes_plan.json"
MAIN_ADJ = ROOT / "db" / "tables" / "main_adj.parquet"
WAIT_FILL = 6.0


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 价格合理性闸门
_DB_CLOSE: dict[str, float] = {}


def db_close_map() -> dict:
    """库里最新收盘价：key = 品种(小写) → (合约, 收盘)。用于给仿真报价做体检。"""
    global _DB_CLOSE
    if _DB_CLOSE:
        return _DB_CLOSE
    try:
        import pandas as pd
        d = pd.read_parquet(ROOT / "db" / "tables" / "main_adj.parquet",
                            columns=["date", "prod", "main_contract", "price"])
        last = d.sort_values("date").groupby("prod").tail(1)
        for _, r in last.iterrows():
            try:
                _DB_CLOSE[str(r["prod"]).lower()] = float(r["price"])
            except Exception:
                pass
    except Exception:
        pass
    return _DB_CLOSE


def price_sanity(inst: str, price: float, tol: float = 0.08) -> tuple[bool, str]:
    """仿真报价 vs 库里最新收盘，偏离 > tol 就认为报价不可信。"""
    prod = re.sub(r"\d.*$", "", inst).lower()
    ref = db_close_map().get(prod)
    if not ref:
        return True, "库内无该品种，跳过校验"
    dev = price / ref - 1
    if abs(dev) > tol:
        return False, f"仿真 {price:,.1f} vs 库内 {ref:,.1f}（{dev*100:+.1f}%）—— 报价不可信"
    return True, f"偏离 {dev*100:+.1f}%"


# ------------------------------------------------------------------ 趋势方向
def trend_direction(prod: str, short=(20,), long=(60,)) -> str:
    """MA20 vs MA60：多头排列 → 买，否则 → 卖（数据来自 db/tables/main_adj.parquet）。"""
    try:
        import pandas as pd
        d = pd.read_parquet(MAIN_ADJ, columns=["date", "prod", "adj_close"])
        s = d[d["prod"] == prod.lower()].sort_values("date")
        if len(s) < max(long) + 2:
            return "卖"
        c = s["adj_close"].astype(float)
        return "买" if c.tail(short[0]).mean() > c.tail(long[0]).mean() else "卖"
    except Exception:
        return "卖"


# ------------------------------------------------------------------ 盘口
def fetch_quotes(codes, cfg, wait=12.0) -> dict:
    from openctp_ctp import mdapi as m
    flow = ROOT / "execution" / "out" / "_flow_apply_md"
    flow.mkdir(parents=True, exist_ok=True)
    ev = threading.Event()
    out = {}
    api = None

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            r = m.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = cfg["broker_id"], cfg["investor"], cfg["password"]
            api.ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last):
            if i and i.ErrorID:
                log(f"[apply] 行情登录失败 {i.ErrorID}:{i.ErrorMsg}")
                ev.set()
                return
            api.SubscribeMarketData([c.encode() for c in codes], len(codes))

        def OnRtnDepthMarketData(self, f):
            try:
                rec = {"last": float(f.LastPrice), "bid": float(f.BidPrice1), "ask": float(f.AskPrice1),
                       "upper": float(f.UpperLimitPrice), "lower": float(f.LowerLimitPrice),
                       "time": f.UpdateTime}
                if rec["last"] <= 0 and rec["bid"] >= 1e30 and rec["ask"] >= 1e30:
                    return
                out[f.InstrumentID] = rec
                ev.set()
            except Exception:
                pass

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.RegisterFront(cfg["md_front"])
    api.Init()
    t0 = time.time()
    while time.time() - t0 < wait:
        ev.wait(1.0)
        ev.clear()
        if len(out) >= len(codes) * 0.7:
            break
    try:
        api.Release()
    except Exception:
        pass
    return out


def make_price(direction: str, q: dict, tick: float) -> float | None:
    if not q:
        return None
    last, bid, ask = q.get("last") or 0, q.get("bid") or 0, q.get("ask") or 0
    up, lo = q.get("upper") or 0, q.get("lower") or 0
    has_bid, has_ask = bid < 1e30 and bid > 0, ask < 1e30 and ask > 0
    if direction == "卖":
        if has_bid:
            px = bid - 2 * tick
            px = min(px, bid)          # 不能比买一高，否则不成交
        elif last > 0:
            px = last - 2 * tick       # 没买盘：贴着最新价往下挂，别挂到跌停
        else:
            return None
    else:
        if has_ask:
            px = ask + 2 * tick
            px = max(px, ask)
        elif last > 0:
            px = last + 2 * tick
        else:
            return None
    if up > 0:
        px = min(px, up)
    if lo > 0:
        px = max(px, lo)
    return round(px, 6)


# ------------------------------------------------------------------ 报单
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctp_apply_plan")
    ap.add_argument("--plan", default=str(PLAN))
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--yes", action="store_true", help="不传就是 dry-run")
    ap.add_argument("--cancel-open", action="store_true", help="先撤掉柜台上的未成交挂单")
    ap.add_argument("--wait", type=float, default=WAIT_FILL)
    ap.add_argument("--slice", type=int, default=0, help="每笔最多多少手（0=不切）")
    ap.add_argument("--force", action="store_true", help="休市时也报（默认自动跳过）")
    ap.add_argument("--legs", default="", help="只执行某些腿，如 fut / fut,arb（默认全部）")
    a = ap.parse_args(argv)

    # 交易时段检查（11:30~13:30 午休、15:00 后收盘，报单不会成交）
    if not a.force:
        now = time.localtime()
        hm = now.tm_hour * 60 + now.tm_min
        in_session = (9 * 60 + 15 <= hm <= 11 * 60 + 30) or (13 * 60 <= hm <= 15 * 60)
        if not in_session:
            log(f"[apply] 现在 {now.tm_hour:02d}:{now.tm_min:02d} 不在交易时段（09:15-11:30 / 13:00-15:00），"
                f"报单不会成交；要强行报加 --force")
            return 0

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if not plan.get("legs"):
        log("[apply] plan_live.json 没有 legs")
        return 2

    # ---------- 组装 tickets（趋势腿方向按 MA20/MA60 定） ----------
    only = {x.strip() for x in a.legs.split(",") if x.strip()}
    tickets = []
    for leg, L in plan["legs"].items():
        if only and leg not in only:
            continue
        for o in (L.get("orders") or []):
            d = o.get("direction") or ""
            if "买" in d:
                side = "买"
            elif "卖" in d:
                side = "卖"
            else:
                side = trend_direction(re.sub(r"\d.*$", "", o["instrument"]))
            if leg == "fut":
                side = trend_direction(re.sub(r"\d.*$", "", o["instrument"]))
            tickets.append({"leg": leg, "instrument": o["instrument"], "side": side,
                            "lots": int(o["lots"]), "plan_price": o.get("price"),
                            "offset": str(o.get("offset") or "open")})
    if not tickets:
        log("[apply] 清单里没有可执行的单")
        return 2

    log(f"[apply] 计划 {len(tickets)} 笔：")
    for t in tickets:
        log(f"   {t['leg']:4s} {t['instrument']:14s} {t['side']} {t['lots']:>3d} 手"
            f"{'' if t.get('offset') in (None, 'open') else '  ' + t['offset']}")

    # ---------- 盘口 ----------
    codes = sorted({t["instrument"] for t in tickets})
    q = fetch_quotes(codes, cfg)
    QUOTES.write_text(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "quotes": q},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[apply] 盘口 {len(q)}/{len(codes)}")

    from openctp_ctp import tdapi as t
    book_ticks = {}
    try:
        import csv
        with open(LIVE / "instruments.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                book_ticks[r["InstrumentID"]] = float(r["PriceTick"] or 1)
    except Exception:
        pass

    for tk in tickets:
        tick = book_ticks.get(tk["instrument"], 1.0)
        tk["price"] = make_price(tk["side"], q.get(tk["instrument"]) or {}, tick)
        tk["tick"] = tick

    # 价格体检：仿真报价与真实市场偏离太大就不许下单
    for tk in tickets:
        ok, why = price_sanity(tk["instrument"], tk.get("price") or 0)
        tk["sane"], tk["sane_why"] = ok, why
    insane = [tk for tk in tickets if not tk.get("sane")]
    if insane:
        log("[apply] ⚠ 报价不可信，已拦截：")
        for tk in insane:
            log(f"   {tk['instrument']:14s} {tk['sane_why']}")
    tickets = [tk for tk in tickets if tk.get("sane")]

    bad = [tk for tk in tickets if not tk.get("price")]
    for tk in bad:
        log(f"[apply] ✗ {tk['instrument']} 没有盘口/无参考价，跳过")

    if not a.yes:
        log("\n[apply] dry-run（没发单）：")
        for tk in tickets:
            if tk.get("price"):
                log(f"   {tk['instrument']:14s} {tk['side']} {tk['lots']:>3d} 手 @ {tk['price']:.2f}"
                    f"   （计划价 {tk.get('plan_price')}）")
        log("\n[apply] 加 --yes 真报")
        return 0

    # ---------- 交易口 ----------
    flow = ROOT / "execution" / "out" / "_flow_apply_td"
    flow.mkdir(parents=True, exist_ok=True)
    api = None
    state = {"login": False, "day": "", "ref": 0, "open_orders": [], "rtn": {}, "trades": []}
    ev_login = threading.Event()
    ev_settle = threading.Event()
    ev_q = threading.Event()
    ev_pos = threading.Event()
    pending_cancel = list(state["open_orders"])

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = cfg["broker_id"], cfg["investor"], cfg["password"]
            api.ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last):
            if i and i.ErrorID:
                log(f"[apply] 登录失败 {i.ErrorID}:{i.ErrorMsg}")
                ev_login.set()
                return
            state["login"] = True
            state["day"] = f.TradingDay
            state["front_id"], state["session"] = int(f.FrontID or 0), int(f.SessionID or 0)
            log(f"[apply] 登录成功 day={f.TradingDay} FrontID={f.FrontID}")
            c = t.CThostFtdcSettlementInfoConfirmField()
            c.BrokerID, c.InvestorID = cfg["broker_id"], cfg["investor"]
            api.ReqSettlementInfoConfirm(c, 2)
            ev_login.set()

        def OnRspSettlementInfoConfirm(self, f, i, n, last):
            ev_settle.set()
            pq = t.CThostFtdcQryInvestorPositionField()
            pq.BrokerID, pq.InvestorID = cfg["broker_id"], cfg["investor"]
            api.ReqQryInvestorPosition(pq, 4)

        def OnRspQryInvestorPosition(self, p, i, n, last):
            if p and not (i and i.ErrorID) and int(p.Position or 0) > 0:
                sign = -1 if p.PosiDirection == "3" else 1
                state.setdefault("pos", {})
                state["pos"][p.InstrumentID] = state["pos"].get(p.InstrumentID, 0) + sign * int(p.Position)
            if last:
                ev_pos.set()
                qq = t.CThostFtdcQryOrderField()
                qq.BrokerID, qq.InvestorID = cfg["broker_id"], cfg["investor"]
                api.ReqQryOrder(qq, 3)

        def OnRspQryOrder(self, o, i, n, last):
            if o and not (i and i.ErrorID) and o.OrderStatus in ("1", "2", "3", "4"):
                state["open_orders"].append({"instrument": o.InstrumentID, "sys_id": (o.OrderSysID or "").strip(),
                                             "ref": o.OrderRef, "front": o.FrontID, "session": o.SessionID})
            if last:
                ev_q.set()

        def OnRtnOrder(self, o):
            st = state["rtn"].setdefault(o.OrderRef, {"status": "", "sys": (o.OrderSysID or "").strip(),
                                                      "traded": 0, "msg": o.StatusMsg})
            st["status"] = o.OrderStatus
            st["traded"] = int(o.VolumeTraded or 0)
            if o.OrderSysID:
                st["sys"] = (o.OrderSysID or "").strip()

        def OnRtnTrade(self, tr):
            state["trades"].append({"instrument": tr.InstrumentID, "price": float(tr.Price or 0),
                                    "volume": int(tr.Volume or 0), "time": tr.TradeTime,
                                    "id": (tr.TradeID or "").strip()})

        def OnRspError(self, i, n, last):
            if i and i.ErrorID:
                log(f"[apply] OnRspError {i.ErrorID}:{i.ErrorMsg}")

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(cfg["trade_front"])
    api.Init()
    ev_login.wait(15)
    if not state["login"]:
        log("[apply] 登录超时，退出")
        return 1

    # 先撤历史挂单
    if a.cancel_open:
        ev_q.wait(8)
        for o in state["open_orders"]:
            ca = t.CThostFtdcInputOrderActionField()
            ca.BrokerID, ca.InvestorID = cfg["broker_id"], cfg["investor"]
            ca.InstrumentID = o["instrument"]
            ca.OrderRef = o["ref"]
            ca.FrontID, ca.SessionID = o["front"], o["session"]
            ca.OrderSysID = o["sys_id"]
            ca.ActionFlag = t.THOST_FTDC_AF_Delete
            rc = api.ReqOrderAction(ca, 90)
            log(f"[apply] 撤旧挂单 {o['instrument']} sys={o['sys_id']} 返回码={rc}")
            time.sleep(0.6)

    ev_pos.wait(8)
    time.sleep(0.3)
    # 两种模式：
    #   A. 全是开仓单 → 把 tickets 当「目标净持仓」，按缺口报（默认，去重/幂等）
    #   B. 含平仓单（close/closetoday/closeyesterday）→ 把 tickets 当「实际报单手数」，直接报
    as_orders = any(str(tk.get("offset") or "open") != "open" for tk in tickets)
    if as_orders:
        log("[apply] 按报单手数直接报（含平仓，不做目标仓位换算）")
    target = {}
    for tk in tickets:
        sign = -1 if tk["side"] == "卖" else 1
        target[tk["instrument"]] = target.get(tk["instrument"], 0) + sign * int(tk["lots"])
    pos = state.get("pos") or {}
    gaps = {}
    if as_orders:
        for tk in tickets:
            gaps[tk["instrument"]] = (-1 if tk["side"] == "卖" else 1) * int(tk["lots"])
    else:
        for inst, tg in target.items():
            cur = pos.get(inst, 0)
            gaps[inst] = tg - cur
    log("[apply] 目标 vs 当前：" + "  ".join(f"{k} 目标{tg:+d} 当前{pos.get(k,0):+d} 差{gaps[k]:+d}"
                                             for k, tg in target.items() if gaps[k]))
    # 按缺口重排 tickets（同合约合并，分片报）
    if as_orders:
        # 含平仓：原样保留每张单（同合约可能同时有买/卖、平今/平昨）
        tickets = [t for t in tickets if t.get("price")]
    else:
        tickets = [{"leg": next((x["leg"] for x in tickets if x["instrument"] == k), "fut"),
                    "instrument": k, "side": "买" if gaps[k] > 0 else "卖",
                    "lots": abs(gaps[k]), "price": next((x["price"] for x in tickets if x["instrument"] == k), None),
                    "tick": next((x["tick"] for x in tickets if x["instrument"] == k), 1.0), "offset": "open"}
                   for k in target if gaps.get(k, 0) != 0]
    if not tickets:
        log("[apply] 已经配到目标仓位，不用再报")
        return 0

    # 分片：把大手数拆成小单，盘口薄也能一点点吃
    if a.slice and a.slice > 0:
        split = []
        for tk in tickets:
            n = tk["lots"]
            while n > 0:
                k = min(a.slice, n)
                split.append(dict(tk, lots=k))
                n -= k
        tickets = split
        log(f"[apply] 分片后 {len(tickets)} 笔（每笔 ≤{a.slice} 手）")

    # 逐笔报单
    results = []
    for idx, tk in enumerate([x for x in tickets if x.get("price")], start=1):
        state["ref"] += 1
        ref = f"{idx:06d}"
        r = t.CThostFtdcInputOrderField()
        r.BrokerID, r.InvestorID = cfg["broker_id"], cfg["investor"]
        r.InstrumentID = tk["instrument"]
        r.OrderRef = ref
        r.Direction = "0" if tk["side"] == "买" else "1"
        r.CombOffsetFlag = {"open": "0", "close": "1",
                            "closetoday": "3", "closeyesterday": "4"}.get(
            tk.get("offset") or "open", "0")
        r.CombHedgeFlag = "1"       # 投机
        r.OrderPriceType = t.THOST_FTDC_OPT_LimitPrice
        r.LimitPrice = float(tk["price"])
        r.VolumeTotalOriginal = int(tk["lots"])
        r.TimeCondition = t.THOST_FTDC_TC_GFD
        r.VolumeCondition = t.THOST_FTDC_VC_AV
        r.MinVolume = 1
        r.ContingentCondition = t.THOST_FTDC_CC_Immediately
        r.ForceCloseReason = t.THOST_FTDC_FCC_NotForceClose
        r.IsAutoSuspend = 0
        r.UserForceClose = 0
        rc = api.ReqOrderInsert(r, 100 + idx)
        log(f"[apply] #{idx} 报单 {tk['instrument']} {tk['side']} {tk['lots']} 手 @ {tk['price']:.2f}"
            f" 返回码={rc}")
        tk["rc"] = rc
        time.sleep(0.7)

    # 等成交
    t_end = time.time() + a.wait
    while time.time() < t_end:
        filled = sum(1 for tk in tickets if tk.get("rc") == 0 and
                     state["rtn"].get(f"{[x for x in tickets if x.get('price')].index(tk)+1:06d}", {}).get("status") == "0")
        if state["trades"] and filled >= len([x for x in tickets if x.get("rc") == 0]):
            break
        time.sleep(1.0)

    # 撤掉没成交的
    for idx, tk in enumerate([x for x in tickets if x.get("price")], start=1):
        st = state["rtn"].get(f"{idx:06d}") or {}
        if str(st.get("status")) in ("1", "2", "3", "4", "a", "None", ""):
            ca = t.CThostFtdcInputOrderActionField()
            ca.BrokerID, ca.InvestorID = cfg["broker_id"], cfg["investor"]
            ca.InstrumentID = tk["instrument"]
            ca.OrderRef = f"{idx:06d}"
            ca.FrontID, ca.SessionID = state.get("front_id", 0), state.get("session", 0)
            ca.OrderSysID = st.get("sys", "")
            ca.ActionFlag = t.THOST_FTDC_AF_Delete
            rc = api.ReqOrderAction(ca, 300 + idx)
            log(f"[apply] 撤未成交 {tk['instrument']} sys={st.get('sys')} 返回码={rc}")
            tk["cancel_rc"] = rc
            time.sleep(0.5)

    time.sleep(1.5)
    try:
        api.Release()
    except Exception:
        pass

    # ---------- journal ----------
    for idx, tk in enumerate([x for x in tickets if x.get("price")], start=1):
        st = state["rtn"].get(f"{idx:06d}") or {}
        tk["status"] = st.get("status", "")
        tk["status_cn"] = {"0": "全部成交", "1": "部分成交", "2": "部分成交", "3": "挂单中",
                           "4": "未成交", "5": "已撤单", "a": "未知"}.get(str(st.get("status")), st.get("status"))
        tk["traded"] = st.get("traded", 0)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "trading_day": state["day"],
           "tickets": tickets, "trades": state["trades"], "rtn": state["rtn"],
           "cancelled_old": state["open_orders"]}
    (LIVE / f"apply_{stamp}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    log("\n[apply] 结果：")
    for tk in tickets:
        if tk.get("price"):
            log(f"   {tk['instrument']:14s} {tk['side']} {tk['lots']:>3d} 手 @ {tk['price']:.2f}  "
                f"{tk.get('status_cn') or '无回报'}  成交 {tk.get('traded', 0)}")
        else:
            log(f"   {tk['instrument']:14s} 跳过（无盘口）")
    if state["trades"]:
        log(f"[apply] 成交 {len(state['trades'])} 笔：" + "；".join(
            f"{x['instrument']} {x['volume']}@{x['price']}" for x in state["trades"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
