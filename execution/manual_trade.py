# -*- coding: utf-8 -*-
"""手动交易（给 C/S 终端「手动交易」页用）：报价 / 下单 / 撤单 / 持仓

设计原则
--------
1. **一定要慢**：每次下单都是「查报价 → 算价 → 过闸门 → 报单 → 等回报」，
   不做批量、不做自动循环，人点一次走一次。
2. **闸门在前**：交易时段、合约在柜台存在、价格偏离、手数上限、可用资金，
   有一条不满足就直接拒绝，且把原因原样返回给界面。
3. **留痕**：每笔下单/撤单都追加到 `execution/out/live/manual_trades.jsonl`。

用法（命令行也能直接下单，方便排障）
------------------------------------
    .venv\\Scripts\\python.exe -m execution.manual_trade quote ru2701
    .venv\\Scripts\\python.exe -m execution.manual_trade order ru2701 buy open 1 --type opponent
    .venv\\Scripts\\python.exe -m execution.manual_trade cancel ru2701
    .venv\\Scripts\\python.exe -m execution.manual_trade board
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
CFG = LIVE / "ctp.json"
ACCOUNT = LIVE / "ctp_account.json"
LIVE_JSON = LIVE / "ctp_account_live.json"
INSTR = LIVE / "instruments.csv"
AUDIT = LIVE / "manual_trades.jsonl"
BAD = 1e15

MAX_LOTS = 50               # 单笔手数上限
MAX_DEV = 0.10              # 限价单相对最新价的允许偏离
OFFSETS = {"open": "开仓", "close": "平仓", "closetoday": "平今", "closeyesterday": "平昨"}
PRICE_TYPES = {"limit": "限价", "opponent": "对手价", "last": "最新价",
               "queue": "排队价", "market": "市价(涨跌停)"}


def log(*a):
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


def cfg() -> dict:
    return json.loads(CFG.read_text(encoding="utf-8"))


def in_session(now: datetime | None = None) -> tuple[bool, str]:
    n = now or datetime.now()
    hm = n.hour * 60 + n.minute
    if n.weekday() >= 5:
        return False, "周末"
    if 9 * 60 + 15 <= hm <= 11 * 60 + 30:
        return True, "日盘"
    if 13 * 60 <= hm <= 15 * 60:
        return True, "日盘"
    if 21 * 60 <= hm <= 23 * 60 + 30:
        return True, "夜盘"
    return False, f"{n:%H:%M} 不在交易时段"


# ------------------------------------------------------------------ 合约表
_INSTR: dict[str, dict] | None = None


def instruments() -> dict[str, dict]:
    """柜台合约表（只留期货，未到期）。"""
    global _INSTR
    if _INSTR is not None:
        return _INSTR
    out: dict[str, dict] = {}
    try:
        with open(INSTR, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if str(r.get("ProductClass")) != "1":
                    continue
                inst = str(r.get("InstrumentID") or "")
                if not inst:
                    continue
                out[inst.upper()] = {
                    "instrument": inst,
                    "product": str(r.get("ProductID") or "").upper(),
                    "exchange": str(r.get("ExchangeID") or ""),
                    "tick": float(r.get("PriceTick") or 0) or 0.0,
                    "mult": float(r.get("VolumeMultiple") or 0) or 0.0,
                    "trading": str(r.get("IsTrading") or "") in ("1", "true", "True"),
                    "expire": str(r.get("ExpireDate") or ""),
                }
    except Exception:
        pass
    _INSTR = out
    return out


def find(instrument: str) -> dict | None:
    return instruments().get(str(instrument or "").upper())


def search(q: str, limit: int = 30) -> list[dict]:
    q = str(q or "").upper()
    rows = [v for k, v in instruments().items() if (q in k)]
    rows.sort(key=lambda x: (x["product"], x["expire"]))
    return rows[:limit]


# ------------------------------------------------------------------ 报价
def quote(instrument: str) -> dict:
    from .ctp_apply_plan import fetch_quotes
    q = fetch_quotes([instrument], cfg(), wait=6.0)
    return q.get(instrument) or {}


def _px(q: dict, side: str, ptype: str, limit: float | None, tick: float) -> tuple[float | None, str]:
    last, bid, ask = float(q.get("last") or 0), float(q.get("bid") or 0), float(q.get("ask") or 0)
    bid = 0 if bid >= BAD else bid
    ask = 0 if ask >= BAD else ask
    up = float(q.get("upper") or 0)
    lo = float(q.get("lower") or 0)
    t = tick or 0.0

    if ptype == "limit":
        if not limit or limit <= 0:
            return None, "限价单必须填价格"
        px = float(limit)
    elif ptype == "last":
        px = last
    elif ptype == "opponent":            # 对手价：买打卖一，卖打买一
        px = ask if side == "buy" else bid
    elif ptype == "queue":               # 排队价：买挂买一，卖挂卖一
        px = bid if side == "buy" else ask
    elif ptype == "market":              # 市价：用涨跌停价当"能成交的限价"
        px = up if side == "buy" else lo
    else:
        return None, f"未知价格类型 {ptype}"

    if not px or px <= 0:
        return None, "没有可用价格（盘口空/最新价为 0）"

    # 对手价/最新价：多给 1 跳保证成交
    if ptype in ("opponent", "last") and t:
        px = px + t if side == "buy" else px - t

    px = round(px, 6)
    if up and px > up:
        px = up
    if lo and px < lo:
        px = lo
    if not px or px <= 0:
        return None, "价格越界"
    return px, ""


def board() -> dict:
    """界面用的看板：持仓 + 挂单 + 资金（尽量读实时文件）。"""
    snap = {}
    for p in (LIVE_JSON, ACCOUNT):
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
            break
        except Exception:
            continue
    return {"ok": bool(snap), "ts": snap.get("ts"),
            "account": snap.get("account") or {}, "summary": snap.get("summary") or {},
            "positions": snap.get("positions") or [], "orders": snap.get("orders") or [],
            "trades": snap.get("trades") or [],
            "md": (snap.get("md") or {})}


# ------------------------------------------------------------------ 下单
def _audit(rec: dict) -> None:
    try:
        with open(AUDIT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _acct() -> dict:
    try:
        return json.loads(ACCOUNT.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve_close(inst: dict, side: str) -> tuple[str, str]:
    """平仓时按「平今/平昨」自动选 offset（上期所/能源中心必须区分）。"""
    ex = (inst.get("exchange") or "").upper()
    if ex not in ("SHFE", "INE"):
        return "close", ""
    want = "空" if side == "buy" else "多"          # 买平的是空单
    today = yd = 0
    for p in (_acct().get("positions") or []):
        if str(p.get("instrument", "")).upper() == inst["instrument"].upper()                 and str(p.get("direction")) == want:
            today = int(p.get("today") or 0)
            yd = int(p.get("yd_volume") or 0)
    if today and not yd:
        return "closetoday", f"（{inst['instrument']} 今仓 {today} 手）"
    if yd and not today:
        return "closeyesterday", f"（{inst['instrument']} 昨仓 {yd} 手）"
    if today and yd:
        return "closetoday", f"（今仓 {today} / 昨仓 {yd}，先平今）"
    return "closetoday", "（查不到持仓，先按平今试）"


def place(instrument: str, side: str, offset: str, volume: int,
          price_type: str = "opponent", price: float | None = None,
          confirm: bool = False, dry: bool = False, force: bool = False) -> dict:
    """下一笔单。返回 {ok, msg, price, detail...}；confirm=False 时只做校验不报单。"""
    inst = find(instrument)
    if not inst:
        return {"ok": False, "stage": "contract", "msg": f"{instrument} 不在柜台合约表里（先拉合约表）"}
    if not inst["trading"]:
        return {"ok": False, "stage": "contract", "msg": f"{instrument} 当前不可交易（IsTrading≠1）"}
    ok_sess, why = in_session()
    if not ok_sess and not (force and not confirm):
        return {"ok": False, "stage": "session", "msg": why}
    if side not in ("buy", "sell"):
        return {"ok": False, "stage": "param", "msg": "方向必须是 buy/sell"}
    if offset not in OFFSETS:
        return {"ok": False, "stage": "param", "msg": f"开平必须是 {list(OFFSETS)}"}
    volume = int(volume or 0)
    if volume <= 0 or volume > MAX_LOTS:
        return {"ok": False, "stage": "param", "msg": f"手数必须在 1~{MAX_LOTS}"}
    offset_note = ""
    if offset == "close":                       # 自动判平今/平昨
        offset, offset_note = _resolve_close(inst, side)

    q = quote(inst["instrument"])
    if not q:
        return {"ok": False, "stage": "quote", "msg": "拿不到盘口（行情口无 tick）"}
    px, err = _px(q, side, price_type, price, inst["tick"])
    if px is None:
        return {"ok": False, "stage": "price", "msg": err}

    last = float(q.get("last") or 0)
    if price_type == "limit" and last > 0:
        dev = px / last - 1
        if abs(dev) > MAX_DEV:
            return {"ok": False, "stage": "price",
                    "msg": f"限价 {px} 偏离最新价 {last} 达 {dev*100:+.1f}%（上限 {MAX_DEV*100:.0f}%）"}

    # 保证金粗算：只有开仓需要
    margin = px * inst["mult"] * volume * 0.15
    acct = _acct()
    avail = float((acct.get("account") or {}).get("available") or 0)
    if offset == "open" and avail and margin > avail:
        return {"ok": False, "stage": "margin",
                "msg": f"可用资金不足：需约 {margin:,.0f}，可用 {avail:,.0f}"}

    plan = {"instrument": inst["instrument"], "side": side, "offset": offset,
            "volume": volume, "price_type": price_type, "price": px,
            "quote": {"last": last, "bid": q.get("bid"), "ask": q.get("ask")},
            "margin_est": round(margin, 0), "available": avail}
    if dry or not confirm:
        return {"ok": True, "dry": True, "msg": "校验通过（未报单）", **plan}

    from .ctp_order_try import run as send
    c = cfg()
    t0 = time.time()
    r = send(c["trade_front"], c["broker_id"], c["investor"], c["password"],
             inst["instrument"], side, volume, px,
             appid=c.get("appid") or "", authcode=c.get("authcode") or "",
             wait=4.0, timeout=12.0, settle=True, offset=offset, no_cancel=True)
    rtn = r.get("rtn") or []
    trades = r.get("trade") or []
    filled = sum(int(x.get("volume") or 0) for x in trades)
    status = ""
    if rtn:
        status = str(rtn[-1].get("status") or "")
    ok = bool(r.get("order_sent")) and r.get("order_rc") == 0
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "kind": "place",
           "instrument": inst["instrument"], "side": side, "offset": offset,
           "volume": volume, "price": px, "price_type": price_type,
           "rc": r.get("order_rc"), "status": status, "filled": filled,
           "submit": r.get("insert"), "errors": r.get("api_errors") or [],
           "secs": round(time.time() - t0, 1)}
    _audit(rec)
    msg = (f"{OFFSETS.get(offset, offset)}{'买' if side == 'buy' else '卖'} "
           f"{inst['instrument']} {volume} 手 @ {px} → {status or r.get('insert') or '已提交'}"
           f"{f'（已成 {filled}）' if filled else ''}{offset_note}")
    return {"ok": ok, "msg": msg, **plan, "result": rec}


# ------------------------------------------------------------------ 撤单
def cancel(instrument: str | None = None) -> dict:
    """撤掉指定合约（或全部）未成交挂单。用一次独立会话，按 QryOrder 查到的原 session 撤。"""
    from openctp_ctp import tdapi as t

    c = cfg()
    flow = ROOT / "execution" / "out" / "_flow_manual_cancel"
    flow.mkdir(parents=True, exist_ok=True)
    ev = {"login": threading.Event(), "orders": threading.Event()}
    st = {"front": 0, "session": 0, "open": [], "done": [], "err": []}
    api = None

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = c["broker_id"], c["investor"], c["password"]
            api.ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last):
            if i and i.ErrorID:
                st["err"].append(f"login {i.ErrorID}:{i.ErrorMsg}")
                ev["login"].set()
                return
            st["front"], st["session"] = int(f.FrontID or 0), int(f.SessionID or 0)
            sc = t.CThostFtdcSettlementInfoConfirmField()
            sc.BrokerID, sc.InvestorID = c["broker_id"], c["investor"]
            api.ReqSettlementInfoConfirm(sc, 2)
            ev["login"].set()

        def OnRspSettlementInfoConfirm(self, f, i, n, last):
            q = t.CThostFtdcQryOrderField()
            q.BrokerID, q.InvestorID = c["broker_id"], c["investor"]
            api.ReqQryOrder(q, 3)

        def OnRspQryOrder(self, o, i, n, last):
            if o and not (i and i.ErrorID) and o.OrderStatus in ("1", "2", "3", "4"):
                if (not instrument) or o.InstrumentID.upper() == instrument.upper():
                    st["open"].append({"instrument": o.InstrumentID,
                                       "ref": o.OrderRef, "front": int(o.FrontID or 0),
                                       "session": int(o.SessionID or 0),
                                       "sys": (o.OrderSysID or "").strip(),
                                       "exchange": o.ExchangeID or ""})
            if last:
                ev["orders"].set()

        def OnRspOrderAction(self, f, i, n, last):
            st["done"].append("ok" if not (i and i.ErrorID) else f"{i.ErrorID}:{i.ErrorMsg}")

        def OnRspError(self, i, n, last):
            if i and i.ErrorID:
                st["err"].append(f"{i.ErrorID}:{i.ErrorMsg}")

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.SubscribePublicTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(c["trade_front"])
    api.Init()
    ok = ev["login"].wait(12) and ev["orders"].wait(10)
    if not ok:
        try:
            api.Release()
        except Exception:
            pass
        return {"ok": False, "msg": "登录/查询超时", "errors": st["err"]}

    for o in st["open"]:
        a = t.CThostFtdcInputOrderActionField()
        a.BrokerID, a.InvestorID = c["broker_id"], c["investor"]
        a.InstrumentID = o["instrument"]
        a.OrderRef = o["ref"]
        a.FrontID, a.SessionID = o["front"], o["session"]
        a.OrderSysID = o["sys"]
        a.ActionFlag = t.THOST_FTDC_AF_Delete
        try:
            api.ReqOrderAction(a, 9)
        except Exception as e:
            st["err"].append(str(e))
        time.sleep(0.4)

    time.sleep(1.5)
    try:
        api.Release()
    except Exception:
        pass
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "kind": "cancel",
           "instrument": instrument, "open": len(st["open"]), "done": st["done"],
           "errors": st["err"]}
    _audit(rec)
    return {"ok": True, "cancelled": len(st["open"]), "done": st["done"],
            "errors": st["err"], "msg": f"撤单 {len(st['open'])} 笔"}


# ------------------------------------------------------------------ CLI
def main() -> int:
    ap = argparse.ArgumentParser(prog="manual_trade", description="手动交易（报价/下单/撤单）")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("quote"); p.add_argument("instrument")
    p = sub.add_parser("order")
    p.add_argument("instrument"); p.add_argument("side", choices=["buy", "sell"])
    p.add_argument("offset", choices=list(OFFSETS))
    p.add_argument("volume", type=int)
    p.add_argument("--type", default="opponent", choices=list(PRICE_TYPES),
                   dest="ptype")
    p.add_argument("--price", type=float, default=None)
    p.add_argument("--yes", action="store_true", help="不传只做校验")
    p.add_argument("--force", action="store_true", help="非交易时段也做校验（不会真报）")
    p = sub.add_parser("cancel"); p.add_argument("instrument", nargs="?", default=None)
    sub.add_parser("board")
    p = sub.add_parser("search"); p.add_argument("q", nargs="?", default="")
    a = ap.parse_args()
    if not a.cmd:
        ap.print_help(); return 1
    if a.cmd == "quote":
        print(json.dumps(quote(a.instrument), ensure_ascii=False, indent=1))
    elif a.cmd == "order":
        r = place(a.instrument, a.side, a.offset, a.volume, a.ptype, a.price,
                  confirm=a.yes, force=a.force)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0 if r.get("ok") else 2
    elif a.cmd == "cancel":
        print(json.dumps(cancel(a.instrument), ensure_ascii=False, indent=1))
    elif a.cmd == "board":
        print(json.dumps(board(), ensure_ascii=False, indent=1)[:2000])
    elif a.cmd == "search":
        print(json.dumps(search(a.q), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
