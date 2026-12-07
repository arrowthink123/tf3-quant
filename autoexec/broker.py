"""broker：下单通道的三种实现，同一个接口。

    PaperBroker      tick 撮合（真实盘口 + 手续费），用于自建系统的主战场/回放
    BridgeBroker     写 orders_<date>.json 给无限易 pythonGO，再回收 exec_state/fills
    CtpTraderBroker  openctp_ctp 交易前置（需券商 AppID/AuthCode/授权 IP；拿不到就报错退出）

统一接口
--------
    place(leg) -> order_id | None     limit 价已在 leg['limit'] 里
    cancel(order_id)
    advance(now) -> list[fill]       主循环每次 tick 调一次，返回新成交
    account() -> dict                equity/balance/pre_balance/close_profit/...
    positions() -> dict[str, dict]   instrument -> qty/avg/mark
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .feed import QuoteBook

try:                                  # 只在 execution 包可用时需要
    from execution import config as C
    REG = C.REG
except Exception:                     # pragma: no cover - 自测时也能跑
    REG = {"MO": ("CFFEX", "", 100, 0.2, 15.0, 0.12), "IO": ("CFFEX", "", 100, 0.2, 15.0, 0.12),
           "HO": ("CFFEX", "", 100, 0.2, 15.0, 0.12)}


def _reg(prod: str):
    return REG.get(prod.upper(), (None, "", 100, 0.2, 15.0, 0.12))


@dataclass
class Order:
    order_id: str
    instrument: str
    prod: str
    direction: str            # buy / sell
    offset: str               # open / close
    volume: int
    limit: float
    filled: int = 0
    avg_price: float = 0.0
    status: str = "working"   # working / filled / cancelled / rejected
    ts: datetime = field(default_factory=datetime.now)
    msg: str = ""

    @property
    def remaining(self) -> int:
        return max(0, self.volume - self.filled)


class Broker:
    name = "base"

    def place(self, leg: dict) -> str | None:
        raise NotImplementedError

    def cancel(self, order_id: str) -> None:
        raise NotImplementedError

    def advance(self, now: float | None = None) -> list[dict]:
        return []

    def account(self) -> dict:
        return {}

    def positions(self) -> dict[str, dict]:
        return {}

    def close(self) -> None:
        pass


# ================================================================ 纸面撮合
class PaperBroker(Broker):
    """按真实盘口撮合：卖单打到买一、买单打到卖一，成交量受盘口挂单量限制。

    成本口径与 `execution/config.py` 的 REG 一致：手续费=元/手，期权乘数=mult。
    没有滑点参数——滑点就是「吃对手价」本身（比回测的 tick 滑点更保守）。
    """

    name = "paper"

    def __init__(self, book: QuoteBook, equity0: float = 10_000_000.0,
                 fee_scale: float = 1.0, volume_limit: bool = True,
                 verbose: bool = True) -> None:
        self.book = book
        self.equity0 = float(equity0)
        self.fee_scale = float(fee_scale)
        self.volume_limit = bool(volume_limit)
        self.verbose = verbose
        self.orders: dict[str, Order] = {}
        self.fills: list[dict] = []
        self.pos: dict[str, dict] = {}      # instrument -> qty/avg/mult/prod
        self.realized = 0.0
        self.fees = 0.0
        self.margin_used = 0.0
        self._seq = 0
        self._lock = threading.RLock()
        self._advance_n = 0

    # ---------------------------------------------------------- 下单
    def place(self, leg: dict) -> str:
        with self._lock:
            self._seq += 1
            oid = f"P{self._seq:05d}"
            o = Order(order_id=oid, instrument=leg["instrument"],
                      prod=str(leg.get("prod") or leg["instrument"][:2]).upper(),
                      direction=leg["direction"], offset=leg.get("offset", "open"),
                      volume=int(leg["volume"]), limit=float(leg["limit"]))
            if o.volume <= 0:
                o.status = "rejected"
                o.msg = "volume<=0"
            self.orders[oid] = o
            if self.verbose:
                print(f"[paper] 报单 {oid} {o.instrument} {o.direction} {o.volume}手 "
                      f"@{o.limit:g}", flush=True)
            return oid

    def cancel(self, order_id: str) -> None:
        with self._lock:
            o = self.orders.get(order_id)
            if o and o.status == "working":
                o.status = "cancelled"

    # ---------------------------------------------------------- 撮合
    def advance(self, now: float | None = None) -> list[dict]:
        out: list[dict] = []
        with self._lock:
            self._advance_n += 1
            for o in self.orders.values():
                if o.status != "working" or o.remaining <= 0:
                    continue
                q = self.book.get(o.instrument)
                if q is None or not q.tradable:
                    continue
                # 卖：吃买一；买：吃卖一。价格必须穿过限价
                if o.direction == "sell":
                    if q.bid < o.limit - 1e-9:
                        continue
                    px, avail = q.bid, q.bid_vol
                else:
                    if q.ask > o.limit + 1e-9:
                        continue
                    px, avail = q.ask, q.ask_vol
                qty = o.remaining
                if self.volume_limit:
                    qty = min(qty, max(0, int(avail)))
                if qty <= 0:
                    continue
                self._fill(o, qty, px)
                out.append(dict(order_id=o.order_id, instrument=o.instrument,
                                direction=o.direction, offset=o.offset, price=px,
                                volume=qty, prod=o.prod, ts=datetime.now().isoformat(
                                    timespec="seconds")))
        for f in out:
            self.fills.append(f)
        return out

    def _fill(self, o: Order, qty: int, px: float) -> None:
        prev_avg, prev_qty = o.avg_price, o.filled
        o.filled += qty
        o.avg_price = (prev_avg * prev_qty + px * qty) / o.filled
        if o.filled >= o.volume:
            o.status = "filled"
        mult = float(_reg(o.prod)[2])
        fee = float(_reg(o.prod)[4]) * qty * self.fee_scale
        self.fees += fee
        self._apply_position(o, qty, px, mult)
        if self.verbose:
            print(f"[paper] 成交 {o.order_id} {o.instrument} {o.direction} {qty}手 "
                  f"@{px:g}（累计 {o.filled}/{o.volume}，手续费 {fee:.1f}）", flush=True)

    def _apply_position(self, o: Order, qty: int, px: float, mult: float) -> None:
        # 净持仓只看方向：买 +1、卖 -1（offset 只影响手续费/流水标记）
        sign = 1 if o.direction == "buy" else -1
        p = self.pos.setdefault(o.instrument, dict(qty=0, avg=0.0, mult=mult, prod=o.prod))
        new_qty = p["qty"] + sign * qty
        if p["qty"] == 0 or (p["qty"] > 0) == (sign > 0):
            # 同向加仓
            p["avg"] = (p["avg"] * abs(p["qty"]) + px * qty) / (abs(p["qty"]) + qty)
        else:
            # 减仓/反向：先结算已实现盈亏
            closed = min(abs(p["qty"]), qty)
            pnl = (px - p["avg"]) * closed * mult * (1 if p["qty"] > 0 else -1)
            self.realized += pnl
            if abs(new_qty) < 1e-12:
                p["avg"] = 0.0
            elif (new_qty > 0) != (p["qty"] > 0):
                p["avg"] = px           # 反手
        p["qty"] = new_qty
        if abs(p["qty"]) < 1e-12:
            self.pos.pop(o.instrument, None)

    # ---------------------------------------------------------- 账户
    def _unrealized(self) -> float:
        u = 0.0
        for inst, p in self.pos.items():
            q = self.book.get(inst)
            mark = q.mid if (q and q.mid) else p["avg"]
            u += (mark - p["avg"]) * p["qty"] * p["mult"]
        return u

    def account(self) -> dict:
        unreal = self._unrealized()
        equity = self.equity0 + self.realized + unreal - self.fees
        return dict(equity=round(equity, 2), balance=round(equity, 2),
                    pre_balance=round(self.equity0 + self.realized_at_start, 2)
                    if hasattr(self, "realized_at_start") else self.equity0,
                    close_profit=round(self.realized, 2),
                    position_profit=round(unreal, 2),
                    fees=round(self.fees, 2),
                    margin_used=round(self.margin_used, 2),
                    source="paper")

    def positions(self) -> dict[str, dict]:
        out = {}
        for inst, p in self.pos.items():
            q = self.book.get(inst)
            mark = q.mid if (q and q.mid) else p["avg"]
            out[inst] = dict(qty=p["qty"], avg=p["avg"], mark=mark, mult=p["mult"],
                             prod=p["prod"], pnl=(mark - p["avg"]) * p["qty"] * p["mult"])
        return out

    # ---------------------------------------------------------- 对账
    def reconcile(self) -> dict:
        """检查内部账是否自洽（成交手数 vs 持仓手数）。"""
        from collections import defaultdict
        net = defaultdict(int)
        for f in self.fills:
            sign = 1 if f["direction"] == "buy" else -1
            net[f["instrument"]] += sign * int(f["volume"])
        diff = {k: (v, self.pos.get(k, {}).get("qty", 0))
                for k, v in net.items()
                if abs(v - self.pos.get(k, {}).get("qty", 0)) > 1e-9}
        return dict(ok=not diff, mismatch=diff, realized=round(self.realized, 2),
                    fees=round(self.fees, 2))


# ================================================================ pythonGO 桥
class BridgeBroker(Broker):
    """把报单写成 pythonGO 认的 orders json，再回收它的 exec_state / fills。

    用途：CTP 交易权限没下来时，用无限易当「腿」；本系统的 OMS 仍然是主控。
    """

    name = "bridge"

    def __init__(self, book: QuoteBook, live_dir: Path, trade_date: str,
                 payload: dict, verbose: bool = True) -> None:
        self.book = book
        self.dir = Path(live_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trade_date = trade_date
        self.payload = payload
        self.verbose = verbose
        self.state_path = self.dir / "exec_state.json"
        self.orders_path = self.dir / f"orders_{trade_date}.json"
        self._written = False
        self._seen_fills = 0
        self._fills_file = self.dir / f"fills_{trade_date}.jsonl"

    def place(self, leg: dict) -> str | None:
        # 桥接模式没有逐笔下单：只在第一次 place 时把整份 orders 写出去
        if not self._written:
            self.orders_path.write_text(
                json.dumps(self.payload, ensure_ascii=False, indent=1), encoding="utf-8")
            self._written = True
            if self.verbose:
                print(f"[bridge] 已写出 {self.orders_path.name}"
                      f"（{len(self.payload.get('groups', []))} 组），等 pythonGO 执行", flush=True)
        return f"bridge:{leg['instrument']}"

    def cancel(self, order_id: str) -> None:
        pass

    def advance(self, now: float | None = None) -> list[dict]:
        out: list[dict] = []
        if not self._fills_file.exists():
            return out
        lines = self._fills_file.read_text(encoding="utf-8").splitlines()
        for ln in lines[self._seen_fills:]:
            try:
                f = json.loads(ln)
            except Exception:
                continue
            out.append(dict(order_id=str(f.get("order_id")), instrument=f.get("instrument"),
                            direction="sell" if str(f.get("direction")) in ("1", "sell") else "buy",
                            offset="open" if str(f.get("offset")) in ("0", "open") else "close",
                            price=float(f.get("price") or 0), volume=int(f.get("volume") or 0),
                            prod=str(f.get("instrument", ""))[:2].upper(),
                            ts=str(f.get("ts"))))
        self._seen_fills = len(lines)
        return out

    def account(self) -> dict:
        try:
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return dict(st.get("account") or {}, source="bridge")

    def positions(self) -> dict[str, dict]:
        return {}


# ================================================================ CTP 交易
class CtpTraderBroker(Broker):
    """openctp_ctp 交易前置直连。

    2026-11-17 实测：SimNow / 某期货公司都需要券商下发 AppID + AuthCode + 授权 IP，
    否则 `认证失败 63: CTP:用户和客户端授权认证失败`。拿到之前请用 paper / bridge。
    """

    name = "ctp"

    def __init__(self, book: QuoteBook, front: str, broker: str, investor: str,
                 password: str, appid: str, authcode: str,
                 flow_dir: str = str(Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_trade"),
                 verbose: bool = True) -> None:
        self.book = book
        self.front, self.broker_id, self.investor = front, broker, investor
        self.password, self.appid, self.authcode = password, appid, authcode
        self.flow_dir = flow_dir
        self.verbose = verbose
        self.error = ""
        self.connected = threading.Event()
        self.logged_in = threading.Event()
        self.authenticated = threading.Event()
        self.orders: dict[str, Order] = {}
        self.orders_by_ref: dict[str, str] = {}
        self.account_snap: dict = {}
        self.pos_snap: dict[str, dict] = {}
        self._api = None
        self._seq = 0
        self._fills: list[dict] = []
        self._lock = threading.RLock()
        Path(flow_dir).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 连接
    def start(self, timeout: float = 20.0) -> bool:
        try:
            from openctp_ctp import tdapi as traderapi        # 包内别名
        except Exception:
            try:
                from openctp_ctp import thosttraderapi as traderapi
            except Exception as e:                          # pragma: no cover
                self.error = f"没有 openctp_ctp 交易 API: {e}"
                return False
        self._trader = traderapi
        self._api = traderapi.CThostFtdcTraderApi.CreateFtdcTraderApi(self.flow_dir)
        self.spi = self._spi(traderapi)      # 同上：必须自己持引用，否则段错误
        self._api.RegisterSpi(self.spi)
        self._api.SubscribePrivateTopic(traderapi.THOST_TERT_QUICK)
        self._api.SubscribePublicTopic(traderapi.THOST_TERT_QUICK)
        self._api.RegisterFront(self.front)
        self._api.Init()
        ok = self.logged_in.wait(timeout=timeout)
        if not ok:
            self.error = self.error or f"交易登录超时 {timeout}s"
        return ok

    def _spi(self, traderapi):
        outer = self

        class Spi(traderapi.CThostFtdcTraderSpi):
            def OnFrontConnected(self):
                outer.connected.set()
                if outer.appid and outer.authcode:
                    req = traderapi.CThostFtdcReqAuthenticateField()
                    req.BrokerID, req.UserID = outer.broker_id, outer.investor
                    req.AppID, req.AuthCode = outer.appid, outer.authcode
                    outer._api.ReqAuthenticate(req, 1)
                else:
                    self._login()

            def _login(self):
                req = traderapi.CThostFtdcReqUserLoginField()
                req.BrokerID, req.UserID = outer.broker_id, outer.investor
                req.Password = outer.password
                outer._api.ReqUserLogin(req, 1)

            def OnRspAuthenticate(self, pRspAuthenticateField, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    outer.error = f"交易认证失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[ctp-trade] {outer.error}", flush=True)
                    return
                outer.authenticated.set()
                self._login()

            def OnRspUserLogin(self, pRspUserLogin, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    outer.error = f"交易登录失败 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[ctp-trade] {outer.error}", flush=True)
                    return
                if outer.verbose:
                    print(f"[ctp-trade] 登录成功 trading_day={pRspUserLogin.TradingDay}", flush=True)
                outer.logged_in.set()
                # 结算单确认（不确认会拒绝报单）
                req = traderapi.CThostFtdcSettlementInfoConfirmField()
                req.BrokerID, req.InvestorID = outer.broker_id, outer.investor
                outer._api.ReqSettlementInfoConfirm(req, 1)

            def OnRspOrderInsert(self, pInputOrder, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    ref = getattr(pInputOrder, "OrderRef", "")
                    oid = outer.orders_by_ref.get(str(ref))
                    if oid:
                        o = outer.orders[oid]
                        o.status = "rejected"
                        o.msg = f"{pRspInfo.ErrorID} {pRspInfo.ErrorMsg}"
                    outer.error = f"报单被拒 {pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                    print(f"[ctp-trade] {outer.error}", flush=True)

            def OnRtnOrder(self, pOrder):
                ref = str(getattr(pOrder, "OrderRef", ""))
                oid = outer.orders_by_ref.get(ref)
                if not oid:
                    return
                o = outer.orders[oid]
                st = str(getattr(pOrder, "OrderStatus", ""))
                o.filled = int(getattr(pOrder, "VolumeTraded", 0) or 0)
                # CTP: 0=全部成交 1=部成在队列 2=部成不在队列 3=未成在队列
                #      4=未成不在队列 5=已撤 a=未知
                o.status = {"0": "filled", "5": "cancelled",
                            "1": "working", "2": "working", "3": "working",
                            "4": "working"}.get(st, o.status)

            def OnRtnTrade(self, pTrade):
                ref = str(getattr(pTrade, "OrderRef", ""))
                oid = outer.orders_by_ref.get(ref, f"ctp-{ref}")
                with outer._lock:
                    outer._fills.append(dict(
                        order_id=oid, instrument=str(pTrade.InstrumentID),
                        direction="buy" if str(pTrade.Direction) == "0" else "sell",
                        offset="open" if str(pTrade.CombOffsetFlag)[:1] == "0" else "close",
                        price=float(pTrade.Price), volume=int(pTrade.Volume),
                        prod=str(pTrade.InstrumentID)[:2].upper(),
                        ts=datetime.now().isoformat(timespec="seconds")))

            def OnErrRtnOrderInsert(self, pInputOrder, pRspInfo):
                ref = str(getattr(pInputOrder, "OrderRef", ""))
                oid = outer.orders_by_ref.get(ref)
                msg = (f"{pRspInfo.ErrorID}: {pRspInfo.ErrorMsg}"
                       if pRspInfo else "未知错误")
                if oid:
                    outer.orders[oid].status = "rejected"
                    outer.orders[oid].msg = msg
                outer.error = f"报单被交易所拒绝 {msg}"
                print(f"[ctp-trade] {outer.error}", flush=True)

            def OnRspError(self, pRspInfo, nRequestID, bIsLast):
                if pRspInfo and pRspInfo.ErrorID:
                    print(f"[ctp-trade] 接口错误 {pRspInfo.ErrorID}: "
                          f"{pRspInfo.ErrorMsg}", flush=True)

            def OnRtnInstrumentStatus(self, pInstrumentStatus):
                pass

            def OnRspSettlementInfoConfirm(self, pSettlementInfoConfirm, pRspInfo,
                                           nRequestID, bIsLast):
                if outer.verbose and (not pRspInfo or not pRspInfo.ErrorID):
                    print("[ctp-trade] 结算单确认完成", flush=True)

            def OnRspQryTradingAccount(self, pTradingAccount, pRspInfo, nRequestID, bIsLast):
                if pTradingAccount:
                    outer.account_snap = dict(
                        balance=float(getattr(pTradingAccount, "Balance", 0) or 0),
                        pre_balance=float(getattr(pTradingAccount, "PreBalance", 0) or 0),
                        close_profit=float(getattr(pTradingAccount, "CloseProfit", 0) or 0),
                        position_profit=float(getattr(pTradingAccount, "PositionProfit", 0) or 0),
                        available=float(getattr(pTradingAccount, "Available", 0) or 0),
                        source="ctp")

            def OnRspQryInvestorPosition(self, pInvestorPosition, pRspInfo, nRequestID, bIsLast):
                if not pInvestorPosition:
                    return
                inst = str(pInvestorPosition.InstrumentID)
                pos = int(getattr(pInvestorPosition, "Position", 0) or 0)
                yd = int(getattr(pInvestorPosition, "YdPosition", 0) or 0)
                outer.pos_snap[inst] = dict(qty=pos, yd=yd, today=pos - yd,
                                            avg=float(getattr(pInvestorPosition,
                                                              "OpenCost", 0) or 0) / max(pos, 1))

        return Spi()

    # ---------------------------------------------------------- 接口
    def place(self, leg: dict) -> str | None:
        t = self._trader
        self._seq += 1
        ref = f"{self._seq:06d}"
        oid = f"C{self._seq:05d}"
        self.orders[oid] = Order(order_id=oid, instrument=leg["instrument"],
                                 prod=str(leg.get("prod") or leg["instrument"][:2]).upper(),
                                 direction=leg["direction"], offset=leg.get("offset", "open"),
                                 volume=int(leg["volume"]), limit=float(leg["limit"]))
        self.orders_by_ref[ref] = oid
        req = t.CThostFtdcInputOrderField()
        req.BrokerID, req.InvestorID = self.broker_id, self.investor
        req.InstrumentID = leg["instrument"]
        req.ExchangeID = leg.get("exchange", "")
        req.OrderRef = ref
        req.Direction = "0" if leg["direction"] == "buy" else "1"
        req.CombOffsetFlag = "0" if leg.get("offset", "open") == "open" else "1"
        req.CombHedgeFlag = "1"
        req.OrderPriceType = t.THOST_FTDC_OPT_LimitPrice
        req.LimitPrice = float(leg["limit"])
        req.VolumeTotalOriginal = int(leg["volume"])
        req.TimeCondition = t.THOST_FTDC_TC_GFD
        req.VolumeCondition = t.THOST_FTDC_VC_AV
        req.MinVolume = 1
        req.ContingentCondition = t.THOST_FTDC_CC_Immediately
        req.ForceCloseReason = t.THOST_FTDC_FCC_NotForceClose
        req.IsAutoSuspend = 0
        req.UserForceClose = 0
        self._api.ReqOrderInsert(req, self._seq)
        return oid

    def cancel(self, order_id: str) -> None:
        o = self.orders.get(order_id)
        if not o:
            return
        for ref, oid in self.orders_by_ref.items():
            if oid == order_id:
                t = self._trader
                req = t.CThostFtdcInputOrderActionField()
                req.BrokerID, req.InvestorID = self.broker_id, self.investor
                req.InstrumentID = o.instrument
                req.OrderRef = ref
                req.ActionFlag = t.THOST_FTDC_AF_Delete
                self._api.ReqOrderAction(req, 1)
                return

    def advance(self, now: float | None = None) -> list[dict]:
        with self._lock:
            out, self._fills = self._fills, []
        return out

    def refresh_account(self) -> None:
        t = self._trader
        q = t.CThostFtdcQryTradingAccountField()
        q.BrokerID, q.InvestorID = self.broker_id, self.investor
        self._api.ReqQryTradingAccount(q, 1)
        p = t.CThostFtdcQryInvestorPositionField()
        p.BrokerID, p.InvestorID = self.broker_id, self.investor
        self._api.ReqQryInvestorPosition(p, 1)

    def wait_account(self, timeout: float = 8.0) -> dict:
        self.refresh_account()
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.account_snap:
                break
            time.sleep(0.3)
        return dict(self.account_snap)

    def account(self) -> dict:
        return dict(self.account_snap)

    def positions(self) -> dict[str, dict]:
        return dict(self.pos_snap)

    def close(self) -> None:
        try:
            if self._api is not None:
                self._api.Release()
        except Exception:
            pass
        self._api = None
        self.spi = None
