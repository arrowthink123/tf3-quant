"""CTP 交易会话体检（详细版）：登录 → 签结算单 → 查资金/持仓 → 可选报单闭环。

和 ctp_probe 的区别：**等每一步的回调都拿到**再往下走，并把所有回报（含错误）打时间戳，
用来定位"报单没回报"到底是哪一步被柜台咽掉了。

用法：
    .venv\\Scripts\\python.exe -m execution.ctp_session --front tcp://YOUR_OLD_CTP_FRONT:42213 \\
        --broker 9080 --investor YOUR_INVESTOR_ID --password YOUR_PASSWORD
    ... --order IM2612=sell=1=9000 --order-wait 8
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0):6.2f}s]", *a, flush=True)


def run(front, broker, investor, password, appid="", authcode="",
        order=None, order_wait=8.0, timeout=15.0):
    from openctp_ctp import tdapi as t

    res = {"front": front, "broker": broker, "investor": investor, "login": "",
           "trading_day": "", "front_id": 0, "session_id": 0,
           "settle_confirm": "", "account": "", "position": [], "position_err": "",
           "order": {}, "errors": []}
    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_session"
    flow.mkdir(parents=True, exist_ok=True)
    ev = {k: threading.Event() for k in ("connect", "login", "settle", "account", "pos")}
    st = {"ref": "000101", "sys_id": "", "stats": []}

    class Spi(t.CThostFtdcTraderSpi):
        # ---------- 连接 / 认证 / 登录 ----------
        def OnFrontConnected(self):
            res["connected"] = True
            log(f"前置已连接 {front}")
            if appid and authcode:
                r = t.CThostFtdcReqAuthenticateField()
                r.BrokerID, r.UserID = broker, investor
                r.AppID, r.AuthCode = appid, authcode
                api.ReqAuthenticate(r, 1)
            else:
                self._login()

        def OnFrontDisconnected(self, nReason):
            log(f"前置断开 nReason={nReason}（0x{nReason:X} = {nReason & 0xFF}）")

        def _login(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 2)

        def OnRspAuthenticate(self, f, info, n, last):
            if info and info.ErrorID:
                res["auth"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("认证失败", res["auth"])
                ev["login"].set()
                return
            log("认证通过")
            self._login()

        def OnRspUserLogin(self, f, info, n, last):
            if info and info.ErrorID:
                res["login"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("登录失败", res["login"])
                ev["login"].set()
                return
            res["login"] = "ok"
            res["trading_day"] = str(f.TradingDay)
            res["front_id"] = int(f.FrontID or 0)
            res["session_id"] = int(f.SessionID or 0)
            log(f"登录成功 trading_day={f.TradingDay} FrontID={f.FrontID} SessionID={f.SessionID} "
                f"MaxOrderRef={f.MaxOrderRef}")
            ev["login"].set()
            c = t.CThostFtdcSettlementInfoConfirmField()
            c.BrokerID, c.InvestorID = broker, investor
            api.ReqSettlementInfoConfirm(c, 3)
            # 并行的：不依赖结算单回应，直接查资金（有的前置信在查询口上不返回结算确认）
            q = t.CThostFtdcQryTradingAccountField()
            q.BrokerID, q.InvestorID = broker, investor
            api.ReqQryTradingAccount(q, 4)

        # ---------- 结算单 ----------
        def OnRspSettlementInfoConfirm(self, f, info, n, last):
            if info and info.ErrorID:
                res["settle_confirm"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("签结算单失败", res["settle_confirm"])
            else:
                res["settle_confirm"] = "ok"
                log("结算单已确认", getattr(f, "ConfirmDate", ""))
            ev["settle"].set()
            q = t.CThostFtdcQryTradingAccountField()
            q.BrokerID, q.InvestorID = broker, investor
            api.ReqQryTradingAccount(q, 4)
            q = t.CThostFtdcQryTradingAccountField()
            q.BrokerID, q.InvestorID = broker, investor
            api.ReqQryTradingAccount(q, 4)

        def OnRspQryTradingAccount(self, a, info, n, last):
            if info and info.ErrorID:
                res["account"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("资金查询失败", res["account"])
            elif a:
                res["account"] = (f"余额 {float(a.Balance or 0):,.2f} 可用 {float(a.Available or 0):,.2f} "
                                  f"保证金 {float(a.CurrMargin or 0):,.2f} 平仓盈亏 {float(a.CloseProfit or 0):,.2f} "
                                  f"手续费 {float(a.Commission or 0):,.2f}")
                log("资金：", res["account"])
            if last:
                ev["account"].set()
                p = t.CThostFtdcQryInvestorPositionField()
                p.BrokerID, p.InvestorID = broker, investor
                api.ReqQryInvestorPosition(p, 5)

        def OnRspQryInvestorPosition(self, p, info, n, last):
            if info and info.ErrorID:
                res["position_err"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("持仓查询失败", res["position_err"])
            elif p and p.InstrumentID:
                res["position"].append(f"{p.InstrumentID} {p.PosiDirection} 今{getattr(p,'TodayPosition',0)} "
                                       f"昨{getattr(p,'YdPosition',0)} 总{getattr(p,'Position',0)}")
                log("持仓：", res["position"][-1])
            if last:
                ev["pos"].set()
                if order:
                    self._insert()

        # ---------- 报单 ----------
        def _insert(self):
            inst, direction, vol, price = order
            r = t.CThostFtdcInputOrderField()
            r.BrokerID, r.InvestorID = broker, investor
            r.InstrumentID = inst
            r.OrderRef = st["ref"]
            r.Direction = "0" if direction == "buy" else "1"
            r.CombOffsetFlag = "0"
            r.CombHedgeFlag = "1"
            r.OrderPriceType = t.THOST_FTDC_OPT_LimitPrice
            r.LimitPrice = float(price)
            r.VolumeTotalOriginal = int(vol)
            r.TimeCondition = t.THOST_FTDC_TC_GFD
            r.VolumeCondition = t.THOST_FTDC_VC_AV
            r.MinVolume = 1
            r.ContingentCondition = t.THOST_FTDC_CC_Immediately
            r.ForceCloseReason = t.THOST_FTDC_FCC_NotForceClose
            r.IsAutoSuspend = 0
            r.UserForceClose = 0
            log(f"报单 {direction} {inst} {vol}手 @ {price} OrderRef={st['ref']}")
            res["order"] = {"instrument": inst, "direction": direction, "volume": vol,
                            "price": float(price), "insert": "", "rtn": [], "trade": [], "cancel": ""}
            api.ReqOrderInsert(r, 6)

        def OnRspOrderInsert(self, f, info, n, last):
            if info and info.ErrorID:
                res["order"]["insert"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("报单被柜面拒", res["order"]["insert"])
            else:
                res["order"]["insert"] = "柜面已受理"
                log("报单柜面受理")
            if last:
                ev.setdefault("insert", threading.Event()).set()

        def OnErrRtnOrderInsert(self, f, info):
            msg = f"{info.ErrorID}:{info.ErrorMsg}" if info else "?"
            res["order"]["insert"] = f"交易所拒 {msg}"
            log("交易所拒单", msg)

        def OnRtnOrder(self, o):
            line = (f"状态={o.OrderStatus} sys={o.OrderSysID or '-'} 成交{o.VolumeTraded}/{o.VolumeTotalOriginal} "
                    f"msg={o.StatusMsg}")
            res["order"]["rtn"].append(line)
            log("订单回报：", line)
            if o.OrderSysID:
                st["sys_id"] = o.OrderSysID

        def OnRtnTrade(self, tr):
            line = f"{tr.InstrumentID} {tr.Direction} {tr.Volume}@{tr.Price} id={tr.TradeID}"
            res["order"]["trade"].append(line)
            log("成交回报：", line)

        def OnRspOrderAction(self, f, info, n, last):
            if info and info.ErrorID:
                res["order"]["cancel"] = f"撤单被拒 {info.ErrorID}:{info.ErrorMsg}"
            else:
                res["order"]["cancel"] = "撤单已受理"
            log("撤单回报：", res["order"]["cancel"])

        def OnErrRtnOrderAction(self, f, info):
            msg = f"{info.ErrorID}:{info.ErrorMsg}" if info else "?"
            res["order"]["cancel"] = f"撤单交易所拒 {msg}"
            log("撤单交易所拒", msg)

        def OnRspError(self, info, n, last):
            if info and info.ErrorID:
                res["errors"].append(f"{info.ErrorID}:{info.ErrorMsg}")
                log(f"接口错误 {info.ErrorID}:{info.ErrorMsg}")

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.SubscribePublicTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(front)
    api.Init()

    ev["login"].wait(timeout)
    if res["login"] == "ok":
        ev["settle"].wait(6)
        ev["account"].wait(6)
        ev["pos"].wait(6)
    if order and res["login"] == "ok":
        time.sleep(order_wait)
        # 撤单
        if st["sys_id"]:
            a = t.CThostFtdcInputOrderActionField()
            a.BrokerID, a.InvestorID = broker, investor
            a.InstrumentID = res["order"]["instrument"]
            a.OrderRef = st["ref"]
            a.FrontID, a.SessionID = res["front_id"], res["session_id"]
            a.OrderSysID = st["sys_id"]
            a.ActionFlag = t.THOST_FTDC_AF_Delete
            log("撤单", st["sys_id"])
            api.ReqOrderAction(a, 7)
            time.sleep(3)
    api.Release()
    api.Join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--broker", required=True)
    ap.add_argument("--investor", required=True)
    ap.add_argument("--password", default="")
    ap.add_argument("--appid", default="")
    ap.add_argument("--authcode", default="")
    ap.add_argument("--order", default="", metavar="合约=方向=手数=价格")
    ap.add_argument("--order-wait", type=float, default=8.0)
    ap.add_argument("--timeout", type=float, default=15.0)
    a = ap.parse_args()
    order = None
    if a.order:
        inst, d, v, p = a.order.split("=")
        order = (inst, d, int(v), float(p))
    r = run(a.front, a.broker, a.investor, a.password, a.appid, a.authcode,
            order, a.order_wait, a.timeout)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
