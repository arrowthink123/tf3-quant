"""报单尝试（诊断版）：抓 Request 的返回码 + 所有回报 + 心跳/断开事件。

为什么单独写一个：`ctp_session` 的报单是挂在“持仓查询最后一条”回调里触发的，
如果那个回调不来，单子根本没发出去 → 会误判成“报了但没回”。这个脚本一定发。

用法：
    .venv\\Scripts\\python.exe -m execution.ctp_order_try --front tcp://YOUR_OLD_CTP_FRONT:42213 \\
        --broker 9080 --investor YOUR_INVESTOR_ID --password YOUR_PASSWORD \\
        --order rb2612=buy=1=2900 --wait 20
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


OFFSET_FLAG = {"open": "0", "close": "1", "closetoday": "3", "closeyesterday": "4"}
OFFSET_CN = {"open": "开仓", "close": "平仓", "closetoday": "平今", "closeyesterday": "平昨"}


def run(front, broker, investor, password, inst, direction, volume, price,
        appid="", authcode="", wait=20.0, timeout=15.0, settle=True, offset="open",
        no_cancel=False):
    from openctp_ctp import tdapi as t

    res = {"front": front, "login": "", "front_id": 0, "session_id": 0,
           "settle": "", "account": "", "order_sent": False, "order_rc": None,
           "insert": "", "rtn": [], "trade": [], "cancel": "", "api_errors": [],
           "heartbeat": 0, "disconnect": 0, "trading_day": ""}
    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_try"
    flow.mkdir(parents=True, exist_ok=True)
    ev = {"login": threading.Event()}
    st = {"ref": "000201", "sys_id": ""}
    api = None

    def _send_order():
        r = t.CThostFtdcInputOrderField()
        r.BrokerID, r.InvestorID = broker, investor
        r.InstrumentID = inst
        r.OrderRef = st["ref"]
        r.Direction = "0" if direction == "buy" else "1"
        r.CombOffsetFlag = OFFSET_FLAG.get(offset, "0")   # 0=开仓 1=平仓 3=平今 4=平昨
        r.CombHedgeFlag = "1"           # 投机
        r.OrderPriceType = t.THOST_FTDC_OPT_LimitPrice
        r.LimitPrice = float(price)
        r.VolumeTotalOriginal = int(volume)
        r.TimeCondition = t.THOST_FTDC_TC_GFD
        r.VolumeCondition = t.THOST_FTDC_VC_AV
        r.MinVolume = 1
        r.ContingentCondition = t.THOST_FTDC_CC_Immediately
        r.ForceCloseReason = t.THOST_FTDC_FCC_NotForceClose
        r.IsAutoSuspend = 0
        r.UserForceClose = 0
        log(f"→ ReqOrderInsert {direction} {inst} {volume}手 @ {price} {OFFSET_CN.get(offset, offset)} ref={st['ref']}")
        rc = api.ReqOrderInsert(r, 6)
        res["order_sent"] = True
        res["order_rc"] = rc
        log(f"← ReqOrderInsert 返回码 = {rc}  (0=已发出 / -1=网络 / -2=未初始化 / -3=流控)")
        return rc

    def _cancel():
        a = t.CThostFtdcInputOrderActionField()
        a.BrokerID, a.InvestorID = broker, investor
        a.InstrumentID = inst
        a.OrderRef = st["ref"]
        a.FrontID, a.SessionID = res["front_id"], res["session_id"]
        a.OrderSysID = st["sys_id"]
        a.ActionFlag = t.THOST_FTDC_AF_Delete
        rc = api.ReqOrderAction(a, 7)
        log(f"← ReqOrderAction 返回码 = {rc}")

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            log("前置已连接")
            if appid and authcode:
                r = t.CThostFtdcReqAuthenticateField()
                r.BrokerID, r.UserID = broker, investor
                r.AppID, r.AuthCode = appid, authcode
                api.ReqAuthenticate(r, 1)
            else:
                self._login()

        def OnFrontDisconnected(self, nReason):
            res["disconnect"] += 1
            log(f"前置断开 nReason={nReason}")

        def OnHeartBeatWarning(self, nTimeLapse):
            res["heartbeat"] += 1
            if res["heartbeat"] <= 3:
                log(f"心跳告警 {nTimeLapse}s")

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
            log(f"登录成功 day={f.TradingDay} FrontID={f.FrontID} SessionID={f.SessionID} "
                f"MaxOrderRef={f.MaxOrderRef!r} SystemName={getattr(f,'SystemName','')!r}")
            ev["login"].set()
            if settle:
                c = t.CThostFtdcSettlementInfoConfirmField()
                c.BrokerID, c.InvestorID = broker, investor
                rc = api.ReqSettlementInfoConfirm(c, 3)
                log(f"→ ReqSettlementInfoConfirm 返回码={rc}")
            q = t.CThostFtdcQryTradingAccountField()
            q.BrokerID, q.InvestorID = broker, investor
            rc = api.ReqQryTradingAccount(q, 4)
            log(f"→ ReqQryTradingAccount 返回码={rc}")

        def OnRspSettlementInfoConfirm(self, f, info, n, last):
            if info and info.ErrorID:
                res["settle"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("结算单确认失败", res["settle"])
            else:
                res["settle"] = "ok"
                log("结算单已确认", getattr(f, "ConfirmDate", ""))

        def OnRspQryTradingAccount(self, a, info, n, last):
            if info and info.ErrorID:
                res["account"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("资金查询失败", res["account"])
            elif a:
                res["account"] = (f"余额 {float(a.Balance or 0):,.2f} 可用 {float(a.Available or 0):,.2f} "
                                  f"保证金 {float(a.CurrMargin or 0):,.2f}")
                log("资金：", res["account"])

        def OnRspOrderInsert(self, f, info, n, last):
            if info and info.ErrorID:
                res["insert"] = f"{info.ErrorID}:{info.ErrorMsg}"
                log("报单被柜面拒", res["insert"])
            else:
                res["insert"] = "柜面受理"
                log("报单柜面受理")

        def OnErrRtnOrderInsert(self, f, info):
            msg = f"{info.ErrorID}:{info.ErrorMsg}" if info else "?"
            res["insert"] = f"交易所拒 {msg}"
            log("交易所拒单", msg)

        def OnRtnOrder(self, o):
            line = (f"状态={o.OrderStatus} sys={o.OrderSysID or '-'} "
                    f"成交{o.VolumeTraded}/{o.VolumeTotalOriginal} msg={o.StatusMsg}")
            res["rtn"].append(line)
            log("订单回报", line)
            if o.OrderSysID:
                st["sys_id"] = o.OrderSysID

        def OnRtnTrade(self, tr):
            line = f"{tr.InstrumentID} {tr.Direction} {tr.Volume}@{tr.Price} id={tr.TradeID}"
            res["trade"].append(line)
            log("成交回报", line)

        def OnRspOrderAction(self, f, info, n, last):
            res["cancel"] = (f"撤单被拒 {info.ErrorID}:{info.ErrorMsg}"
                             if (info and info.ErrorID) else "撤单已受理")
            log("撤单回报", res["cancel"])

        def OnRspError(self, info, n, last):
            if info and info.ErrorID:
                res["api_errors"].append(f"{info.ErrorID}:{info.ErrorMsg}")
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
        time.sleep(1.5)
        _send_order()                       # 无条件发，不挂在任何查询回调里
        time.sleep(wait)
        if (st["sys_id"] or res["insert"] == "柜面受理") and not no_cancel:
            _cancel()
            time.sleep(2.5)
    api.Release()
    api.Join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--broker", required=True)
    ap.add_argument("--investor", required=True)
    ap.add_argument("--password", default="")
    ap.add_argument("--order", required=True, metavar="合约=方向=手数=价格")
    ap.add_argument("--appid", default="")
    ap.add_argument("--authcode", default="")
    ap.add_argument("--wait", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--no-settle", action="store_true")
    ap.add_argument("--no-cancel", action="store_true", help="挂单不撤（用于留一张平仓单）")
    ap.add_argument("--offset", default="open",
                    choices=["open", "close", "closetoday", "closeyesterday"],
                    help="开仓 / 平仓 / 平今 / 平昨（上期所平今必须用 closetoday）")
    a = ap.parse_args()
    inst, d, v, p = a.order.split("=")
    r = run(a.front, a.broker, a.investor, a.password, inst, d, int(v), float(p),
            a.appid, a.authcode, a.wait, a.timeout, not a.no_settle, a.offset, a.no_cancel)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
