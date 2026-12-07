"""CTP 连通性探针：单次尝试，打印每一步的结论（连接 / 认证 / 登录 / 查询）。

每次只做一件事，用一个独立进程跑（CTP API 不能在同一进程里反复 Init）。

用法：
    .venv\\Scripts\\python.exe -m execution.ctp_probe --front tcp://YOUR_OLD_CTP_FRONT:42205 \
        --broker 0017 --investor YOUR_INVESTOR_ID --password YOUR_PASSWORD --timeout 10

输出一行 JSON：{"front":...,"connected":true,"auth":"ok/63:xxx","login":"ok/3:xxx","trading_day":"..."}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path


def probe(front: str, broker: str, investor: str, password: str,
          appid: str = "", authcode: str = "", timeout: float = 10.0,
          prod: str = "trade") -> dict:
    res = {"front": front, "broker": broker, "investor": investor,
           "prod": prod, "connected": False, "auth": "skip", "login": "",
           "trading_day": "", "error": "", "sec": None}
    t0 = time.time()
    try:
        from openctp_ctp import tdapi as t
    except Exception as e:                                        # noqa: BLE001
        res["error"] = f"no openctp_ctp: {e}"
        return res

    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_probe"
    flow.mkdir(parents=True, exist_ok=True)
    ev_conn, ev_login, ev_auth = threading.Event(), threading.Event(), threading.Event()

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            res["connected"] = True
            print(f"[probe] 前置已连接 {front}", flush=True)
            if appid and authcode:
                req = t.CThostFtdcReqAuthenticateField()
                req.BrokerID, req.UserID = broker, investor
                req.AppID, req.AuthCode = appid, authcode
                api.ReqAuthenticate(req, 1)
            else:
                ev_auth.set()
                self._login()

        def OnFrontDisconnected(self, nReason):
            res["error"] = f"前置断开 nReason={nReason}"
            print(f"[probe] 前置断开 {nReason}", flush=True)

        def _login(self):
            req = t.CThostFtdcReqUserLoginField()
            req.BrokerID, req.UserID, req.Password = broker, investor, password
            api.ReqUserLogin(req, 2)

        def OnRspAuthenticate(self, pField, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                res["auth"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
                print(f"[probe] 认证失败 {res['auth']}", flush=True)
                ev_auth.set()
                return
            res["auth"] = "ok"
            print("[probe] 认证通过", flush=True)
            ev_auth.set()
            self._login()

        def OnRspUserLogin(self, pField, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                res["login"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
                print(f"[probe] 登录失败 {res['login']}", flush=True)
            else:
                res["login"] = "ok"
                res["trading_day"] = str(getattr(pField, "TradingDay", ""))
                print(f"[probe] 登录成功 trading_day={res['trading_day']}", flush=True)
                # 顺便查一次资金，看是否真有查询权限
                q = t.CThostFtdcQryTradingAccountField()
                q.BrokerID, q.InvestorID = broker, investor
                api.ReqQryTradingAccount(q, 3)
            ev_login.set()

        def OnRspQryTradingAccount(self, pAcc, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                res["query"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
            elif pAcc:
                res["query"] = (f"ok balance={float(getattr(pAcc,'Balance',0) or 0):.2f} "
                                f"available={float(getattr(pAcc,'Available',0) or 0):.2f}")
            print(f"[probe] 资金查询 {res.get('query')}", flush=True)

        def OnRspError(self, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                print(f"[probe] 接口错误 {pInfo.ErrorID}: {pInfo.ErrorMsg}", flush=True)

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.SubscribePublicTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(front)
    api.Init()
    ev_login.wait(timeout)
    res["sec"] = round(time.time() - t0, 2)
    try:
        api.Release()
    except Exception:                                             # noqa: BLE001
        pass
    if not res["connected"] and not res["error"]:
        res["error"] = f"连接超时 {timeout}s（前置地址/端口不通，或被网络策略拦）"
    return res


def order_test(front: str, broker: str, investor: str, password: str,
               instrument: str, direction: str = "buy", volume: int = 1,
               price: float = 0.0, appid: str = "", authcode: str = "",
               timeout: float = 20.0) -> dict:
    """报单闭环测试：登录 → 报 1 手远价限价单 → 看回报 → 撤单 → 看撤单回报。"""
    res = {"front": front, "investor": investor, "instrument": instrument,
           "direction": direction, "volume": volume, "price": price,
           "login": "", "insert": "", "order_status": "", "cancel": "", "error": ""}
    from openctp_ctp import tdapi as t
    flow = Path("D:/tf3/execution/out/_flow_order")
    flow.mkdir(parents=True, exist_ok=True)
    ev = {k: threading.Event() for k in ("login", "insert", "rtn", "cancel")}
    state = {"ref": "000001", "sys_id": "", "front_id": 0, "session_id": 0}

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            print(f"[order] 前置已连接 {front}", flush=True)
            if appid and authcode:
                r = t.CThostFtdcReqAuthenticateField()
                r.BrokerID, r.UserID = broker, investor
                r.AppID, r.AuthCode = appid, authcode
                api.ReqAuthenticate(r, 1)
            else:
                self.login()

        def login(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 2)

        def OnRspAuthenticate(self, f, info, n, last):
            if info and info.ErrorID:
                res["error"] = f"认证失败 {info.ErrorID}:{info.ErrorMsg}"
                print("[order]", res["error"], flush=True)
                ev["login"].set()
                return
            self.login()

        def OnRspUserLogin(self, f, info, n, last):
            if info and info.ErrorID:
                res["login"] = f"{info.ErrorID}:{info.ErrorMsg}"
                print("[order] 登录失败", res["login"], flush=True)
                ev["login"].set()
                return
            res["login"] = "ok"
            ev["login"].set()
            state["front_id"] = int(getattr(f, "FrontID", 0) or 0)
            state["session_id"] = int(getattr(f, "SessionID", 0) or 0)
            print(f"[order] 登录成功 trading_day={f.TradingDay} front={state['front_id']} "
                  f"session={state['session_id']}", flush=True)
            # 签结算单（否则报单被拒）
            c = t.CThostFtdcSettlementInfoConfirmField()
            c.BrokerID, c.InvestorID = broker, investor
            api.ReqSettlementInfoConfirm(c, 3)
            time.sleep(0.6)
            self.insert()

        def insert(self):
            r = t.CThostFtdcInputOrderField()
            r.BrokerID, r.InvestorID = broker, investor
            r.InstrumentID = instrument
            r.OrderRef = state["ref"]
            r.Direction = "0" if direction == "buy" else "1"
            r.CombOffsetFlag = "0"
            r.CombHedgeFlag = "1"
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
            print(f"[order] 报单 {direction} {instrument} {volume}手 @ {price}", flush=True)
            api.ReqOrderInsert(r, 4)

        def OnRspOrderInsert(self, f, info, n, last):
            if info and info.ErrorID:
                res["insert"] = f"被拒 {info.ErrorID}:{info.ErrorMsg}"
            else:
                res["insert"] = "已受理"
            print("[order] 报单回报：", res["insert"], flush=True)
            ev["insert"].set()

        def OnRtnOrder(self, o):
            st = str(getattr(o, "OrderStatus", ""))
            res["order_status"] = st
            state["sys_id"] = str(getattr(o, "OrderSysID", "") or "")
            print(f"[order] 订单状态={st} sys={state['sys_id']} "
                  f"成交量={getattr(o, 'VolumeTraded', 0)} 状态说明={getattr(o, 'StatusMsg', '')}",
                  flush=True)
            ev["rtn"].set()

        def OnErrRtnOrderInsert(self, f, info):
            res["insert"] = f"交易所拒绝 {info.ErrorID}:{info.ErrorMsg}"
            print("[order]", res["insert"], flush=True)
            ev["insert"].set()

        def OnRspOrderAction(self, f, info, n, last):
            res["cancel"] = ("被拒 " + f"{info.ErrorID}:{info.ErrorMsg}") if (info and info.ErrorID) else "撤单已受理"
            print("[order] 撤单回报：", res["cancel"], flush=True)
            ev["cancel"].set()

        def OnRspError(self, info, n, last):
            if info and info.ErrorID:
                print(f"[order] 接口错误 {info.ErrorID}:{info.ErrorMsg}", flush=True)

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.SubscribePublicTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(front)
    api.Init()
    if not ev["login"].wait(timeout) or res["login"] != "ok":
        res["error"] = res["error"] or "登录未成功"
        return res
    ev["insert"].wait(8)
    time.sleep(1.5)
    # 撤单
    if state["sys_id"] or res["insert"] != "被拒":
        a = t.CThostFtdcInputOrderActionField()
        a.BrokerID, a.InvestorID = broker, investor
        a.InstrumentID = instrument
        a.OrderRef = state["ref"]
        a.FrontID, a.SessionID = state["front_id"], state["session_id"]
        a.OrderSysID = state["sys_id"]
        a.ActionFlag = t.THOST_FTDC_AF_Delete
        api.ReqOrderAction(a, 5)
        ev["cancel"].wait(6)
    try:
        api.Release()
    except Exception:                                             # noqa: BLE001
        pass
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--broker", default="9999")
    ap.add_argument("--investor", required=True)
    ap.add_argument("--password", default=os.getenv("CTP_PASSWORD", ""))
    ap.add_argument("--appid", default="")
    ap.add_argument("--authcode", default="")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--json", action="store_true", help="只输出一行 JSON")
    ap.add_argument("--order-test", default="", metavar="合约=方向=手数=价格",
                    help="报单闭环：--order-test IM2612=sell=1=5000")
    a = ap.parse_args()
    if a.order_test:
        inst, d_, v_, p_ = a.order_test.split("=")
        r = order_test(a.front, a.broker, a.investor, a.password, inst, d_,
                       int(v_), float(p_), a.appid, a.authcode, a.timeout)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    r = probe(a.front, a.broker, a.investor, a.password, a.appid, a.authcode, a.timeout)
    if a.json:
        print(json.dumps(r, ensure_ascii=False))
    else:
        print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
