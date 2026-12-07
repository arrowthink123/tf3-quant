"""行情订阅探针：登录行情前置 → 订阅合约 → 打印收到的 tick（验证行情链路是否真通）。

用法：
    .venv\\Scripts\\python.exe -m execution.md_tick --front tcp://YOUR_OLD_CTP_FRONT:42213 \\
        --broker 0017 --investor YOUR_INVESTOR_ID --password YOUR_PASSWORD --instruments IM2612,rb2601,T2612 --wait 8
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path


def run(front, broker, investor, password, instruments, wait=8.0, timeout=8.0):
    from openctp_ctp import mdapi as m

    res = {"front": front, "login": "", "subscribed": [], "ticks": {}}
    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_md" / f"t{int(time.time()*1000) % 10**6}"
    flow.mkdir(parents=True, exist_ok=True)
    ev_login = threading.Event()
    ev_tick = threading.Event()

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            print(f"[md] 已连接 {front}", flush=True)
            req = m.CThostFtdcReqUserLoginField()
            req.BrokerID, req.UserID, req.Password = broker, investor, password
            api.ReqUserLogin(req, 1)

        def OnFrontDisconnected(self, nReason):
            print(f"[md] 断开 {nReason}", flush=True)

        def OnRspUserLogin(self, pField, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                res["login"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
                print(f"[md] 登录失败 {res['login']}", flush=True)
            else:
                res["login"] = "ok"
                print("[md] 登录成功 → 订阅", flush=True)
                codes = []
                for i, c in enumerate(instruments):
                    codes.append(c.encode())
                api.SubscribeMarketData(codes, len(codes))
                res["subscribed"] = instruments
            ev_login.set()

        def OnRspSubMarketData(self, pSpecificInstrument, pInfo, nReq, last):
            code = getattr(pSpecificInstrument, "InstrumentID", "?")
            err = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}" if (pInfo and pInfo.ErrorID) else "ok"
            print(f"[md] 订阅 {code} -> {err}", flush=True)

        def OnRtnDepthMarketData(self, p):
            code = p.InstrumentID
            if code in res["ticks"]:
                return
            res["ticks"][code] = {
                "last": p.LastPrice, "bid": p.BidPrice1, "ask": p.AskPrice1,
                "vol": p.Volume, "oi": p.OpenInterest, "time": p.UpdateTime,
                "trading_day": p.TradingDay, "action_day": p.ActionDay,
            }
            print(f"[tick] {code} last={p.LastPrice} bid={p.BidPrice1} ask={p.AskPrice1} "
                  f"vol={p.Volume} oi={p.OpenInterest} time={p.UpdateTime} day={p.TradingDay}", flush=True)
            ev_tick.set()

        def OnRspError(self, pInfo, nReq, last):
            print(f"[md] 错误 {pInfo.ErrorID}:{pInfo.ErrorMsg}", flush=True)

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow) + "\\", False, False)
    spi = Spi()
    api.RegisterSpi(spi)
    api.RegisterFront(front)
    api.Init()
    ev_login.wait(timeout)
    ev_tick.wait(wait)
    api.Release()
    api.Join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--broker", default="9999")
    ap.add_argument("--investor", required=True)
    ap.add_argument("--password", default="")
    ap.add_argument("--instruments", default="IM2612,rb2601,T2612")
    ap.add_argument("--wait", type=float, default=8.0)
    ap.add_argument("--timeout", type=float, default=8.0)
    a = ap.parse_args()
    r = run(a.front, a.broker, a.investor, a.password,
            [x.strip() for x in a.instruments.split(",") if x.strip()], a.wait, a.timeout)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
