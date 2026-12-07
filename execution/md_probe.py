"""行情前置（MdApi）连通性探针：单次尝试，输出连接/登录结果。

用法：
    .venv\\Scripts\\python.exe -m execution.md_probe --front tcp://x.x.x.x:port \\
        --broker 0017 --investor YOUR_INVESTOR_ID --password YOUR_PASSWORD --timeout 8
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path


def probe(front: str, broker: str, investor: str, password: str, timeout: float = 8.0) -> dict:
    from openctp_ctp import mdapi as m

    res = {"front": front, "broker": broker, "investor": investor,
           "connected": False, "login": "", "error": ""}
    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_md" / f"p{abs(hash(front)) % 10**6}"
    flow.mkdir(parents=True, exist_ok=True)
    ev = threading.Event()

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            res["connected"] = True
            print(f"[md] 前置已连接 {front}", flush=True)
            req = m.CThostFtdcReqUserLoginField()
            req.BrokerID, req.UserID, req.Password = broker, investor, password
            api.ReqUserLogin(req, 1)

        def OnFrontDisconnected(self, nReason):
            res["error"] = f"前置断开 nReason={nReason}"
            print(f"[md] 前置断开 {nReason}", flush=True)

        def OnRspUserLogin(self, pField, pInfo, nReq, last):
            if pInfo and pInfo.ErrorID:
                res["login"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
                print(f"[md] 登录失败 {res['login']}", flush=True)
            else:
                res["login"] = "ok"
                print("[md] 登录成功", flush=True)
            ev.set()

        def OnRspError(self, pInfo, nReq, last):
            res["error"] = f"{pInfo.ErrorID}:{pInfo.ErrorMsg}"
            print(f"[md] 错误 {res['error']}", flush=True)

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow) + "\\", False, False)
    spi = Spi()
    api.RegisterSpi(spi)
    api.RegisterFront(front)
    api.Init()
    ev.wait(timeout)
    api.Release()
    api.Join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--broker", default="9999")
    ap.add_argument("--investor", required=True)
    ap.add_argument("--password", default="")
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = probe(a.front, a.broker, a.investor, a.password, a.timeout)
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
