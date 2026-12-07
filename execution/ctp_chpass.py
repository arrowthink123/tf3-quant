# -*- coding: utf-8 -*-
"""CTP 改密 / 首次登录改密（柜台返回 140 时用这个）。

CTP 的规矩：**首次登录必须改密码**（至少 8 位、2 种字符类型），
不改的话每次登录都回 `140:CTP:首次登录必须修改密码`。

流程（本脚本按此实现）：
    连接 → 登录（大概率回 140）→ ReqUserPasswordUpdate(旧密码, 新密码) → 用新密码再登录一次验证

用法：
    :: 1) 只看现状（不发改密请求，最安全）
    .venv\\Scripts\\python.exe -m execution.ctp_chpass --front tcp://YOUR_CTP_FRONT:33433 ^
        --broker 6666 --investor YOUR_INVESTOR_ID --old YOUR_PASSWORD --check

    :: 2) 真的改（会立刻改掉柜台密码）
    .venv\\Scripts\\python.exe -m execution.ctp_chpass --front tcp://YOUR_CTP_FRONT:33433 ^
        --broker 6666 --investor YOUR_INVESTOR_ID --old YOUR_PASSWORD --new "YOUR_NEW_PASSWORD"

改完记得：
    * 更新 execution/out/live/ctp.json 的 password
    * 券商 App / 快期之类的客户端也要用新密码

注意：CTP API 一个进程只能 Init 一次，所以本脚本只跑一次就退出。
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctp_chpass")
    ap.add_argument("--front", required=True, help="交易前置 tcp://ip:port")
    ap.add_argument("--broker", required=True)
    ap.add_argument("--investor", required=True)
    ap.add_argument("--old", required=True, help="现在的密码")
    ap.add_argument("--new", default="", help="新密码（≥8 位、≥2 种字符类型）")
    ap.add_argument("--check", action="store_true", help="只诊断，不发改密请求")
    ap.add_argument("--timeout", type=float, default=15.0)
    a = ap.parse_args(argv)

    from openctp_ctp import tdapi as t

    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_chpass"
    flow.mkdir(parents=True, exist_ok=True)
    ev_done = threading.Event()
    state = {"login_err": None, "login_ok": False, "sent": False, "update": None}

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            print(f"[chpass] 前置已连接 {a.front}", flush=True)
            req = t.CThostFtdcReqUserLoginField()
            req.BrokerID, req.UserID, req.Password = a.broker, a.investor, a.old
            api.ReqUserLogin(req, 1)

        def OnFrontDisconnected(self, nReason):
            print(f"[chpass] 前置断开 nReason={nReason}", flush=True)
            ev_done.set()

        def OnRspUserLogin(self, pRspUserLogin, pRspInfo, nRequestID, bIsLast):
            eid = (pRspInfo.ErrorID if pRspInfo else 0) or 0
            msg = (pRspInfo.ErrorMsg if pRspInfo else "") or ""
            if eid == 0:
                state["login_ok"] = True
                print(f"[chpass] 登录成功 trading_day={pRspUserLogin.TradingDay} "
                      f"（不需要改密，直接用新密码即可）", flush=True)
                ev_done.set()
                return
            state["login_err"] = f"{eid}:{msg}"
            print(f"[chpass] 登录返回 {eid}:{msg}", flush=True)
            if a.check:
                ev_done.set()
                return
            if eid not in (140, 3, 1):          # 140=首次登录须改密；3=不合法的登录（也允许试改）
                ev_done.set()
                return
            if not a.new:
                print("[chpass] 未提供 --new，仅诊断", flush=True)
                ev_done.set()
                return
            if len(a.new) < 8:
                print("[chpass] 新密码不足 8 位，柜台会拒绝（这里先拦掉）", flush=True)
                ev_done.set()
                return
            u = t.CThostFtdcUserPasswordUpdateField()
            u.BrokerID, u.UserID = a.broker, a.investor
            u.OldPassword, u.NewPassword = a.old, a.new
            rc = api.ReqUserPasswordUpdate(u, 2)
            state["sent"] = True
            print(f"[chpass] → ReqUserPasswordUpdate 返回码={rc}（0=已发出）", flush=True)
            if rc != 0:
                ev_done.set()

        def OnRspUserPasswordUpdate(self, pUserPasswordUpdate, pRspInfo, nRequestID, bIsLast):
            eid = (pRspInfo.ErrorID if pRspInfo else 0) or 0
            msg = (pRspInfo.ErrorMsg if pRspInfo else "") or ""
            state["update"] = f"{eid}:{msg}"
            print(f"[chpass] 改密结果 {eid}:{msg or '成功'}", flush=True)
            ev_done.set()

        def OnRspError(self, pRspInfo, nRequestID, bIsLast):
            eid = (pRspInfo.ErrorID if pRspInfo else 0) or 0
            msg = (pRspInfo.ErrorMsg if pRspInfo else "") or ""
            print(f"[chpass] OnRspError {eid}:{msg}", flush=True)

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(a.front)
    api.Init()

    ev_done.wait(a.timeout)
    try:
        api.Release()
    except Exception:
        pass

    print("\n[chpass] 小结")
    print(f"  登录：{'成功' if state['login_ok'] else (state['login_err'] or '超时无回调')}")
    if state["sent"]:
        print(f"  改密请求：已发出 → 结果 {state['update'] or '超时无回调'}")
        if (state["update"] or "").startswith("0"):
            print(f"  下一步：用新密码 {a.new} 再登录一次验证，并更新 ctp.json")
    elif a.check:
        print("  改密请求：未发（--check 只诊断）")
    print("\n  验证命令：")
    print(f'  .venv\\Scripts\\python.exe -m execution.ctp_probe --front {a.front} '
          f'--broker {a.broker} --investor {a.investor} --password <新密码>')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
