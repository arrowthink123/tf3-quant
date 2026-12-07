# -*- coding: utf-8 -*-
"""CTP 账户快照：登录 → 签结算单 → 查资金 / 持仓 / 委托 → 落 JSON（给 C/S 终端和 V3 看板用）。

产出 `execution/out/live/ctp_account.json`：
    {ts, broker, investor, front, trading_day, account{...}, positions[], orders[], summary{...}}

C/S 终端托盘菜单「同步仿真账户」和 `autoexec ctp-check` 都会调它；
V3 看板「资金与情景」页读这个文件显示仿真柜台实况。

用法：
    .venv\\Scripts\\python.exe -m execution.ctp_account            # 用 ctp.json 里的参数
    .venv\\Scripts\\python.exe -m execution.ctp_account --quiet     # 只落文件，不打印
    .venv\\Scripts\\python.exe -m execution.ctp_account --json      # 结果打印成一行 JSON
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
CFG = LIVE / "ctp.json"
OUT = LIVE / "ctp_account.json"
EQUITY = LIVE / "ctp_equity.jsonl"

# 合约 → 策略腿（用于看板按策略汇总）
CS_FUT = {"IC", "IM"}          # 估值对冲（IM 为主，IC 代理）
ARB_FUT = {"IF", "IH"}         # 期权套利的股指对冲腿
IDX_OPT = {"IO", "HO", "MO"}


def classify(instrument: str, exchange: str, is_option: bool) -> str:
    """rb2612 → fut；IO2612-C-4000 → sv；IC2612 → cs；rb2612C3800 → sv；其他期权 → sv。"""
    import re
    base = re.sub(r"\d+.*$", "", instrument or "")
    if base.upper() in CS_FUT:
        return "cs"
    if base.upper() in ARB_FUT:
        return "arb"
    if is_option or base.split("_")[0].upper() in IDX_OPT:
        return "sv"
    return "fut"


def append_equity(rec: dict) -> None:
    """把本次快照追加到净值历史（同一分钟只留一条）。"""
    try:
        EQUITY.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        if EQUITY.exists():
            rows = [json.loads(x) for x in EQUITY.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [r for r in rows if r.get("minute") != rec["minute"]][-2000:]
        rows.append(rec)
        txt = chr(10).join(json.dumps(r, ensure_ascii=False) for r in rows) + chr(10)
        EQUITY.write_text(txt, encoding="utf-8")
    except Exception:
        pass
INSTR_CSV = LIVE / "instruments.csv"
_MULT: dict[str, int] = {}
_OPT: set[str] = set()


def _multiple(instrument: str) -> int:
    """合约乘数（从 instruments.csv 读；读不到就按 1 处理）。"""
    if not _MULT:
        try:
            import csv
            with open(INSTR_CSV, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    try:
                        _MULT[r["InstrumentID"]] = int(float(r["VolumeMultiple"] or 1))
                        if r.get("OptionsType"):
                            _OPT.add(r["InstrumentID"])
                    except Exception:
                        pass
        except Exception:
            pass
    return _MULT.get(instrument, 1)


def load_cfg(path: Path = CFG) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def snapshot(front: str, broker: str, investor: str, password: str,
             appid: str = "", authcode: str = "", timeout: float = 20.0) -> dict:
    from openctp_ctp import tdapi as t

    flow = Path(__file__).resolve().parents[1] / "execution" / "out" / "_flow_acct"
    flow.mkdir(parents=True, exist_ok=True)

    res = {"ok": False, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "front": front, "broker": broker, "investor": investor,
           "trading_day": "", "error": "",
           "account": {}, "positions": [], "orders": [], "trades": [], "summary": {}}
    ev = {k: threading.Event() for k in ("login", "settle", "acct", "pos", "ord", "trd")}
    api = None

    # CTP 查询有流控（同一秒只能一次），所以必须一问一答、串行推进
    def _q_account():
        q = t.CThostFtdcQryTradingAccountField()
        q.BrokerID, q.InvestorID = broker, investor
        api.ReqQryTradingAccount(q, 10)

    def _q_pos():
        q = t.CThostFtdcQryInvestorPositionField()
        q.BrokerID, q.InvestorID = broker, investor
        api.ReqQryInvestorPosition(q, 11)

    def _q_ord():
        q = t.CThostFtdcQryOrderField()
        q.BrokerID, q.InvestorID = broker, investor
        api.ReqQryOrder(q, 12)

    def _q_trd():
        q = t.CThostFtdcQryTradeField()
        q.BrokerID, q.InvestorID = broker, investor
        api.ReqQryTrade(q, 13)

    class Spi(t.CThostFtdcTraderSpi):
        def OnFrontConnected(self):
            if appid and authcode:
                r = t.CThostFtdcReqAuthenticateField()
                r.BrokerID, r.UserID, r.AppID, r.AuthCode = broker, investor, appid, authcode
                api.ReqAuthenticate(r, 1)
            else:
                self._login()

        def OnRspAuthenticate(self, f, i, n, last):
            if i and i.ErrorID:
                res["error"] = f"auth {i.ErrorID}:{i.ErrorMsg}"
                ev["login"].set()
            else:
                self._login()

        def _login(self):
            r = t.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 2)

        def OnRspUserLogin(self, f, i, n, last):
            eid = (i.ErrorID if i else 0) or 0
            if eid:
                res["error"] = f"login {eid}:{i.ErrorMsg}"
                ev["login"].set()
                return
            res["trading_day"] = str(f.TradingDay)
            res["front_id"], res["session_id"] = int(f.FrontID or 0), int(f.SessionID or 0)
            ev["login"].set()
            c = t.CThostFtdcSettlementInfoConfirmField()
            c.BrokerID, c.InvestorID = broker, investor
            api.ReqSettlementInfoConfirm(c, 3)

        def OnRspSettlementInfoConfirm(self, f, i, n, last):
            ev["settle"].set()
            _q_account()

        def OnRspQryTradingAccount(self, a, i, n, last):
            if a and not (i and i.ErrorID):
                res["account"] = {
                    "balance": float(a.Balance or 0), "available": float(a.Available or 0),
                    "margin": float(a.CurrMargin or 0), "frozen_margin": float(a.FrozenMargin or 0),
                    "close_profit": float(a.CloseProfit or 0), "position_profit": float(a.PositionProfit or 0),
                    "commission": float(a.Commission or 0), "deposit": float(a.Deposit or 0),
                    "withdraw": float(a.Withdraw or 0),
                    "pre_balance": float(getattr(a, "PreBalance", 0) or 0),
                    "risk_ratio": round(float(a.CurrMargin or 0) / max(1.0, float(a.Balance or 0)), 4),
                }
            if last:
                ev["acct"].set()
                time.sleep(0.3)
                _q_pos()          # 串行：资金回来再查持仓

        def OnRspQryInvestorPosition(self, p, i, n, last):
            if p and not (i and i.ErrorID):
                vol = int(p.Position or 0)
                if vol:
                    mult = _multiple(p.InstrumentID) or 1
                    cost = float(getattr(p, "OpenCost", 0) or 0) or float(p.PositionCost or 0)
                    res["positions"].append({
                        "leg": classify(p.InstrumentID, p.ExchangeID, p.InstrumentID in _OPT),
                        "instrument": p.InstrumentID, "exchange": p.ExchangeID,
                        "direction": "多" if p.PosiDirection == "2" else "空",
                        "volume": vol, "yd_volume": int(getattr(p, "YdPosition", 0) or 0),
                        "today": int(getattr(p, "TodayPosition", 0) or 0),
                        "multiple": mult,
                        "avg_price": round(cost / max(1, vol * mult), 4),
                        "position_cost": round(cost, 2),
                        "notional": round(cost, 2),
                        "position_profit": float(p.PositionProfit or 0),
                        "use_margin": float(p.UseMargin or 0),
                    })
            if last:
                ev["pos"].set()
                time.sleep(0.3)
                _q_ord()          # 再串行查委托

        def OnRspQryOrder(self, o, i, n, last):
            if o and not (i and i.ErrorID):
                res["orders"].append({
                    "instrument": o.InstrumentID, "exchange": o.ExchangeID,
                    "direction": "买" if o.Direction == "0" else "卖",
                    "offset": {"0": "开仓", "1": "平仓", "3": "平今", "4": "平昨"}.get(o.CombOffsetFlag, o.CombOffsetFlag),
                    "price": float(o.LimitPrice or 0), "volume": int(o.VolumeTotalOriginal or 0),
                    "traded": int(o.VolumeTraded or 0),
                    "status": {"0": "全部成交", "1": "部分成交（挂单中）", "2": "部分成交",
                               "3": "挂单中", "4": "未成交", "5": "已撤单",
                               "a": "未知", "b": "已撤单"}.get(o.OrderStatus, o.OrderStatus),
                    "status_raw": o.OrderStatus, "sys_id": (o.OrderSysID or "").strip(),
                    "time": o.InsertTime, "msg": o.StatusMsg,
                })
            if last:
                ev["ord"].set()
                time.sleep(0.3)
                _q_trd()          # 再串行查成交

        def OnRspQryTrade(self, tr, i, n, last):
            if tr and not (i and i.ErrorID):
                res["trades"].append({
                    "instrument": tr.InstrumentID, "exchange": tr.ExchangeID,
                    "direction": "买" if tr.Direction == "0" else "卖",
                    "offset": {"0": "开仓", "1": "平仓", "3": "平今", "4": "平昨"}.get(tr.OffsetFlag, tr.OffsetFlag),
                    "price": float(tr.Price or 0), "volume": int(tr.Volume or 0),
                    "time": tr.TradeTime, "trade_id": (tr.TradeID or "").strip(),
                    "order_sys_id": (tr.OrderSysID or "").strip(),
                })
            if last:
                ev["trd"].set()

        def OnRspError(self, i, n, last):
            if i and i.ErrorID:
                res.setdefault("api_errors", []).append(f"{i.ErrorID}:{i.ErrorMsg}")
                print(f"[account] OnRspError {i.ErrorID}:{i.ErrorMsg}", flush=True)

    api = t.CThostFtdcTraderApi.CreateFtdcTraderApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.SubscribePrivateTopic(t.THOST_TERT_QUICK)
    api.RegisterFront(front)
    api.Init()

    ev["login"].wait(timeout)
    if res["error"]:
        try:
            api.Release()
        except Exception:
            pass
        return res
    ev["settle"].wait(10)
    ev["acct"].wait(10)
    ev["pos"].wait(10)
    ev["ord"].wait(10)
    ev["trd"].wait(10)
    time.sleep(0.3)
    try:
        api.Release()
    except Exception:
        pass

    a = res["account"]
    res["summary"] = {
        "balance": a.get("balance", 0), "available": a.get("available", 0),
        "margin": a.get("margin", 0), "margin_usage": a.get("risk_ratio", 0),
        "equity": round(a.get("balance", 0) + a.get("position_profit", 0), 2),
        "position_count": len(res["positions"]),
        "order_count": len(res["orders"]),
        "trade_count": len(res["trades"]),
        "fill_volume": sum(x["volume"] for x in res["trades"]),
        "pending_orders": sum(1 for o in res["orders"] if o["status_raw"] in ("1", "2", "3", "4")),
        "position_profit": a.get("position_profit", 0),
        "close_profit": a.get("close_profit", 0),
        "commission": a.get("commission", 0),
    }
    res["ok"] = bool(res["trading_day"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctp_account")
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--front", default="")
    ap.add_argument("--broker", default="")
    ap.add_argument("--investor", default="")
    ap.add_argument("--password", default="")
    ap.add_argument("--appid", default=None)
    ap.add_argument("--authcode", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_cfg(Path(a.config))
    front = a.front or cfg.get("trade_front") or ""
    broker = a.broker or cfg.get("broker_id") or ""
    investor = a.investor or cfg.get("investor") or ""
    password = a.password or cfg.get("password") or ""
    appid = cfg.get("appid", "") if a.appid is None else a.appid
    authcode = cfg.get("authcode", "") if a.authcode is None else a.authcode
    if not front:
        print("[account] 没有交易前置地址（execution/out/live/ctp.json）", flush=True)
        return 2

    r = snapshot(front, broker, investor, password, appid, authcode)
    if r.get("ok"):
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        s0, a0 = r["summary"], r["account"]
        append_equity({
            "ts": r["ts"], "minute": r["ts"][:16], "trading_day": r["trading_day"],
            "balance": round(a0.get("balance", 0), 2),
            "available": round(a0.get("available", 0), 2),
            "margin": round(a0.get("margin", 0), 2),
            "equity": round(s0.get("equity", 0), 2),
            "position_profit": round(s0.get("position_profit", 0), 2),
            "close_profit": round(s0.get("close_profit", 0), 2),
            "commission": round(s0.get("commission", 0), 2),
            "positions": s0.get("position_count", 0),
        })
    if a.json:
        print(json.dumps(r, ensure_ascii=False))
        return 0 if r.get("ok") else 1
    if a.quiet:
        return 0 if r.get("ok") else 1

    if not r.get("ok"):
        print(f"[account] 失败：{r.get('error') or '超时无回调'}", flush=True)
        return 1
    s, acc = r["summary"], r["account"]
    print(f"[account] {broker}/{investor}  交易日 {r['trading_day']}  FrontID={r.get('front_id')}")
    print(f"[account] 余额 {acc['balance']:,.2f}  可用 {acc['available']:,.2f}  "
          f"保证金 {acc['margin']:,.2f}（占用 {acc['risk_ratio']*100:.1f}%）")
    print(f"[account] 持仓浮盈 {acc['position_profit']:,.2f}  平仓盈亏 {acc['close_profit']:,.2f}  "
          f"手续费 {acc['commission']:,.2f}  动态权益 {s['equity']:,.2f}")
    if r["positions"]:
        print(f"[account] 持仓 {len(r['positions'])} 条：")
        for p in r["positions"]:
            print(f"   {p['instrument']:10s} {p['direction']} {p['volume']:>3d} 手  "
                  f"成本 {p['avg_price']:>10.2f}  浮盈 {p['position_profit']:>10.2f}  "
                  f"保证金 {p['use_margin']:>10.2f}")
    else:
        print("[account] 持仓：空")
    if r["orders"]:
        print(f"[account] 委托 {len(r['orders'])} 条（未成交 {s['pending_orders']}）：")
        for o in r["orders"][-6:]:
            print(f"   {o['time']} {o['instrument']:12s} {o['direction']}{o['offset']:4s} "
                  f"{o['price']:>10.1f} × {o['traded']}/{o['volume']}  {o['status']}")
    else:
        print("[account] 委托：无")
    if r.get("trades"):
        print(f"[account] 成交 {len(r['trades'])} 笔（{s.get('fill_volume', 0)} 手）：")
        for t2 in r["trades"][-6:]:
            print(f"   {t2['time']} {t2['instrument']:12s} {t2['direction']}{t2['offset']:4s} "
                  f"{t2['price']:>10.1f} × {t2['volume']}  #{t2['trade_id']}")
    else:
        print("[account] 成交：无")
    if r["positions"]:
        agg = {}
        for p2 in r["positions"]:
            k = p2.get("leg", "fut")
            d = agg.setdefault(k, {"lots": 0, "margin": 0.0, "pnl": 0.0})
            d["lots"] += p2["volume"]
            d["margin"] += p2["use_margin"]
            d["pnl"] += p2["position_profit"]
        print("[account] 按腿汇总：" + "  ".join(
            f"{k} {v['lots']}手/保证金{v['margin']:,.0f}/浮盈{v['pnl']:+,.0f}" for k, v in agg.items()))
    print(f"[account] 已写 {OUT}（净值历史 {EQUITY.name}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
