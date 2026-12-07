# -*- coding: utf-8 -*-
"""持仓实时刷新：最新价 + 浮动盈亏（给 C/S 终端和 V3 看板）

做的事
------
1. 读 `execution/out/live/ctp_account.json` 里的持仓合约，用**行情口**订阅它们
2. 每 `--interval` 秒用最新 tick 重算浮动盈亏，刷新终端表格，并写
   `execution/out/live/ctp_account_live.json`（V3 看板优先读这个文件）
3. 每 `--snapshot-sec` 秒重新跑一次 `execution.ctp_account`（交易口），
   同步资金/持仓/委托/成交，防止手工开平仓后这里还在用旧持仓

为什么这么做
------------
* 动态权益/浮动盈亏必须用**最新价**算，柜台的 `PositionProfit` 常常滞后或为 0
  （当天新开的仓尤其明显）。
* 资金/持仓用交易口查（每 30 秒一次足够），行情用行情口长连（2 秒刷新）。
* 交易口和行情口分开，互不干扰；行情断了自动重连。

用法
----
    :: 前台常驻（默认 2 秒刷新价格、30 秒重查持仓）
    .venv\\Scripts\\python.exe -m execution.ctp_live

    :: 只刷一次（给脚本/看板用）
    .venv\\Scripts\\python.exe -m execution.ctp_live --once

    :: 调频率
    .venv\\Scripts\\python.exe -m execution.ctp_live --interval 3 --snapshot-sec 60
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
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
SNAP = LIVE / "ctp_account.json"
OUT = LIVE / "ctp_account_live.json"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
BAD = 1e15

QUOTES: dict[str, dict] = {}
QUOTE_LOCK = threading.Lock()
MD = {"api": None, "subscribed": set(), "ok": False, "err": ""}


# ------------------------------------------------------------------ 行情
def md_start(codes: list[str]) -> None:
    from openctp_ctp import mdapi as m

    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    flow = ROOT / "execution" / "out" / "_flow_live_md"
    flow.mkdir(parents=True, exist_ok=True)

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            r = m.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = cfg["broker_id"], cfg["investor"], cfg["password"]
            MD["api"].ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last):
            if i and i.ErrorID:
                MD["err"] = f"{i.ErrorID}:{i.ErrorMsg}"
                return
            MD["ok"] = True
            codes2 = sorted(MD["subscribed"])
            if codes2:
                MD["api"].SubscribeMarketData([c.encode() for c in codes2], len(codes2))

        def OnFrontDisconnected(self, n):
            MD["ok"] = False
            MD["err"] = f"disconnected {n}"
            # 断线 3 秒后重连
            threading.Timer(3.0, _reconnect).start()

        def OnRtnDepthMarketData(self, f):
            try:
                last = float(f.LastPrice)
                bid = float(f.BidPrice1)
                ask = float(f.AskPrice1)
                if last <= 0:
                    last = bid if 0 < bid < BAD else (ask if 0 < ask < BAD else 0)
                rec = {"last": last,
                       "bid": 0.0 if bid >= BAD else bid,
                       "ask": 0.0 if ask >= BAD else ask,
                       "time": str(f.UpdateTime), "ts": time.time()}
                with QUOTE_LOCK:
                    QUOTES[f.InstrumentID] = rec
            except Exception:
                pass

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow))
    MD["api"] = api          # 必须在 Init 之前赋值：回调线程可能立刻触发
    MD["subscribed"] = set(codes)
    spi = Spi()              # 必须持有 Python 引用，否则对象被回收 → 回调永远不来
    MD["spi"] = spi
    api.RegisterSpi(spi)
    api.RegisterFront(cfg["md_front"])
    api.Init()


def _reconnect():
    try:
        codes = sorted(MD["subscribed"])
        if MD.get("api"):
            try:
                MD["api"].Release()
            except Exception:
                pass
        md_start(codes)
    except Exception as e:
        print(f"[live] 行情重连失败：{e}", flush=True)


def md_sync(codes: list[str]) -> None:
    """持仓变化时补订阅新合约。"""
    new = [c for c in codes if c not in MD["subscribed"]]
    if not new:
        return
    MD["subscribed"].update(new)
    if MD.get("api") and MD["ok"]:
        try:
            MD["api"].SubscribeMarketData([c.encode() for c in new], len(new))
            print(f"[live] 补订阅 {', '.join(new)}", flush=True)
        except Exception as e:
            print(f"[live] 订阅失败：{e}", flush=True)


# ------------------------------------------------------------------ 快照
def refresh_snapshot() -> dict:
    """跑一次交易口快照（子进程，失败不影响行情循环）。"""
    try:
        subprocess.run([str(PY), "-m", "execution.ctp_account", "--quiet"],
                       cwd=str(ROOT), timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"[live] 账户快照失败：{e}", flush=True)
    try:
        return json.loads(SNAP.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ------------------------------------------------------------------ 计算
def build_live(snap: dict) -> dict:
    acct = snap.get("account") or {}
    positions = []
    with QUOTE_LOCK:
        quotes = dict(QUOTES)
    total_pnl = 0.0
    margin = 0.0
    for p in snap.get("positions") or []:
        inst = p.get("instrument")
        sign = 1 if str(p.get("direction")) == "多" else -1
        vol = int(p.get("volume") or 0)
        mult = float(p.get("multiple") or 0)
        avg = float(p.get("avg_price") or 0)
        q = quotes.get(inst) or {}
        last = float(q.get("last") or 0)
        age = (time.time() - q["ts"]) if q.get("ts") else None
        live_pnl = (last - avg) * sign * vol * mult if (last > 0 and mult > 0) else 0.0
        total_pnl += live_pnl
        margin += float(p.get("use_margin") or 0)
        positions.append({**p,
                          "last": round(last, 4),
                          "quote_age": round(age, 1) if age is not None else None,
                          "live_pnl": round(live_pnl, 2),
                          "pnl_counter": p.get("position_profit")})
    positions.sort(key=lambda x: (x.get("leg") or "", x.get("instrument") or ""))
    bal = float(acct.get("balance") or 0)
    summary = {
        "balance": bal,
        "available": float(acct.get("available") or 0),
        "margin": round(margin, 2),
        "margin_usage": round(margin / bal, 4) if bal else 0,
        "live_pnl": round(total_pnl, 2),
        "equity_live": round(bal + total_pnl, 2),
        "positions": len(positions),
        "quote_ok": sum(1 for p in positions if (p.get("quote_age") or 1e9) < 15),
    }
    return {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": "ctp_live",
            "trading_day": snap.get("trading_day"),
            "broker": snap.get("broker"), "investor": snap.get("investor"),
            "md": {"ok": MD["ok"], "err": MD["err"], "subscribed": len(MD["subscribed"])},
            "account": acct, "positions": positions, "summary": summary,
            "orders": snap.get("orders") or [], "trades": snap.get("trades") or []}


def render(live: dict) -> str:
    s = live["summary"]
    lines = []
    lines.append(f"tf3 持仓实时   {live['ts']}   行情={'OK' if live['md']['ok'] else '断开'}"
                 f"  订阅 {live['md']['subscribed']}")
    lines.append(f"余额 {s['balance']:>15,.2f}  可用 {s['available']:>15,.2f}  "
                 f"保证金 {s['margin']:>12,.0f} ({s['margin_usage']:.1%})")
    lines.append(f"浮动盈亏 {s['live_pnl']:>+13,.2f}   动态权益 {s['equity_live']:>15,.2f}   "
                 f"报价正常 {s['quote_ok']}/{s['positions']}")
    lines.append("-" * 118)
    lines.append(f"{'合约':<11}{'方向':<4}{'手':>3}{'成本':>12}{'最新':>12}{'涨跌':>9}"
                 f"{'浮动盈亏':>14}{'保证金':>12}{'报价龄':>8}")
    lines.append("-" * 118)
    for p in live["positions"]:
        sign = 1 if str(p.get("direction")) == "多" else -1
        chg = (p["last"] - float(p.get("avg_price") or 0)) * sign if p.get("last") else 0
        age = p.get("quote_age")
        lines.append(f"{p.get('instrument',''):<11}{p.get('direction',''):<4}"
                     f"{int(p.get('volume') or 0):>3}{float(p.get('avg_price') or 0):>12,.2f}"
                     f"{p.get('last') or 0:>12,.2f}{chg:>+9,.2f}"
                     f"{p.get('live_pnl') or 0:>+14,.2f}{float(p.get('use_margin') or 0):>12,.0f}"
                     f"{(f'{age:.0f}s' if age is not None else '-'):>8}")
    lines.append("-" * 118)
    if not live["positions"]:
        lines.append("（当前没有持仓）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(prog="ctp_live", description="持仓最新价 + 浮动盈亏刷新")
    ap.add_argument("--interval", type=float, default=2.0, help="价格/盈亏刷新间隔")
    ap.add_argument("--snapshot-sec", type=float, default=30.0, help="重查持仓/资金间隔")
    ap.add_argument("--once", action="store_true", help="只刷一次就退出")
    ap.add_argument("--no-clear", action="store_true", help="不滚屏（写日志用）")
    a = ap.parse_args()

    snap = refresh_snapshot()
    if not snap:
        print(f"[live] 读不到 {SNAP}，先跑一次：python -m execution.ctp_account", flush=True)
        return 1
    codes = [p["instrument"] for p in (snap.get("positions") or []) if p.get("instrument")]
    if codes:
        print(f"[live] 订阅 {len(codes)} 个持仓合约 ...", flush=True)
        md_start(codes)
    else:
        print("[live] 当前无持仓，只刷新账户", flush=True)

    if a.once:
        # 交易时段等首笔 tick（最多 12 秒）；非交易时段没 tick，最多等 2 秒
        n = time.localtime()
        hm = n.tm_hour * 60 + n.tm_min
        in_session = (9 * 60 + 15 <= hm <= 11 * 60 + 30) or (13 * 60 <= hm <= 15 * 60)
        limit = 12 if in_session else 2
        t0 = time.time()
        while time.time() - t0 < limit and not QUOTES:
            time.sleep(0.5)
        live = build_live(snap)
        OUT.write_text(json.dumps(live, ensure_ascii=False, indent=1), encoding="utf-8")
        print(render(live), flush=True)
        return 0

    # 后台：定期重新查持仓（交易口）
    stop = threading.Event()

    def _snap_loop():
        nonlocal snap
        while not stop.wait(a.snapshot_sec):
            s = refresh_snapshot()
            if s:
                snap = s
                md_sync([p["instrument"] for p in (s.get("positions") or []) if p.get("instrument")])

    threading.Thread(target=_snap_loop, daemon=True).start()

    try:
        while True:
            live = build_live(snap)
            try:
                OUT.write_text(json.dumps(live, ensure_ascii=False, indent=1), encoding="utf-8")
            except Exception as e:
                print(f"[live] 写 {OUT.name} 失败：{e}", flush=True)
            text = render(live)
            print(("\033[2J\033[H" if not a.no_clear else "") + text, flush=True)
            time.sleep(max(0.5, a.interval))
    except KeyboardInterrupt:
        print("\n[live] 已停止", flush=True)
    finally:
        stop.set()
        try:
            if MD.get("api"):
                MD["api"].Release()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
