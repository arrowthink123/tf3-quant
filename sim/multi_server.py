"""多品种组合账户：本地 HTTP 服务（只用标准库）。

启动
    .venv\\Scripts\\python.exe -X utf8 -m sim.multi_server          # http://127.0.0.1:8766
    sim\\run_multi.bat
接口
    GET  /                  多品种回放页
    GET  /api/mmeta         品种清单 / 策略 / 周期
    POST /api/mload         {symbols:[...], period, equity, strategy, params, start}
    GET  /api/mstate        组合账户状态（含主图 K 线 + 组合净值曲线）
    POST /api/morder        {symbol, side, lots, kind, price, offset}
    POST /api/mctrl         {action: play|pause|step|speed|seek|reset, value}
    POST /api/mfocus        {symbol}
    POST /api/mstrategy     {symbol|all, name, params}
    POST /api/mcancel       {id}
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from sim import data as D                             # noqa: E402
from sim import strategies as St                       # noqa: E402
from sim.engine import Order                            # noqa: E402
from sim.multi import DEFAULT, MultiEngine             # noqa: E402

WEB = Path(__file__).parent / "web"
LOCK = threading.Lock()
STATE = {"me": None, "playing": False, "speed": 4.0, "last": 0.0, "focus": DEFAULT[0]}


def _clean(o):
    import math
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return _clean(o.item())
        except Exception:                                   # noqa: BLE001
            return str(o)
    return o


def new_multi(symbols=None, period="1d", equity=1_000_000.0, strategy="atrchan",
              params=None, start=250, adj=True):
    syms = symbols or DEFAULT
    if isinstance(syms, str):
        syms = [s for s in syms.split(",") if s.strip()]
    me = MultiEngine(syms, period, float(equity), strategy, params or {}, adj=adj)
    me.arm(max(0, me.T - int(start)))
    return me


def ticker() -> None:
    while True:
        time.sleep(0.05)
        if not STATE["playing"] or STATE["me"] is None:
            continue
        now = time.time()
        per = STATE["speed"]
        if per <= 0:
            continue
        n = max(1, min(int(round((now - STATE["last"]) * per)), max(1, int(per * 2))))
        with LOCK:
            if not STATE["playing"]:
                continue
            me = STATE["me"]
            done = False
            for _ in range(n):
                if not me.step():
                    done = True
                    break
            STATE["last"] = now
            if done:
                STATE["playing"] = False


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(_clean(obj), ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "") or p.endswith((".html", ".js", ".css", ".png")):
            f = WEB / ("multi.html" if p in ("/", "") else p.lstrip("/"))
            if not f.exists():
                return self._send(404, "页面缺失".encode(), "text/plain; charset=utf-8")
            return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
        if p == "/api/mmeta":
            return self._json(dict(
                symbols=catalog(), default=DEFAULT, periods=list(D.PERIOD_FILE),
                strategies=[dict(name=k, label=v.label, params=v.params)
                            for k, v in St.REGISTRY.items()]))
        if p == "/api/mstate":
            with LOCK:
                me = STATE["me"]
                if me is None:
                    STATE["me"] = me = new_multi()
                st = me.state(STATE["focus"])
                st.update(playing=STATE["playing"], speed=STATE["speed"])
                st["max_open"] = me.max_open(STATE["focus"])
            return self._json(st)
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:                                        # noqa: BLE001
            body = {}
        if p == "/api/mload":
            with LOCK:
                STATE["playing"] = False
                try:
                    STATE["me"] = new_multi(body.get("symbols"), body.get("period", "1d"),
                                            body.get("equity", 1_000_000.0),
                                            body.get("strategy", "atrchan"),
                                            body.get("params") or {},
                                            body.get("start", 250),
                                            body.get("adj", True))
                    STATE["focus"] = next(iter(STATE["me"].legs))
                except Exception as e:                            # noqa: BLE001
                    return self._json(dict(ok=False, msg=str(e)), 400)
            return self._json(dict(ok=True, focus=STATE["focus"]))
        if p == "/api/mfocus":
            with LOCK:
                s = str(body.get("symbol", "")).upper()
                if STATE["me"] is not None and s in STATE["me"].legs:
                    STATE["focus"] = s
            return self._json(dict(ok=True, focus=STATE["focus"]))
        if p == "/api/morder":
            with LOCK:
                me = STATE["me"]
                if me is None:
                    return self._json(dict(ok=False, msg="未加载"), 400)
                sym = str(body.get("symbol", STATE["focus"])).upper()
                if sym not in me.legs:
                    return self._json(dict(ok=False, msg=f"未知品种 {sym}"), 400)
                try:
                    side = 1 if int(body["side"]) > 0 else -1
                    lots = max(1, int(body.get("lots", 1)))
                    kind = body.get("kind", "market")
                    price = float(body["price"]) if body.get("price") not in (None, "", 0) else None
                except Exception as e:                            # noqa: BLE001
                    return self._json(dict(ok=False, msg=f"参数错 {e}"), 400)
                off = body.get("offset", "auto")
                me.submit(me.legs[sym], Order(side, lots, kind=kind, price=price,
                                              note=body.get("note") or "手动", offset=off))
                msg = "已挂单，下一根开盘成交" if kind != "limit" else f"限价 {price} 挂单"
            return self._json(dict(ok=True, msg=msg))
        if p == "/api/mcancel":
            with LOCK:
                me = STATE["me"]
                ok = bool(me and me.cancel(body.get("id", 0)))
            return self._json(dict(ok=ok))
        if p == "/api/mctrl":
            a = body.get("action")
            with LOCK:
                me = STATE["me"]
                if a == "play":
                    if me is not None and me.t + 1 < me.T:
                        STATE["playing"] = True
                        STATE["last"] = time.time()
                elif a == "pause":
                    STATE["playing"] = False
                elif a == "step":
                    STATE["playing"] = False
                    if me is not None:
                        me.step()
                elif a == "speed":
                    STATE["speed"] = max(1.0, float(body.get("value", 4)))
                elif a == "seek":
                    if me is not None:
                        STATE["playing"] = False
                        me.arm(int(body.get("value", 0)))
                elif a == "reset":
                    if me is not None:
                        STATE["playing"] = False
                        me.arm(me.trade_from)
            return self._json(dict(ok=True))
        if p == "/api/mstrategy":
            with LOCK:
                me = STATE["me"]
                if me is None:
                    return self._json(dict(ok=False, msg="未加载"), 400)
                nm = body.get("name", "none")
                params = body.get("params") or {}
                tgt = str(body.get("symbol", "all")).upper()
                legs = [me.legs[tgt]] if tgt in me.legs else list(me.legs.values())
                from sim.engine import STRATS
                for lg in legs:
                    lg.strategy = (St.make(nm, **params) if nm in St.REGISTRY
                                   else STRATS.get(nm, STRATS["none"]))
                    lg.orders.clear()
                STATE["playing"] = False
            return self._json(dict(ok=True, label=legs[0].strategy.label))
        return self._send(404, b"not found", "text/plain")


def catalog() -> list[dict]:
    """日线品种清单（按数据长度降序，前 30 个）。"""
    import pandas as pd
    d = pd.read_parquet(D.DB / "main_vendor.parquet", columns=["date", "prod"])
    g = d.groupby("prod").size().sort_values(ascending=False).head(30)
    p = D.products()
    out = []
    for prod, n in g.items():
        prod = str(prod).upper()
        nm = str(p.loc[prod, "name"]) if prod in p.index else prod
        out.append(dict(symbol=f"{prod}0", prod=prod, name=nm, bars=int(n)))
    return out


def serve(port: int = 8766) -> None:
    threading.Thread(target=ticker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[sim.multi] http://127.0.0.1:{port}  (Ctrl+C 退出)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[sim.multi] bye")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    serve(a.port)
