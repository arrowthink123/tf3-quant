"""模拟交易系统：本地 HTTP 服务（只用标准库）。

启动
    .venv\\Scripts\\python.exe -X utf8 -m sim.server            # 默认 http://127.0.0.1:8765
    sim\\run.bat                                             # 一键启动 + 打开浏览器
接口
    GET  /                  行情/下单页面
    GET  /api/meta          可选标的与周期
    POST /api/load          {symbol, period, equity, fill, strategy}
    GET  /api/state         当前状态（含最近 300 根 bar）
    POST /api/order         {side, lots, kind, price, note}
    POST /api/ctrl          {action: play|pause|step|speed|seek|reset, value}
    POST /api/strategy      {name}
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

from sim import data as D          # noqa: E402
from sim import strategies as St    # noqa: E402
from sim.engine import STRATS, Engine, Order  # noqa: E402

WEB = Path(__file__).parent / "web"
LOCK = threading.Lock()
CACHE: dict[tuple[str, str], "pd.DataFrame"] = {}          # noqa: F821
STATE = {"eng": None, "playing": False, "speed": 6.0, "last": 0.0}


def new_engine(symbol="AG0", period="15m", equity=1_000_000.0, fill="next_open",
               strategy="none", start=300):
    strat_obj = St.make(strategy) if strategy in St.REGISTRY else strategy
    eng = Engine(symbol, period, equity0=float(equity), fill=fill, strat=strat_obj)
    n = int(max(0, min(int(start), len(eng.c) - 1)))
    eng.reset_to(n)
    return eng


def ticker() -> None:
    """按 speed（根/秒）推进。"""
    while True:
        time.sleep(0.05)
        if not STATE["playing"] or STATE["eng"] is None:
            continue
        now = time.time()
        gap = now - STATE["last"]
        per = STATE["speed"]
        if per <= 0:
            continue
        n = max(1, int(round(gap * per)))
        n = min(n, max(1, int(per * 2)))
        with LOCK:
            if not STATE["playing"]:
                continue
            eng = STATE["eng"]
            done = False
            for _ in range(n):
                if not eng.step():
                    done = True
                    break
            STATE["last"] = now
            if done:
                STATE["playing"] = False


def _clean(o):
    """把 NaN/Inf 换成 None（浏览器 JSON.parse 不接受 NaN）。"""
    import math
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):     # numpy 标量
        try:
            return _clean(o.item())
        except Exception:                                          # noqa: BLE001
            return str(o)
    return o


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # 静音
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
        if p in ("/", "/index.html") or p.endswith((".html", ".js", ".css", ".png")):
            f = WEB / (p.lstrip("/") or "index.html")
            if p in ("/", ""):
                f = WEB / "index.html"
            if not f.exists():
                return self._send(404, b"index.html missing", "text/plain")
            return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
        if p == "/api/meta":
            return self._json(dict(catalog=D.catalog(), strategies=[
                dict(name=k, label=v.label, params=v.params) for k, v in St.REGISTRY.items()],
                periods=list(D.PERIOD_FILE)))
        if p == "/api/watch":
            from urllib.parse import parse_qs
            q = parse_qs(urlparse(self.path).query)
            syms = (q.get("symbols", [""])[0] or "").split(",")
            at = q.get("at", [""])[0]
            import pandas as pd
            t = pd.Timestamp(at) if at else None
            out = []
            for s0 in syms:
                s0 = s0.strip()
                if not s0:
                    continue
                period = "15m"
                key = (s0, period)
                if key not in CACHE:
                    try:
                        CACHE[key] = D.load_bars(s0, period)
                    except Exception:
                        CACHE[key] = None
                df = CACHE[key]
                if df is None or not len(df):
                    continue
                sub = df if t is None else df[df["dt"] <= t]
                if not len(sub):
                    continue
                r = sub.iloc[-1]
                prev = sub.iloc[-2] if len(sub) > 1 else r
                out.append(dict(symbol=s0, dt=str(r["dt"])[:19], last=float(r["c"]),
                                chg=float((r["c"] / prev["c"] - 1) * 100) if prev["c"] else 0.0,
                                high=float(r["h"]), low=float(r["l"]), vol=float(r["v"])))
            return self._json(dict(quotes=out))
        if p == "/api/state":
            with LOCK:
                eng = STATE["eng"]
                if eng is None:
                    STATE["eng"] = eng = new_engine()
                st = eng.state()
                st.update(playing=STATE["playing"], speed=STATE["speed"])
            return self._json(st)
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        if p == "/api/load":
            with LOCK:
                STATE["playing"] = False
                try:
                    STATE["eng"] = new_engine(body.get("symbol", "AG0"), body.get("period", "15m"),
                                              body.get("equity", 1_000_000.0),
                                              body.get("fill", "next_open"),
                                              body.get("strategy", "none"),
                                              body.get("start", 300))
                except Exception as e:                                    # noqa: BLE001
                    return self._json(dict(ok=False, msg=str(e)), 400)
            return self._json(dict(ok=True))
        if p == "/api/order":
            with LOCK:
                eng = STATE["eng"]
                if eng is None:
                    return self._json(dict(ok=False, msg="未加载"), 400)
                try:
                    side = 1 if int(body["side"]) > 0 else -1
                    lots = max(1, int(body.get("lots", 1)))
                    kind = body.get("kind", "market")
                    price = float(body["price"]) if body.get("price") not in (None, "", 0) else None
                except Exception as e:                                    # noqa: BLE001
                    return self._json(dict(ok=False, msg=f"参数错 {e}"), 400)
                eng.submit(Order(side, lots, kind=kind, price=price, note="手动"))
                msg = "已挂单，下一根开盘成交" if kind == "market" else f"限价 {price} 挂单"
            return self._json(dict(ok=True, msg=msg))
        if p == "/api/ctrl":
            a = body.get("action")
            with LOCK:
                eng = STATE["eng"]
                if a == "play":
                    if eng is not None and eng.i + 1 < len(eng.c):
                        STATE["playing"] = True
                        STATE["last"] = time.time()
                elif a == "pause":
                    STATE["playing"] = False
                elif a == "step":
                    STATE["playing"] = False
                    if eng is not None:
                        eng.step()
                elif a == "speed":
                    STATE["speed"] = max(1.0, float(body.get("value", 6)))
                elif a == "seek":
                    if eng is not None:
                        STATE["playing"] = False
                        target = int(body.get("value", 0))
                        eng.reset_to(target)
                elif a == "reset":
                    if eng is not None:
                        eng.reset()
            return self._json(dict(ok=True))
        if p == "/api/cancel":
            with LOCK:
                eng = STATE["eng"]
                ok = bool(eng and eng.cancel(body.get("id", 0)))
            return self._json(dict(ok=ok))
        if p == "/api/strategy":
            with LOCK:
                eng = STATE["eng"]
                if eng is None:
                    return self._json(dict(ok=False, msg="未加载"), 400)
                nm = body.get("name", "none")
                eng.strategy = St.make(nm, **(body.get("params") or {})) if nm in St.REGISTRY else STRATS["none"]
                eng.strategy.on_start(eng)
                STATE["playing"] = False
            return self._json(dict(ok=True, label=eng.strategy.label))
        return self._send(404, b"not found", "text/plain")


def serve(port: int = 8765) -> None:
    threading.Thread(target=ticker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[sim] http://127.0.0.1:{port}  (Ctrl+C 退出)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[sim] bye")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    serve(a.port)
