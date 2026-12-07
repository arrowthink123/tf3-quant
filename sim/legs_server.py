"""四腿组合回放终端：服务端（标准库，无第三方依赖）。

启动
    .venv\\Scripts\\python.exe -X utf8 -m sim.legs_server          # http://127.0.0.1:8790
接口
    GET /                          组合回放页面
    GET /api/meta                  日期轴、四腿权重、净值序列、统计
    GET /api/day?i=0               第 i 天的净值/各腿盈亏/全部持仓
    GET /api/prices?i=0            当天全部品种收盘价（给行情面板）
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "sim" / "out"
WEB = Path(__file__).parent / "web"
LOCK = threading.Lock()
PLAY = {"playing": False, "speed": 3.0, "i": 0, "last": 0.0}

BOOK = pd.read_parquet(OUT / "book_daily.parquet")
POS = pd.read_parquet(OUT / "book_positions.parquet")
PRICE = pd.read_parquet(OUT / "book_prices.parquet")
META = json.loads((OUT / "book_meta.json").read_text(encoding="utf-8"))
POS["date"] = pd.to_datetime(POS["date"])
POS_BY_DATE = {d: g for d, g in POS.groupby("date")}
DATES = list(BOOK["date"])


def _num(x) -> float:
    try:
        return float(x)
    except Exception:                                            # noqa: BLE001
        return 0.0


def day_payload(i: int) -> dict:
    i = max(0, min(int(i), len(BOOK) - 1))
    row = BOOK.iloc[i]
    d = row["date"]
    g = POS_BY_DATE.get(d, pd.DataFrame(columns=["leg", "symbol", "side", "lots", "entry", "px", "pnl", "margin", "note"]))
    pos = []
    for r in g.itertuples():
        pos.append(dict(leg=r.leg, symbol=str(r.symbol), side=int(r.side), lots=int(r.lots),
                        entry=round(_num(r.entry), 2), px=round(_num(r.px), 2),
                        pnl=round(_num(r.pnl), 0), margin=round(_num(r.margin), 0), note=str(r.note)))
    legs = {k: round(_num(row[k]), 0) for k in ("trend", "sv", "arb", "cs")}
    cum = {k: round(float(BOOK[k].iloc[: i + 1].sum()), 0) for k in ("trend", "sv", "arb", "cs")}
    return dict(i=i, date=str(d)[:10], n=len(BOOK),
                equity=round(_num(row["equity"]), 0), dd=round(_num(row["dd"]) * 100, 2),
                day_pnl=legs, day_total=round(_num(row["total"]), 0),
                cum=cum, cum_total=round(float(BOOK["total"].iloc[: i + 1].sum()), 0),
                positions=pos,
                pos_count=len(pos),
                margin=round(sum(p["margin"] for p in pos), 0),
                float_pnl=round(sum(p["pnl"] for p in pos), 0),
                playing=PLAY["playing"], speed=PLAY["speed"])


def prices_payload(i: int) -> dict:
    i = max(0, min(int(i), len(PRICE) - 1))
    d = PRICE.index[i]
    row = PRICE.iloc[i].dropna()
    prev = PRICE.iloc[i - 1] if i > 0 else row
    out = []
    for p, v in row.items():
        pv = _num(prev.get(p, v))
        chg = (v / pv - 1) * 100 if pv else 0.0
        out.append(dict(prod=str(p), px=round(float(v), 2), chg=round(float(chg), 2)))
    out.sort(key=lambda x: -abs(x["chg"]))
    return dict(date=str(d)[:10], quotes=out[:60], n=len(out))


def ticker() -> None:
    while True:
        time.sleep(0.05)
        if not PLAY["playing"]:
            continue
        now = time.time()
        gap = now - PLAY["last"]
        if gap < 1.0 / max(PLAY["speed"], 0.1):
            continue
        step = max(1, int(gap * PLAY["speed"]))
        PLAY["i"] = min(len(BOOK) - 1, PLAY["i"] + step)
        PLAY["last"] = now
        if PLAY["i"] >= len(BOOK) - 1:
            PLAY["playing"] = False


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        return

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(_clean(obj), ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        q = parse_qs(u.query)
        if p in ("/", "/index.html", "/legs.html", "/legs"):
            return self._send(200, (WEB / "legs.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/meta":
            eq = BOOK["equity"].astype(float).round(0).tolist()
            dd = (BOOK["dd"] * 100).round(2).tolist()
            legs = {k: BOOK[k].cumsum().round(0).tolist() for k in ("trend", "sv", "arb", "cs")}
            return self._json(dict(meta=META, dates=[str(d)[:10] for d in DATES],
                                   equity=eq, dd=dd, legs_cum=legs, pos_total=int(len(POS)),
                                   playing=PLAY["playing"], speed=PLAY["speed"]))
        if p == "/api/day":
            arg = q.get("i", [None])[0]
            return self._json(day_payload(int(arg) if arg is not None else PLAY["i"]))
        if p == "/api/prices":
            arg = q.get("i", [None])[0]
            return self._json(prices_payload(int(arg) if arg is not None else PLAY["i"]))
        if p == "/api/ctrl":
            a = q.get("action", [""])[0]
            with LOCK:
                if a == "play":
                    PLAY["playing"] = True
                    PLAY["last"] = time.time()
                    PLAY["i"] = PLAY["i"] if PLAY["i"] < len(BOOK) - 1 else 0
                elif a == "pause":
                    PLAY["playing"] = False
                elif a == "step":
                    PLAY["playing"] = False
                    PLAY["i"] = min(len(BOOK) - 1, PLAY["i"] + 1)
                elif a == "seek":
                    PLAY["i"] = max(0, min(int(q.get("i", ["0"])[0]), len(BOOK) - 1))
                elif a == "speed":
                    PLAY["speed"] = max(0.5, float(q.get("v", ["3"])[0]))
                elif a == "reset":
                    PLAY["i"] = 0
                    PLAY["playing"] = False
            return self._json(dict(ok=True, i=PLAY["i"], playing=PLAY["playing"], speed=PLAY["speed"]))
        return self._send(404, b"not found", "text/plain")


def _clean(o):
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return _clean(o.item())
        except Exception:                                        # noqa: BLE001
            return str(o)
    return o


def serve(port: int = 8790) -> None:
    threading.Thread(target=ticker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[legs] http://127.0.0.1:{port}  （Ctrl+C 退出）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[legs] bye")


if __name__ == "__main__":
    ap_port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
    serve(ap_port)
