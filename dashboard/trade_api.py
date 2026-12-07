# -*- coding: utf-8 -*-
"""手动交易 API（给 /trade 页面用）

    GET  /api/trade/search?q=rb        合约搜索（柜台合约表，只含期货）
    GET  /api/trade/quote?instrument=  取最新盘口（行情口，约 2~6 秒）
    GET  /api/trade/board              持仓 / 挂单 / 资金（读 ctp_account_live.json）
    POST /api/trade/order              下单（confirm=true 才真报）
    POST /api/trade/cancel             撤该合约所有未成交挂单

所有下单都要过 `execution.manual_trade.place()` 的闸门；这里只做转发。
"""
from __future__ import annotations

import json
import traceback


def _m():
    from execution import manual_trade
    return manual_trade


def handle(method: str, path: str, q: dict, body: dict) -> dict:
    try:
        M = _m()
        if path == "/api/trade/search":
            kw = (q.get("q") or [""])[0]
            return {"ok": True, "rows": M.search(kw, 40)}
        if path == "/api/trade/quote":
            inst = (q.get("instrument") or [""])[0]
            if not inst:
                return {"ok": False, "error": "缺 instrument"}
            info = M.find(inst)
            qt = M.quote(inst)
            if not qt:
                return {"ok": False, "error": f"{inst} 拿不到盘口", "info": info}
            return {"ok": True, "quote": qt, "info": info}
        if path == "/api/trade/board":
            return {"ok": True, **M.board()}
        if path == "/api/trade/order":
            if method != "POST":
                return {"ok": False, "error": "需要 POST"}
            r = M.place(instrument=str(body.get("instrument") or ""),
                        side=str(body.get("side") or ""),
                        offset=str(body.get("offset") or ""),
                        volume=int(body.get("volume") or 0),
                        price_type=str(body.get("price_type") or "opponent"),
                        price=(float(body["price"]) if body.get("price") not in (None, "", "null") else None),
                        confirm=bool(body.get("confirm")),
                        force=True)
            return {"ok": bool(r.get("ok")), **r}
        if path == "/api/trade/cancel":
            if method != "POST":
                return {"ok": False, "error": "需要 POST"}
            r = M.cancel(body.get("instrument") or None)
            return {"ok": bool(r.get("ok")), **r}
        return {"ok": False, "error": f"未知接口 {path}"}
    except Exception as e:                      # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-800:]}
