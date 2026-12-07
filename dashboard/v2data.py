# -*- coding: utf-8 -*-
"""V2 看板的只读数据接口（不改变 V1 的任何行为）。

    /api/v2/timesfm   TimesFM 闸门 + 每个品种的预测路径
    /api/v2/tickflow  今日逐分钟 tick 采集量（用于热力图/实时节奏）
    /api/v2/trend     主力连续收盘 + MA20/MA60（趋势）
"""
from __future__ import annotations

import json
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
TABLES = ROOT / "db" / "tables"
TICK = ROOT / "db" / "raw" / "tick"

_CACHE: dict[str, tuple[float, object]] = {}


def _cache(key: str, ttl: float, fn):
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    _CACHE[key] = (now, val)
    return val


def _age(ts: str | None) -> float | None:
    try:
        return (datetime.now() - datetime.fromisoformat(ts)).total_seconds()
    except Exception:
        return None


# ---------------------------------------------------------------- TimesFM
def timesfm() -> dict:
    p = LIVE / "risk_state.json"
    if not p.exists():
        return {"ok": False, "error": "没有 risk_state.json（先跑盘前）"}
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"解析失败：{e}"}
    st["age_sec"] = _age(st.get("ts"))
    st["ok"] = True
    return st


# ---------------------------------------------------------------- 采集节奏
def tickflow(minutes: int = 180) -> dict:
    def build():
        d = date.today().strftime("%Y%m%d")
        dirp = TICK / d
        if not dirp.exists():
            return {"ok": False, "error": "今天还没有 tick 目录", "date": d,
                    "minutes": [], "series": {}, "totals": {}}
        import pandas as pd
        files = [f for f in dirp.glob("*.parquet") if not f.name.startswith("bars")]
        frames = {}
        for f in files:
            try:
                df = pd.read_parquet(f, columns=["LocalTime"])
            except Exception:
                continue
            if not len(df):
                continue
            t = pd.to_datetime(df["LocalTime"])
            key = f.stem
            frames[key] = t.dt.floor("min").value_counts().sort_index()
        if not frames:
            return {"ok": False, "error": "tick 文件为空", "date": d,
                    "minutes": [], "series": {}, "totals": {}}
        idx = sorted(set().union(*[set(s.index) for s in frames.values()]))
        idx = idx[-max(30, int(minutes)):]
        labels = [pd.Timestamp(x).strftime("%H:%M") for x in idx]
        series = {k: [int(v.get(x, 0)) for x in idx] for k, v in frames.items()}
        total_by = {k: int(v.sum()) for k, v in frames.items()}
        totals = [sum(series[k][i] for k in series) for i in range(len(idx))]
        return {"ok": True, "date": d, "minutes": labels, "series": series,
                "totals": totals, "total_by": total_by,
                "grand_total": sum(total_by.values()),
                "last": labels[-1] if labels else None,
                "last_count": totals[-1] if totals else 0}

    return _cache(f"tickflow:{date.today()}:{minutes}", 20.0, build)


# ---------------------------------------------------------------- 趋势
def trend(symbols=("IF", "IH", "IM"), days: int = 90) -> dict:
    def build():
        import pandas as pd
        p = TABLES / "main_adj.parquet"
        if not p.exists():
            return {"ok": False, "error": "没有 main_adj.parquet"}
        df = pd.read_parquet(p, columns=["date", "prod", "price"])
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["prod"].isin(symbols)].sort_values("date")
        out = {}
        for sym in symbols:
            g = df[df["prod"] == sym].tail(days + 70).reset_index(drop=True)
            if g.empty:
                continue
            g["ma20"] = g["price"].rolling(20).mean()
            g["ma60"] = g["price"].rolling(60).mean()
            g = g.tail(days)
            last = g.iloc[-1]
            close, ma20, ma60 = float(last["price"]), last.get("ma20"), last.get("ma60")
            if pd.notna(ma20) and pd.notna(ma60):
                if close > ma20 > ma60:
                    label = "上行"
                elif close < ma20 < ma60:
                    label = "下行"
                else:
                    label = "震荡"
            else:
                label = "-"
            out[sym] = dict(
                dates=[d.strftime("%m-%d") for d in g["date"]],
                close=[round(float(x), 2) for x in g["price"]],
                ma20=[None if pd.isna(x) else round(float(x), 2) for x in g["ma20"]],
                ma60=[None if pd.isna(x) else round(float(x), 2) for x in g["ma60"]],
                last=round(close, 2),
                chg20=round((close / float(g["price"].iloc[-21]) - 1) * 100, 2)
                if len(g) > 21 else None,
                label=label)
        return {"ok": True, "series": out}
    return _cache(f"trend:{days}:{date.today()}", 300.0, build)


# ---------------------------------------------------------------- 路由
def handle(path: str, q: dict) -> dict:
    try:
        if path == "/api/v2/timesfm":
            return timesfm()
        if path == "/api/v2/tickflow":
            m = int((q.get("minutes") or ["180"])[0])
            return tickflow(max(30, min(600, m)))
        if path == "/api/v2/trend":
            d = int((q.get("days") or ["90"])[0])
            return trend(days=max(20, min(250, d)))
        return {"ok": False, "error": f"unknown v2 route {path}"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
