"""数据聚合层：把五个模块的产物读成一份「面板快照」。

约定
----
* 只读文件，不跑模型、不下单（下单一律走 actions.py 的白名单动作）
* 每个子模块都做**失败降级**：缺文件返回空 + `stale/missing` 标记，前端照常渲染
* 结果带 TTL 缓存（tick parquet 按 (mtime,size) 增量计数，避免每 3 秒全量读盘）
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from datetime import datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "autoexec" / "out"
PIPE = OUT / "pipeline"
LIVE = ROOT / "execution" / "out" / "live"
DB = ROOT / "db" / "tables"
TICK = ROOT / "db" / "raw" / "tick"
DASH_OUT = ROOT / "dashboard" / "out"
DASH_OUT.mkdir(parents=True, exist_ok=True)

_TTL = {}
_LOCK = threading.RLock()


def _cache(key: str, ttl: float, fn):
    now = time.time()
    with _LOCK:
        hit = _TTL.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _LOCK:
        _TTL[key] = (now, val)
    return val


def _j(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {} if default is None else default


def _jsonl(p: Path, tail: int | None = None) -> list[dict]:
    if not Path(p).exists():
        return []
    rows = []
    try:
        lines = Path(p).read_text(encoding="utf-8").splitlines()
        if tail:
            lines = lines[-int(tail):]
        for ln in lines:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    except Exception:
        return []
    return rows


def _age(iso: str) -> float | None:
    try:
        return round((datetime.now() - datetime.fromisoformat(str(iso))).total_seconds())
    except Exception:
        return None


def _trading_now() -> dict:
    t = datetime.now().time()
    seg = None
    if dtime(9, 30) <= t <= dtime(11, 30) or dtime(13, 0) <= t <= dtime(15, 0):
        seg = "continuous"
    elif dtime(9, 15) <= t <= dtime(9, 25):
        seg = "auction"
    elif dtime(11, 30) < t < dtime(13, 0):
        seg = "noon_break"
    elif dtime(15, 0) < t <= dtime(20, 55):
        seg = "closed"
    elif dtime(20, 55) <= t or t <= dtime(2, 30):
        seg = "night"
    else:
        seg = "pre_open"
    return dict(segment=seg, trading=seg in ("continuous", "night", "auction"),
                now=datetime.now().isoformat(timespec="seconds"))


# ---------------------------------------------------------------- 采集进程
def collector_info() -> dict:
    def probe() -> dict:
        try:
            ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                  "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress")
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                               capture_output=True, text=True, timeout=12,
                               encoding="utf-8", errors="replace")
            data = json.loads(r.stdout or "[]")
            if isinstance(data, dict):
                data = [data]
            pids = []
            for x in data:
                cl = str(x.get("CommandLine") or "")
                if "db.ctp_md" in cl or "ctp_md" in cl:
                    pids.append(dict(pid=x.get("ProcessId"), parent=x.get("ParentProcessId")))
            return dict(running=bool(pids), pids=pids, n=len(pids))
        except Exception as e:
            return dict(running=None, pids=[], n=0, error=str(e))
    return _cache("collector", 8, probe)


# ---------------------------------------------------------------- 数据
def data_module() -> dict:
    day = datetime.now().strftime("%Y%m%d")
    ddir = TICK / day

    def scan() -> dict:
        per, tot, latest, recent = {}, 0, "", 0
        files = sorted(ddir.glob("*.parquet")) if ddir.exists() else []
        for f in files:
            try:
                st = f.stat()
                key = f"{f}|{int(st.st_mtime)}|{st.st_size}"
                n = _cache(key, 1e6, lambda f=f: _rows(f))
                if n < 0:
                    continue
            except Exception:
                continue
            if f.name.startswith("bars"):
                per.setdefault("_bars", {})[f.stem] = n
                continue
            per[f.stem] = n
            tot += n
        # 最新 tick 时间 + 近 60 秒真实条数（速率不能用落盘增量算：5 分钟才 flush 一次）
        for f in files:
            if f.name.startswith("bars"):
                continue
            try:
                import pandas as pd
                d = pd.read_parquet(f, columns=["LocalTime"])
                ts = pd.to_datetime(d["LocalTime"])
                latest = max(latest, str(ts.max())[:19])
                # 采集器每 --flush-sec（默认 300s）落一次盘，所以按 5 分钟窗口算均速才稳
                recent += int((ts >= pd.Timestamp.now() - pd.Timedelta(seconds=300)).sum())
            except Exception:
                pass
        return dict(ticks=tot, per_instrument=per, latest=latest, recent_300s=recent,
                    files=len([f for f in files if not f.name.startswith("bars")]))
    d = _cache("scan:" + day, 5, scan)
    rate = round(d.get("recent_300s", 0) / 300.0, 2)
    return dict(
        date=day, ticks=d.get("ticks", 0), instruments=d.get("files", 0),
        per_instrument=d.get("per_instrument", {}),
        latest=d.get("latest", ""), latest_age=_age(d.get("latest", "")),
        tick_rate=rate, recent_300s=d.get("recent_300s", 0),
        flush_sec=300,
        collector=collector_info(),
        tables=_tables(),
        bars_days=_bars_days(),
    )


def _rows(f: Path) -> int:
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(f).metadata.num_rows
    except Exception:
        return -1


_RATE: list[tuple[float, int]] = []


def _tick_rate(total: int) -> float | None:
    now = time.time()
    _RATE.append((now, total))
    while len(_RATE) > 2 and now - _RATE[0][0] > 120:
        _RATE.pop(0)
    if len(_RATE) < 2:
        return None
    t0, n0 = _RATE[0]
    dt = now - t0
    if dt < 5:
        return None
    return round((total - n0) / dt, 2)


def _tables() -> list[dict]:
    out = []
    for t in ("main_adj", "opt_front", "futures_daily", "bars1m_all"):
        p = DB / f"{t}.parquet"
        if not p.exists():
            out.append(dict(name=t, rows=0, latest="", size_mb=0))
            continue
        out.append(dict(name=t, rows=_cache(f"rows:{t}:{int(p.stat().st_mtime)}", 1e6,
                                           lambda p=p: _rows(p)),
                        latest=_cache(f"max:{t}:{int(p.stat().st_mtime)}", 1e6,
                                      lambda p=p: _max_date(p)),
                        size_mb=round(p.stat().st_size / 1e6, 1)))
    return out


def _max_date(p: Path) -> str:
    try:
        import pandas as pd
        cols = pd.read_parquet(p, columns=None).columns
        col = next((c for c in ("date", "datetime") if c in cols), None)
        if not col:
            return ""
        d = pd.read_parquet(p, columns=[col])
        return str(pd.to_datetime(d[col]).max())[:10]
    except Exception:
        return ""


def _bars_days() -> list[dict]:
    try:
        import pandas as pd
        p = DB / "bars1m_all.parquet"
        if not p.exists():
            return []
        d = pd.read_parquet(p, columns=["datetime", "contract"])
        d["date"] = pd.to_datetime(d["datetime"]).dt.strftime("%m-%d")
        g = d.groupby("date").agg(bars=("datetime", "size"),
                                  contracts=("contract", "nunique")).reset_index()
        return [dict(date=r.date, bars=int(r.bars), contracts=int(r.contracts))
                for r in g.tail(6).itertuples()]
    except Exception:
        return []


# ---------------------------------------------------------------- 品种 / 配权
def _latest(pattern: str, root: Path = LIVE) -> Path | None:
    c = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return c[0] if c else None


def product_module() -> dict:
    wf = _latest("weights_db_*.csv") or _latest("weights_*.csv")
    rows = []
    if wf is not None:
        try:
            import pandas as pd
            W = pd.read_csv(wf)
            if {"sleeve", "w"} <= set(W.columns):
                W["product"] = W["sleeve"].astype(str).str.split("|").str[0]
                W = W.sort_values("w", ascending=False)
                rows = [dict(sleeve=r.sleeve, product=r.product, w=round(float(r.w), 4))
                        for r in W.itertuples()]
        except Exception:
            rows = []
    by_prod: dict[str, dict] = {}
    for r in rows:
        b = by_prod.setdefault(r["product"], dict(product=r["product"], w=0.0, sleeves=0))
        b["w"] = round(b["w"] + r["w"], 4)
        b["sleeves"] += 1
    products = sorted(by_prod.values(), key=lambda x: -x["w"])
    sig = _signals()
    sig_by_prod: dict[str, int] = {}
    for s in sig:
        sig_by_prod[s["product"]] = sig_by_prod.get(s["product"], 0) + 1
    for p in products:
        p["signals"] = sig_by_prod.get(p["product"], 0)
        p["selected"] = p["signals"] > 0
    gate = _gate()
    return dict(file=wf.name if wf else None, n_sleeves=len(rows), n_products=len(products),
                sleeves=rows[:40], products=products,
                gate=(gate.get("decision") or {}), signals_by_product=sig_by_prod)


def _signals() -> list[dict]:
    f = _latest("signals_sv_*.csv")
    if f is None:
        return []
    try:
        import pandas as pd
        s = pd.read_csv(f)
    except Exception:
        return []
    out = []
    for r in s.itertuples(index=False):
        out.append(dict(product=getattr(r, "product", ""), sleeve=getattr(r, "sleeve", ""),
                        dte=int(getattr(r, "dte", 0) or 0),
                        iv_pct=round(float(getattr(r, "iv_pct", 0) or 0), 2),
                        structure=str(getattr(r, "structure", "")),
                        legs=str(getattr(r, "legs", "")),
                        fwd=round(float(getattr(r, "F", 0) or 0), 1),
                        entry=str(getattr(r, "entry", ""))))
    return out


# ---------------------------------------------------------------- 策略
def strategy_module() -> dict:
    sig = _signals()
    orders = _orders()
    checks = {c.get("group_id"): c for c in (orders.get("risk_checks") or [])}
    groups = []
    for g in orders.get("groups") or []:
        legs = [dict(instrument=l.get("instrument_hint"), direction=l.get("direction"),
                     volume=l.get("volume"), ref=float(l.get("ref_price") or 0),
                     iv=round(float(l.get("iv") or 0), 3), delta=round(float(l.get("delta") or 0), 3),
                     tick=float(l.get("tick") or 0.2), strike=float(l.get("strike") or 0),
                     cp=str(l.get("cp") or ""), mult=float(l.get("mult") or 100))
                for l in g.get("legs") or []]
        groups.append(dict(gid=g.get("group_id"), product=g.get("product"), dte=g.get("dte"),
                           expiry=g.get("expiry"), margin=g.get("est_margin"),
                           aon=g.get("all_or_none"), action=g.get("action"),
                           risk=g.get("risk") or {}, legs=legs,
                           payoff=_payoff(legs,
                                          float((g.get("risk") or {}).get("worst_loss") or 0),
                                          float((g.get("risk") or {}).get("credit") or 0))))
    dropped = [dict(gid=k, worst=v.get("worst_loss_before"), scenario=v.get("scenario"),
                    note=v.get("note"))
               for k, v in checks.items() if v.get("dropped")]
    return dict(signals=sig, groups=groups, dropped=dropped,
                orders_file=str(Path(orders.get("_path", "")).name) if orders else None,
                trade_date=orders.get("trade_date"), signal_date=orders.get("signal_date"),
                stats=orders.get("stats") or {}, gate=(_gate().get("decision") or {}))


def _payoff(legs: list[dict], worst: float, credit: float = 0.0) -> dict:
    """到期盈亏曲线 = 内在价值 + 收到的权利金（不含 IV/时间价值，示意用）。"""
    ks = [l["strike"] for l in legs if l["strike"]]
    if not ks:
        return {}
    c = (min(ks) + max(ks)) / 2
    lo, hi = c * 0.86, c * 1.14
    xs, ys = [], []
    n = 57
    for i in range(n + 1):
        s = lo + (hi - lo) * i / n
        v = 0.0
        for l in legs:
            intr = max(0.0, s - l["strike"]) if l["cp"] == "C" else max(0.0, l["strike"] - s)
            sign = 1 if l["direction"] == "buy" else -1
            v += sign * intr * l["volume"] * l["mult"]
        xs.append(round(s, 1))
        ys.append(round(v + credit, 0))          # 权利金整体上移曲线
    be = []
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            be.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            be.append(round((xs[i] + xs[i + 1]) / 2, 1))
    return dict(x=xs, y=ys, breakevens=be[:4], worst=worst,
                max_loss=min(ys) if ys else 0, max_gain=max(ys) if ys else 0)


# ---------------------------------------------------------------- 交易
def _orders() -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    for p in (PIPE / f"orders_{today}.json", LIVE / f"orders_{today}.json"):
        if p.exists():
            j = _j(p)
            j["_path"] = str(p)
            return j
    p = _latest("orders_*.json", PIPE) or _latest("orders_*.json", LIVE)
    if p is None:
        return {}
    j = _j(p)
    j["_path"] = str(p)
    return j


def trade_module() -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    tag = datetime.now().strftime("%Y%m%d")
    st = next((p for p in [PIPE / f"status_{tag}_paper.json", PIPE / f"status_{tag}_bridge.json",
                           PIPE / f"status_{tag}_ctp.json"] if p.exists()), None)
    status = _j(st) if st else {}
    fills = []
    for p in PIPE.glob(f"fills_{tag}_*.jsonl"):
        fills += _jsonl(p)
    fills = fills[-60:]
    events = _jsonl(PIPE / f"log_{tag}_paper.jsonl", tail=80)
    pos = status.get("positions") or {}
    acc = status.get("account") or {}
    return dict(status_file=str(st.name) if st else None,
                halted=bool(status.get("halted")), halt_reason=status.get("halt_reason", ""),
                equity=acc.get("equity"), day_pct=status.get("day_pct"),
                close_profit=acc.get("close_profit"), position_profit=acc.get("position_profit"),
                fees=acc.get("fees"), positions=pos, fills=fills,
                events=events[-25:], oms=status.get("oms") or {},
                gate=(status.get("gate") or {}), quote0=status.get("quote0") or {},
                orders_stats=(_orders().get("stats") or {}))


# ---------------------------------------------------------------- 报告
def report_module() -> dict:
    tag = datetime.now().strftime("%Y%m%d")
    man = _j(PIPE / f"manifest_{tag}.json")
    reps = sorted(PIPE.glob("全链路运行报告_*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    rep = reps[0] if reps else None
    files = []
    for p in (list(PIPE.glob(f"report_{tag}.md")) + (list(rep.parent.glob(rep.stem + ".*")) if rep else [])):
        files.append(dict(name=p.name, size_kb=round(p.stat().st_size / 1024, 1),
                          path=str(p.relative_to(ROOT))))
    return dict(manifest=man, stages=man.get("stages") or [],
                report_md=str(rep.relative_to(ROOT)) if rep else None,
                report_pdf=str(rep.with_suffix(".pdf").relative_to(ROOT))
                if rep and rep.with_suffix(".pdf").exists() else None,
                files=files)


# ---------------------------------------------------------------- 风控/告警
def _gate() -> dict:
    return _j(LIVE / "risk_state.json")


def alerts() -> list[dict]:
    out = []
    if (LIVE / "STOP").exists():
        out.append(dict(level="stop", msg="live/STOP 存在（策略侧会停止开仓）",
                        ts=datetime.fromtimestamp((LIVE / "STOP").stat().st_mtime
                                                  ).isoformat(timespec="seconds")))
    g = _jsonl(LIVE / "guard_alerts.jsonl", tail=5)
    out += [dict(level=x.get("level", "info"), msg=str(x.get("reason", ""))[:120],
                 ts=x.get("ts")) for x in g]
    r = _gate()
    d = r.get("decision") or {}
    if d.get("block_open"):
        out.append(dict(level="gate", msg=f"TimesFM 暂停开仓：{d.get('reason')}", ts=r.get("ts")))
    age = _age(r.get("ts", ""))
    if r and age is not None and age > 3600:
        out.append(dict(level="warn", msg=f"风控文件已过期 {age // 60} 分钟", ts=r.get("ts")))
    st = collector_info()
    if st.get("running") is False:
        out.append(dict(level="warn", msg="tick 采集进程没在跑", ts=now_iso()))
    return out


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- 快照
def snapshot() -> dict:
    data = data_module()
    trade = trade_module()
    snap = dict(
        meta=dict(**_trading_now(), pid=os.getpid()),
        data=data,
        products=product_module(),
        strategy=strategy_module(),
        trade=trade,
        report=report_module(),
        alerts=alerts(),
        gate=(_gate().get("decision") or {}),
        guard=dict(stop=(LIVE / "STOP").exists(),
                   heartbeat=_age((trade.get("events") or [{}])[-1].get("ts", ""))
                   if trade.get("events") else None),
    )
    _record(snap)
    return snap


def _record(snap: dict) -> None:
    """写一条时间序列（前端画权益/成交曲线用），10 秒节流。"""
    p = DASH_OUT / "timeseries.jsonl"
    now = time.time()
    last = _cache("ts_last", 0, lambda: 0.0) or 0.0
    if now - last < 10:
        return
    _TTL["ts_last"] = (now, now)
    acc = snap["trade"]
    rec = dict(ts=now_iso(), equity=acc.get("equity"), day_pct=acc.get("day_pct"),
               positions=len(acc.get("positions") or {}), ticks=snap["data"].get("ticks"),
               halted=acc.get("halted"), block=bool((snap.get("gate") or {}).get("block_open")))
    try:
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def timeseries(tail: int = 240) -> list[dict]:
    return _jsonl(DASH_OUT / "timeseries.jsonl", tail=tail)
