"""tf3 → 无限易 PythonGO 报单桥（文件桥）。

把 tf3 当日票据（`all_tickets_*.csv` 或 `all_targets_*.json`）翻译成
pythonGO 策略 `pythonGO/Tf3LegExecutor.py` 可直接消费的 `orders_<trade_date>.json`。

设计原则
--------
1. **只做翻译，不做决策**。选品/配权/风控仍在 tf3（`run_all_daily` / `run_daily`）。
2. **不下发"权威"合约号**。各交易所合约写法不同（CFFEX `MO2612-C-6600`、
   SHFE `cu2612C70000`、CZCE `SR601C5800` 三位月份、DCE `m2612-C-3000`），
   这里只给 `instrument_hint` 做兜底；策略侧用 `get_instruments_by_product()`
   按「到期月 + 看涨看跌 + 行权价」反查真实合约，避免格式坑。
3. **纯 JSON、无 numpy 类型**。pythonGO 嵌入式解释器没有 pandas/numpy。

用法
----
    :: 用 targets（信息更全，带 expiry / tid）
    .venv\\Scripts\\python.exe -m execution.live_bridge --targets execution/out/live/all_targets_20261030.json --trade-date 2026-11-02

    :: 用 tickets（更简单）
    .venv\\Scripts\\python.exe -m execution.live_bridge --tickets execution/out/live/all_tickets_20261030.csv

    :: 小资金仿真：只放 1 组卖波动，且每腿强制 1 手
    .venv\\Scripts\\python.exe -m execution.live_bridge --targets ... \\
        --only-book sv --max-groups 1 --force-volume 1

输出
----
    execution/out/live/orders_<trade_date>.json     pythonGO 策略读这个
    execution/out/live/orders_manifest_<trade_date>.csv  人工复核用
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config as C
from . import risk_policy as R

OUT_LIVE = C.OUT / "live"
OUT_LIVE.mkdir(parents=True, exist_ok=True)

# prod + YYYYMM(或 YYMM) + 可选 C/P + 可选行权价
LEG_RE = re.compile(
    r"^(?P<prod>[A-Za-z]+?)(?P<yyyymm>\d{6}|\d{4})(?P<cp>[CP])?(?P<strike>\d+(?:\.\d+)?)?$"
)
EXCH_MAP = {
    "cffex": "CFFEX", "shfe": "SHFE", "dce": "DCE", "czce": "CZCE",
    "ine": "INE", "gfex": "GFEX", "sse": "SSE", "szse": "SZSE",
}

_PMETA: dict | None = None


# ------------------------------------------------------------------ 元数据
def prod_meta() -> dict[str, dict]:
    """prod(大写) -> {exchange, mult, tick, name}"""
    global _PMETA
    if _PMETA is None:
        p = pd.read_parquet(C.DB / "products.parquet")
        m: dict[str, dict] = {}
        for r in p.itertuples(index=False):
            ex = EXCH_MAP.get(str(r.exchange).lower(), str(r.exchange).upper())
            m[str(r.prod).upper()] = {
                "exchange": ex, "mult": float(r.mult or 0),
                "tick": float(r.tick or 0), "name": str(r.name or ""),
            }
        _PMETA = m
    return _PMETA


def _norm_yyyymm(s: str) -> str:
    if len(s) == 6:
        return s
    yy = int(s[:2])
    return ("20" if yy < 70 else "19") + s


def _num(x: float) -> str:
    return f"{x:g}"


def instrument_hint(prod: str, yyyymm: str, cp: str | None, strike: float | None, exch: str) -> str:
    """按各所习惯给出合约号提示（仅供人工核对 / 兜底，策略侧会反查）。"""
    yy = yyyymm[2:]
    if exch == "CFFEX":
        return f"{prod}{yy}-{cp}-{_num(strike)}" if cp else f"{prod}{yy}"
    if exch in ("SHFE", "INE"):
        return f"{prod.lower()}{yy}{cp}{_num(strike)}" if cp else f"{prod.lower()}{yy}"
    if exch == "CZCE":  # 郑商所历史写法：3 位月份
        m3 = yyyymm[-3:]
        return f"{prod.upper()}{m3}{cp}{_num(strike)}" if cp else f"{prod.upper()}{m3}"
    # DCE / GFEX
    return f"{prod.lower()}{yy}-{cp}-{_num(strike)}" if cp else f"{prod.lower()}{yy}"


# ------------------------------------------------------------------ 解析腿
def parse_leg_token(token: str) -> dict | None:
    """`MO202611C6600:-1` / `IH202706:1` / `SR2601C5800:2` -> dict"""
    token = token.strip()
    if not token:
        return None
    code, _, qty_s = token.rpartition(":")
    try:
        qty = int(float(qty_s))
    except ValueError:
        return None
    if qty == 0:
        return None
    m = LEG_RE.match(code.strip())
    if not m:
        raise ValueError(f"无法解析合约代码: {code}")
    prod = m.group("prod").upper()
    yyyymm = _norm_yyyymm(m.group("yyyymm"))
    cp = (m.group("cp") or "").upper() or None
    strike = float(m.group("strike")) if m.group("strike") else None
    meta = prod_meta().get(prod, {"exchange": "?", "tick": 0.0, "mult": 0.0, "name": ""})
    return {
        "prod": prod,
        "yyyymm": yyyymm,
        "cp": cp,
        "strike": strike,
        "qty": qty,
        "direction": "buy" if qty > 0 else "sell",
        "volume": abs(qty),
        "exchange": meta["exchange"],
        "tick": meta["tick"],
        "mult": meta["mult"],
        "instrument_hint": instrument_hint(prod, yyyymm, cp, strike, meta["exchange"]),
    }


def legs_to_str(legs) -> str:
    if isinstance(legs, str):
        return legs
    if isinstance(legs, (list, tuple)):  # [["IO202612C4700", -3], ...]
        return "|".join(f"{c}:{int(q)}" for c, q in legs)
    raise ValueError(f"不认识的 legs 结构: {legs!r}")


def split_legs(legs_str: str) -> list[dict]:
    out = []
    for tok in str(legs_str).split("|"):
        d = parse_leg_token(tok)
        if d:
            out.append(d)
    return out


# ------------------------------------------------------------------ 参考价
def db_prices(codes: list[str], asof: str) -> dict[str, dict]:
    """从 db 取 asof 及之前的最后一条收盘/到期信息。code 形如 MO202611C6600 / rb2601。"""
    codes = sorted({c for c in codes if c})
    out: dict[str, dict] = {}
    if not codes:
        return out

    opt_codes = [c for c in codes if LEG_RE.match(c) and re.search(r"[CP]\d", c)]
    fut_codes = [c for c in codes if c not in opt_codes]

    if opt_codes:
        od = pd.read_parquet(
            C.DB / "options_daily.parquet",
            columns=["date", "contract", "close", "settle", "expiry_date", "dte", "iv", "delta"],
            filters=[("contract", "in", opt_codes)],
        )
        od = od[od["date"] <= pd.Timestamp(asof)].sort_values("date")
        for c, g in od.groupby("contract", sort=False):
            r = g.iloc[-1]
            out[c] = {
                "close": float(r.close) if pd.notna(r.close) else None,
                "settle": float(r.settle) if pd.notna(r.settle) else None,
                "expiry": str(pd.Timestamp(r.expiry_date).date()) if pd.notna(r.expiry_date) else None,
                "dte": int(r.dte) if pd.notna(r.dte) else None,
                "iv": float(r.iv) if pd.notna(r.iv) else None,
                "delta": float(r.delta) if pd.notna(r.delta) else None,
            }

    if fut_codes:
        # 各所合约大小写不统一（CFFEX `IH202706` / SHFE `rb2601`），按到期月取再忽略大小写匹配
        months = sorted({int(m.group(1)) for m in
                         (re.match(r"^[A-Za-z]+(\d{6})$", c) for c in fut_codes) if m})
        want = {c.upper() for c in fut_codes}
        fd = pd.read_parquet(
            C.DB / "futures_daily.parquet",
            columns=["date", "yyyymm", "contract", "close", "settle", "volume"],
            filters=[("yyyymm", "in", months)] if months else None,
        )
        fd = fd[fd["contract"].astype(str).str.upper().isin(want)]
        fd = fd[fd["date"] <= pd.Timestamp(asof)].sort_values("date")
        for c, g in fd.groupby("contract", sort=False):
            r = g.iloc[-1]
            out[str(c).upper()] = {
                "close": float(r.close) if pd.notna(r.close) else None,
                "settle": float(r.settle) if pd.notna(r.settle) else None,
                "expiry": None, "dte": None, "iv": None, "delta": None,
                "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
            }
    return out


# ------------------------------------------------------------------ 输入
def load_targets(path: Path) -> tuple[list[dict], str | None]:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for book, b in (d.get("books") or {}).items():
        for o in b.get("orders", []):
            rows.append({
                "book": o.get("book", book),
                "action": str(o.get("action", "open")),
                "product": str(o.get("product", "")).upper(),
                "kind": str(o.get("kind", "")),
                "legs": legs_to_str(o.get("legs")),
                "all_or_none": bool(o.get("all_or_none", False)),
                "margin": float(o.get("margin0") or o.get("est_margin") or 0.0),
                "tid": o.get("tid"),
                "expiry": o.get("expiry"),
                "note": str(o.get("note", "")),
            })
    return rows, d.get("date")


def load_tickets(path: Path) -> tuple[list[dict], str | None]:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for r in df.to_dict("records"):
        rows.append({
            "book": str(r.get("book", "")),
            "action": str(r.get("action", "open")),
            "product": str(r.get("product", "")).upper(),
            "kind": str(r.get("kind", "")),
            "legs": str(r.get("legs", "")),
            "all_or_none": str(r.get("all_or_none", "")).strip().lower() in ("true", "1", "yes"),
            "margin": float(r.get("margin") or 0.0),
            "tid": r.get("tid"),
            "expiry": None,
            "note": "",
        })
    m = re.search(r"(\d{8})", path.name)
    date = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else None
    return rows, date


# ------------------------------------------------------------------ 组装
def build_orders(
    rows: list[dict],
    signal_date: str,
    trade_date: str,
    *,
    only_book: str | None = None,
    only_products: list[str] | None = None,
    max_groups: int | None = None,
    force_volume: int | None = None,
    close_before_dte: int = R.POLICY["close_before_dte"],
    chase_ticks: int = 1,
    max_chase: int = 3,
    timeout_sec: int = 60,
    dry_run: bool = False,
    equity: float = 10_000_000.0,
    loss_budget_pct: float | None = R.POLICY["max_loss_pct"],
    hedge_delta: bool = False,
) -> dict:
    groups: list[dict] = []

    for i, r in enumerate(rows):
        if only_book and r["book"] != only_book:
            continue
        if only_products and r["product"] not in only_products:
            continue
        legs = split_legs(r["legs"])
        if not legs:
            continue

        codes = [f"{l['prod']}{l['yyyymm']}" + ((l["cp"] or "") + _num(l["strike"] or 0) if l["cp"] else "")
                 for l in legs]
        # 上面的拼法只是给 db_prices 用；用 hint 反推 db 代码更稳妥
        db_codes = []
        for l in legs:
            if l["cp"]:
                db_codes.append(f"{l['prod']}{l['yyyymm']}{l['cp']}{_num(l['strike'] or 0)}")
            else:
                db_codes.append(f"{l['prod']}{l['yyyymm']}")  # 期货按大写查，db_prices 内忽略大小写
        px = db_prices(db_codes, signal_date)

        out_legs = []
        for j, l in enumerate(legs):
            info = px.get(db_codes[j], {})
            volume = l["volume"]
            if force_volume:
                volume = min(volume, int(force_volume))
            out_legs.append({
                "leg": j + 1,
                "prod": l["prod"],
                "exchange": l["exchange"],
                "yyyymm": l["yyyymm"],
                "cp": l["cp"],
                "strike": l["strike"],
                "direction": l["direction"],
                "offset": "open" if r["action"] == "open" else "close",
                "volume": volume,
                "ref_price": info.get("close"),
                "ref_settle": info.get("settle"),
                "tick": l["tick"],
                "mult": l["mult"],
                "dte": info.get("dte"),
                "expiry": info.get("expiry") or r.get("expiry"),
                "iv": info.get("iv"),
                "delta": info.get("delta"),
                "instrument_hint": l["instrument_hint"],
            })

        dtes = [l["dte"] for l in out_legs if l["dte"] is not None]
        gid = f"{r['book']}|{r['product']}|{r['kind']}|{r.get('tid') if r.get('tid') is not None else i}"
        groups.append({
            "group_id": gid,
            "book": r["book"],
            "product": r["product"],
            "kind": r["kind"],
            "tid": r.get("tid"),
            "action": r["action"],
            "all_or_none": bool(r["all_or_none"]),
            "est_margin": round(float(r["margin"]), 2),
            "dte": min(dtes) if dtes else None,
            "expiry": out_legs[0].get("expiry") if out_legs else None,
            "note": r.get("note", ""),
            "legs": out_legs,
        })

    groups.sort(key=lambda g: (g["book"] != "sv", g["group_id"]))  # 先卖波动后套利
    if max_groups:
        groups = groups[: int(max_groups)]

    # ---- 总保证金上限（沿用 risk.max_margin_usage = 65%）
    max_usage = float(getattr(C, "MAX_MARGIN_USAGE", 0.65)) * equity
    product_cap = float(getattr(C, "PRODUCT_MARGIN_CAP", 0.20)) * equity
    total_m, kept_m = 0.0, []
    per_prod: dict[str, float] = {}
    for g in groups:
        m = float(g.get("est_margin") or 0)
        prod = str(g.get("product") or "")
        if total_m + m > max_usage:
            print(f"[risk] 保证金上限 {max_usage:,.0f} 已满，放弃 {g['group_id']}"
                  f"（估算 {m:,.0f}）")
            continue
        if per_prod.get(prod, 0.0) + m > product_cap:
            print(f"[risk] {prod} 单品种上限 {product_cap:,.0f} 已满，放弃 {g['group_id']}"
                  f"（估算 {m:,.0f}）")
            continue
        total_m += m
        per_prod[prod] = per_prod.get(prod, 0.0) + m
        kept_m.append(g)
    groups = kept_m

    # ---- 开仓前闸门（P1）：最坏损失预算 + 压力情景；可选 Delta 对冲
    checks: list[dict] = []
    if loss_budget_pct is not None:
        kept, rejected = [], []
        for g in groups:
            g2, info = R.size_by_loss_budget(g, equity, loss_budget_pct)
            chk = R.check_group(g2, equity, loss_budget_pct)
            info["check"] = chk
            checks.append(info)
            if info["dropped"] or not chk["allow"]:
                rejected.append(info)
                continue
            g2["risk"] = chk
            kept.append(g2)
        groups = kept
        if rejected:
            print(f"[risk] 拒单 {len(rejected)} 组（最坏亏损超预算 "
                  f"{loss_budget_pct * 100:.2f}% × {equity:,.0f}）：")
            for r in rejected:
                print(f"        {r['group_id']}: {r['note'] or r['check']['reason']}")

    if hedge_delta and groups:
        hp = R.hedge_plan(groups, prod_meta())
        if hp:
            groups = groups + [hp]
            print(f"[risk] 组合净Δ超阀值 -> 加对冲腿：{hp['note']}")

    return {
        "schema": "tf3.orders.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "signal_date": signal_date,
        "trade_date": trade_date,
        "env": {
            "client": "InfiniTrader / PythonGO",
            "venue": "SimNow 或 某期货公司 CTP 仿真",
            "account_hint": "SimNow SIMNOW_DEMO_ID (BrokerID 0001) 或 某期货公司 YOUR_INVESTOR_ID",
        },
        "policy": {
            "dry_run": bool(dry_run),
            "serial": True,
            "chase": True,
            "chase_ticks": int(chase_ticks),
            "max_chase": int(max_chase),
            "tick_timeout_sec": int(timeout_sec),
            "close_before_dte": int(close_before_dte),
            "auto_close_dte": int(R.POLICY["auto_close_dte"]),
            "open_window": list(R.POLICY["open_window"]),
            "loss_budget_pct": (None if loss_budget_pct is None else float(loss_budget_pct)),
            "equity": float(equity),
            "hedge_delta": bool(hedge_delta),
            "daily_stop_pct": float(R.POLICY["daily_stop_pct"]),
            "daily_flatten_pct": float(R.POLICY["daily_flatten_pct"]),
            "all_or_none_default": True,
        },
        "stats": {
            "groups": len(groups),
            "legs": sum(len(g["legs"]) for g in groups),
            "est_margin": round(sum(g["est_margin"] for g in groups), 2),
            "worst_loss": round(sum(float((g.get("risk") or {}).get("worst_loss") or 0)
                                    for g in groups), 2),
            "risk_rejected": len([c for c in checks if c["dropped"]
                                  or not c["check"]["allow"]]),
        },
        "risk_checks": checks,
        "groups": groups,
    }


def write_manifest(payload: dict, path: Path) -> None:
    rows = []
    for g in payload["groups"]:
        rows.append({
            "group_id": g["group_id"],
            "book": g["book"],
            "product": g["product"],
            "action": g["action"],
            "all_or_none": g["all_or_none"],
            "dte": g["dte"],
            "est_margin": g["est_margin"],
            "legs": "|".join(
                f"{l['instrument_hint']}:{l['volume'] if l['direction'] == 'buy' else -l['volume']}"
                for l in g["legs"]
            ),
            "ref_prices": ",".join(str(l["ref_price"]) for l in g["legs"]),
        })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")



def build_demo(spec: str, trade_date: str, **kw) -> dict:
    """生成「机制验证单」：某品种某到期月的平值跨式（卖出 1 C + 1 P）。

    spec 形如 "MO:202612:1"（品种:到期月:每腿手数）。
    用途：在还没有当日真实信号时，验证 逐腿报单 / 成交回报 / 对账 是否通。
    注意：这不是策略信号单，只用于打通链路。
    """
    parts = str(spec).split(":")
    prod = parts[0].upper()
    yyyymm = parts[1]
    vol = int(parts[2]) if len(parts) > 2 else 1

    d = pd.read_parquet(
        C.DB / "options_daily.parquet",
        columns=["date", "prod", "yyyymm", "contract", "cp", "strike", "F",
                 "close", "settle", "expiry_date", "dte", "iv", "delta", "mult"],
        filters=[("prod", "in", [prod]), ("yyyymm", "in", [int(yyyymm)])],
    )
    if d.empty:
        raise SystemExit(f"db 里没有 {prod} {yyyymm} 的期权数据")
    last = d["date"].max()
    g = d[d["date"] == last]
    F = float(g["F"].iloc[0])
    cs = g[g["cp"] == "C"].copy()
    if kw.get("strike"):
        K = float(kw["strike"])
    else:
        K = float(cs.iloc[(cs["strike"] - F).abs().argsort().iloc[0]]["strike"])

    meta = prod_meta().get(prod, {"exchange": "?", "tick": 0.0, "mult": 0.0})
    legs = []
    for i, cp in enumerate(("C", "P")):
        rows = g[(g["cp"] == cp) & (g["strike"] == K)]
        if rows.empty:                      # 手工指定行权价不在库里的兜底：取最近一档做参考价
            pool = g[g["cp"] == cp]
            rows = pool.iloc[(pool["strike"] - K).abs().argsort().iloc[0:1]]
        row = rows.iloc[0]
        legs.append({
            "leg": i + 1,
            "prod": prod,
            "exchange": meta["exchange"],
            "yyyymm": yyyymm,
            "cp": cp,
            "strike": K,
            "direction": "sell",
            "offset": "open",
            "volume": vol,
            "ref_price": float(row["close"]),
            "ref_settle": float(row["settle"]) if pd.notna(row["settle"]) else None,
            "tick": float(row["mult"] and meta["tick"] or meta["tick"]),
            "mult": float(row["mult"]),
            "dte": int(row["dte"]) if pd.notna(row["dte"]) else None,
            "expiry": str(pd.Timestamp(row["expiry_date"]).date()) if pd.notna(row["expiry_date"]) else None,
            "iv": float(row["iv"]) if pd.notna(row["iv"]) else None,
            "delta": float(row["delta"]) if pd.notna(row["delta"]) else None,
            "instrument_hint": instrument_hint(prod, yyyymm, cp, K, meta["exchange"]),
        })

    margin = sum((l["ref_price"] or 0) * l["mult"] + 0.12 * F * l["mult"] for l in legs) * vol
    group = {
        "group_id": f"demo|{prod}|atm_strangle|{yyyymm}",
        "book": "demo",
        "product": prod,
        "kind": "机制验证-平值跨式",
        "tid": None,
        "action": "open",
        "all_or_none": True,      # 两条腿要么都成，要么回滚，避免裸卖
        "est_margin": round(margin, 2),
        "dte": legs[0]["dte"],
        "expiry": legs[0]["expiry"],
        "note": "机制验证单（非策略信号）：卖出 1 组平值跨式，验证逐腿报单与成交回报",
        "legs": legs,
    }
    return {
        "schema": "tf3.orders.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "signal_date": str(pd.Timestamp(last).date()),
        "trade_date": trade_date,
        "env": {
            "client": "InfiniTrader / PythonGO",
            "venue": "SimNow 或 某期货公司 CTP 仿真",
            "account_hint": "SimNow SIMNOW_DEMO_ID (BrokerID 0001) 或 某期货公司 YOUR_INVESTOR_ID",
            "demo": True,
        },
        "policy": {
            "dry_run": bool(kw.get("dry_run", False)),
            "serial": True,
            "chase": True,
            "chase_ticks": int(kw.get("chase_ticks", 1)),
            "max_chase": int(kw.get("max_chase", 3)),
            "tick_timeout_sec": int(kw.get("timeout_sec", 60)),
            "close_before_dte": int(kw.get("close_before_dte", R.POLICY["close_before_dte"])),
            "all_or_none_default": False,
        },
        "stats": {
            "groups": 1,
            "legs": len(legs),
            "est_margin": round(margin, 2),
        },
        "groups": [group],
    }



OPT2FUT = {"IO": "IF", "HO": "IH", "MO": "IM"}


def build_demo_arb(spec: str, trade_date: str, **kw) -> dict:
    """生成「三腿机制验证单」：转换式套利（卖C + 买P + 买期货）。

    spec 形如 "IO:202612:3"（期权品种:到期月:期权手数）。
    期货手数按乘数自动配平（IO 100 / IF 300 -> 3 手期权配 1 手期货）。
    用途：验证 3 腿 all-or-none、腿不齐回滚。不是策略信号单。
    """
    parts = str(spec).split(":")
    prod = parts[0].upper()
    yyyymm = parts[1]
    lots = int(parts[2]) if len(parts) > 2 else 3
    fut_prod = OPT2FUT.get(prod)
    if not fut_prod:
        raise SystemExit(f"不支持的品种 {prod}，可用: {', '.join(OPT2FUT)}")

    d = pd.read_parquet(
        C.DB / "options_daily.parquet",
        columns=["date", "prod", "yyyymm", "cp", "strike", "F", "close",
                 "expiry_date", "dte", "iv", "delta", "mult"],
        filters=[("prod", "in", [prod]), ("yyyymm", "in", [int(yyyymm)])],
    )
    if d.empty:
        raise SystemExit(f"db 里没有 {prod} {yyyymm} 的期权数据")
    last = d["date"].max()
    g = d[d["date"] == last]
    F = float(g["F"].iloc[0])
    cs = g[g["cp"] == "C"].copy()
    K = float(cs.iloc[(cs["strike"] - F).abs().argsort().iloc[0]]["strike"])
    row_c = g[(g["cp"] == "C") & (g["strike"] == K)].iloc[0]
    row_p = g[(g["cp"] == "P") & (g["strike"] == K)].iloc[0]
    opt_mult = float(row_c["mult"] or 100)

    fut_code = f"{fut_prod}{yyyymm}"
    fd = pd.read_parquet(
        C.DB / "futures_daily.parquet",
        columns=["date", "contract", "close", "volume", "yyyymm"],
        filters=[("yyyymm", "in", [int(yyyymm)])],
    )
    fd = fd[fd["contract"].astype(str).str.upper() == fut_code.upper()]
    if fd.empty:
        raise SystemExit(f"db 里没有期货合约 {fut_code}")
    fd = fd.sort_values("date")
    ff = float(fd.iloc[-1]["close"])
    fut_vol = float(fd.iloc[-1]["volume"] or 0)

    fmeta = prod_meta().get(fut_prod, {"exchange": "CFFEX", "tick": 0.2, "mult": 300.0})
    fut_mult = float(fmeta["mult"] or 300.0)
    fut_lots = max(1, int(round(lots * opt_mult / fut_mult)))
    opt_meta = prod_meta().get(prod, {"exchange": "CFFEX", "tick": 0.2, "mult": opt_mult})

    edge = (K - ff) - (float(row_p["close"]) - float(row_c["close"]))
    expiry = str(pd.Timestamp(row_c["expiry_date"]).date()) if pd.notna(row_c["expiry_date"]) else None

    def _opt_leg(i, cp, row, direction):
        return {
            "leg": i, "prod": prod, "exchange": opt_meta["exchange"], "yyyymm": yyyymm,
            "cp": cp, "strike": K, "direction": direction, "offset": "open",
            "volume": lots, "ref_price": float(row["close"]),
            "ref_settle": None, "tick": float(opt_meta["tick"]), "mult": opt_mult,
            "dte": int(row["dte"]) if pd.notna(row["dte"]) else None, "expiry": expiry,
            "iv": float(row["iv"]) if pd.notna(row["iv"]) else None,
            "delta": float(row["delta"]) if pd.notna(row["delta"]) else None,
            "instrument_hint": instrument_hint(prod, yyyymm, cp, K, opt_meta["exchange"]),
        }

    legs = [
        _opt_leg(1, "C", row_c, "sell"),
        _opt_leg(2, "P", row_p, "buy"),
        {
            "leg": 3, "prod": fut_prod, "exchange": fmeta["exchange"], "yyyymm": yyyymm,
            "cp": None, "strike": None, "direction": "buy", "offset": "open",
            "volume": fut_lots, "ref_price": ff, "ref_settle": None,
            "tick": float(fmeta["tick"] or 0.2), "mult": fut_mult,
            "dte": None, "expiry": f"{yyyymm[:4]}-{yyyymm[4:]}-18",
            "iv": None, "delta": None,
            "instrument_hint": f"{fut_prod}{yyyymm[2:]}",
        },
    ]

    margin = (lots * (float(row_c["close"]) + 0.12 * F) * opt_mult
              + lots * float(row_p["close"]) * opt_mult
              + fut_lots * 0.12 * ff * fut_mult)
    group = {
        "group_id": f"demo|{prod}|conversion|{yyyymm}",
        "book": "demo", "product": prod, "kind": "机制验证-转换式套利", "tid": None,
        "action": "open", "all_or_none": True, "est_margin": round(margin, 2),
        "dte": legs[0]["dte"], "expiry": expiry,
        "note": f"3 腿机制验证（非策略信号）：卖{prod}C + 买{prod}P + 买{fut_prod}；"
                f"理论转换价差 {edge:+.1f} 点",
        "legs": legs,
    }
    return {
        "schema": "tf3.orders.v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "signal_date": str(pd.Timestamp(last).date()),
        "trade_date": trade_date,
        "env": {"client": "InfiniTrader / PythonGO", "venue": "SimNow 或 CTP 仿真",
                "demo": True, "futures_volume_hint": fut_vol},
        "policy": {
            "dry_run": bool(kw.get("dry_run", False)), "serial": True, "chase": True,
            "chase_ticks": int(kw.get("chase_ticks", 1)), "max_chase": int(kw.get("max_chase", 3)),
            "tick_timeout_sec": int(kw.get("timeout_sec", 60)),
            "close_before_dte": int(kw.get("close_before_dte", R.POLICY["close_before_dte"])),
            "all_or_none_default": True,
        },
        "stats": {"groups": 1, "legs": len(legs), "est_margin": round(margin, 2),
                  "futures_lots": fut_lots},
        "groups": [group],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="tf3 -> pythonGO 报单桥")
    ap.add_argument("--demo", help="2 腿机制验证单（平值跨式），如 MO:202612:1")
    ap.add_argument("--strike", type=float, default=None,
                    help="配合 --demo 手工指定行权价（行情已跑远时用，如 5700）")
    ap.add_argument("--demo-arb", help="3 腿机制验证单（转换式套利），如 IO:202612:3")
    ap.add_argument("--targets", type=Path, help="all_targets_YYYYMMDD.json")
    ap.add_argument("--tickets", type=Path, help="all_tickets_YYYYMMDD.csv")
    ap.add_argument("--signal-date", help="信号日（默认取文件自带日期）")
    ap.add_argument("--trade-date", help="成交日（默认 signal_date 次日）")
    ap.add_argument("--only-book", help="只取某个 book：sv / arb / trend")
    ap.add_argument("--only-products", help="逗号分隔，如 MO,IO")
    ap.add_argument("--max-groups", type=int, help="最多放几组（小资金仿真用）")
    ap.add_argument("--force-volume", type=int, help="每腿最多几手（覆盖票据）")
    ap.add_argument("--close-before-dte", type=int, default=R.POLICY["close_before_dte"])
    ap.add_argument("--equity", type=float, default=10_000_000.0, help="账户权益（算最坏亏损预算）")
    ap.add_argument("--loss-budget-pct", type=float, default=R.POLICY["max_loss_pct"],
                    help="单组最坏亏损上限 / 权益，0=关闭该闸门")
    ap.add_argument("--no-loss-budget", action="store_true", help="关闭最坏亏损预算闸门")
    ap.add_argument("--hedge-delta", action="store_true", help="组合净Δ超阀值时加一手期货对冲腿")
    ap.add_argument("--chase-ticks", type=int, default=1)
    ap.add_argument("--max-chase", type=int, default=3)
    ap.add_argument("--timeout-sec", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true", help="策略侧只演练不报单")
    ap.add_argument("--out", type=Path, help="输出路径")
    args = ap.parse_args()

    if args.demo_arb:
        payload = build_demo_arb(
            args.demo_arb, args.trade_date or "2099-01-01",
            dry_run=args.dry_run, chase_ticks=args.chase_ticks, max_chase=args.max_chase,
            timeout_sec=args.timeout_sec, close_before_dte=args.close_before_dte,
        )
        tag = args.demo_arb.replace(":", "_")
        out = args.out or (OUT_LIVE / f"orders_demoarb_{tag}.json")
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        man = OUT_LIVE / f"orders_manifest_demoarb_{tag}.csv"
        write_manifest(payload, man)
        g0 = payload["groups"][0]
        print(f"[demo-arb] {g0['group_id']}  dte={g0['dte']}  "
              f"估算保证金 {payload['stats']['est_margin']:,.0f}")
        for l in g0["legs"]:
            print(f"   {l['direction']:<4}{l['volume']} {l['instrument_hint']}  参考价 {l['ref_price']}")
        print(f"[demo-arb] {g0['note']}")
        print(f"[demo-arb] 输出 {out}")
        return

    if args.demo:
        payload = build_demo(
            args.demo, args.trade_date or "2099-01-01",
            dry_run=args.dry_run, chase_ticks=args.chase_ticks, max_chase=args.max_chase,
            timeout_sec=args.timeout_sec, close_before_dte=args.close_before_dte,
            strike=args.strike,
        )
        tag = args.demo.replace(":", "_")
        out = args.out or (OUT_LIVE / f"orders_demo_{tag}.json")
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        man = OUT_LIVE / f"orders_manifest_demo_{tag}.csv"
        write_manifest(payload, man)
        s0 = payload["stats"]
        g0 = payload["groups"][0]
        print(f"[demo] {g0['group_id']}  dte={g0['dte']}  估算保证金 {s0['est_margin']:,.0f}")
        for l in g0["legs"]:
            print(f"   {l['direction']}{l['volume']} {l['instrument_hint']}  参考价 {l['ref_price']}")
        print(f"[demo] 输出 {out}")
        print(f"[demo] 清单 {man}")
        return

    if not args.targets and not args.tickets:
        ap.error("必须给 --demo / --targets 或 --tickets")

    if args.targets:
        rows, date = load_targets(args.targets)
    else:
        rows, date = load_tickets(args.tickets)

    signal_date = args.signal_date or date
    if not signal_date:
        ap.error("无法确定信号日，请传 --signal-date")
    trade_date = args.trade_date
    if not trade_date:
        trade_date = (pd.Timestamp(signal_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    only_products = [p.strip().upper() for p in args.only_products.split(",")] if args.only_products else None

    payload = build_orders(
        rows, signal_date, trade_date,
        only_book=args.only_book,
        only_products=only_products,
        max_groups=args.max_groups,
        force_volume=args.force_volume,
        close_before_dte=args.close_before_dte,
        chase_ticks=args.chase_ticks,
        max_chase=args.max_chase,
        timeout_sec=args.timeout_sec,
        dry_run=args.dry_run,
        equity=args.equity,
        loss_budget_pct=None if args.no_loss_budget else args.loss_budget_pct,
        hedge_delta=args.hedge_delta,
    )

    # 0 组 = 今天没有信号：绝不能拿空文件覆盖掉已有报单（会被策略当成"今天不交易"）
    if payload["stats"]["groups"] == 0:
        empty = OUT_LIVE / f"orders_{trade_date}.EMPTY.json"
        empty.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bridge] !! 信号日 {signal_date} 没有新开仓（0 组），未生成报单")
        print(f"[bridge]    空载荷已写到 {empty.name}，orders_{trade_date}.json 保持原样")
        print("[bridge]    原因通常是：研究侧信号源没有当天信号（见 工作进度.md §8）")
        return

    out = args.out or (OUT_LIVE / f"orders_{trade_date}.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    man = OUT_LIVE / f"orders_manifest_{trade_date}.csv"
    write_manifest(payload, man)

    s = payload["stats"]
    print(f"[bridge] 信号日 {signal_date} -> 成交日 {trade_date}")
    print(f"[bridge] {s['groups']} 组 / {s['legs']} 腿 / 估算保证金 {s['est_margin']:,.0f}"
          f" / 最坏亏损合计 {s.get('worst_loss', 0):,.0f}")
    print(f"[bridge] 开仓窗口 {payload['policy']['open_window']} · "
          f"禁开仓 dte<={payload['policy']['close_before_dte']} · "
          f"自动平仓 dte<={payload['policy']['auto_close_dte']}")
    print(f"[bridge] 输出 {out}")
    print(f"[bridge] 清单 {man}")
    for g in payload["groups"]:
        legs = " + ".join(
            f"{l['direction']}{l['volume']} {l['instrument_hint']}" for l in g["legs"]
        )
        rk = g.get("risk") or {}
        print(f"  - [{g['book']}] {g['group_id']}  dte={g['dte']}  {legs}"
              + (f"  最坏亏损 {rk.get('worst_loss', 0):,.0f}（{rk.get('worst_loss_scenario', '-')}）"
                 if rk else ""))


if __name__ == "__main__":
    main()
