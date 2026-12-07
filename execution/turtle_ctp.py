"""海龟 CTA 20 品种 → 某期货公司 CTP 直连报单（C/S 交易平台）

和 pythonGO 那条路的区别：这里不经过无限易客户端，直接 openctp 交易 API 报单，
用的是 `execution/ctp_apply_plan.py` 的执行逻辑（盘口取价、限价、等成交、撤单、落 journal）。

流程
----
1. 用 `execution/turtle_live.py` 的同一套规则算目标（15/15/2N，0.5% 风险）
2. 把「真实主力月」映射到**仿真柜台里真实存在**的合约（按月远近挑，不硬编码）
3. 行情口取盘口 → 双边有报价 + 报价合理（和 main_sina 收盘比 ±阈值）才留
4. 生成 `execution/out/live/plan_turtle.json`（turtle 腿）
5. `--apply` 时调用 `execution.ctp_apply_plan --plan ... --legs turtle --yes` 真报

用法
----
    :: 只看能建哪些仓（不报单）
    .venv\\Scripts\\python.exe -m execution.turtle_ctp --equity 1000000

    :: 真报（每腿 1 手）
    .venv\\Scripts\\python.exe -m execution.turtle_ctp --equity 1000000 --apply

    :: 只做指定品种
    .venv\\Scripts\\python.exe -m execution.turtle_ctp --only RB,TA,SA --apply

    :: 平掉 turtle 腿（把方向反过来 + offset=close）
    .venv\\Scripts\\python.exe -m execution.turtle_ctp --close --apply
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
CFG = LIVE / "ctp.json"
INSTR = LIVE / "instruments.csv"
PLAN = LIVE / "plan_turtle_ctp.json"
LOG = ROOT / "execution" / "out" / "turtle" / "ctp_build.json"

from .turtle_live import (PRODUCTS, load_panels, turtle_state, next_target,
                          main_contracts, guess_contract, margin_rates,
                          ENTRY_N, EXIT_N, STOP_N)
from .live_bridge import prod_meta

BAD = 1e15      # CTP 用 DBL_MAX 表示"这一边没有报价"


def _px(v) -> float:
    try:
        x = float(v or 0)
    except Exception:
        return 0.0
    return 0.0 if (x <= 0 or x >= BAD) else x


# ------------------------------------------------------------------ 合约簿
def sim_book() -> dict[str, dict[str, dict]]:
    """instruments.csv → {PROD: {instrument: {yyyymm, tick, mult}}}（只看期货）"""
    book: dict[str, dict[str, dict]] = {}
    if not INSTR.exists():
        raise SystemExit(f"没有 {INSTR}，先跑：python -m execution.ctp_instruments --md-front <md>")
    with open(INSTR, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if str(r.get("ProductClass")) != "1":      # 1=期货
                continue
            inst = str(r.get("InstrumentID") or "")
            if not inst:
                continue
            prod = str(r.get("ProductID") or "").upper()
            ym = "".join(ch for ch in inst if ch.isdigit())
            yyyymm = None
            if len(ym) >= 4:
                yyyymm = "20" + ym[:4] if len(ym) == 4 else ym[:6]
            elif len(ym) == 3:                          # CZCE 3 位
                yyyymm = f"{2020 + int(ym[0])}{int(ym[1:]):02d}"
            try:
                tick = float(r.get("PriceTick") or 0)
                mult = float(r.get("VolumeMultiple") or 0)
            except Exception:
                tick, mult = 0.0, 0.0
            book.setdefault(prod, {})[inst] = {"yyyymm": yyyymm, "tick": tick, "mult": mult}
    return book


def ym_num(s: str | None) -> int | None:
    if not s or len(s) < 6:
        return None
    try:
        y, m = int(s[:4]), int(s[4:6])
    except ValueError:
        return None
    return y * 12 + m if 1 <= m <= 12 else None


def pick_sim_contract(prod: str, want_ym: str | None, book: dict,
                      exact: bool = False) -> str | None:
    """在仿真合约里挑合约。exact=True 时只接受「月份完全一致」的合约。"""
    cands = book.get(prod) or {}
    if not cands:
        return None
    now = date.today()
    cur = now.year * 12 + now.month
    want = ym_num(want_ym) or cur
    best, best_key = None, None
    for inst, meta in cands.items():
        m = ym_num(meta.get("yyyymm"))
        if m is None:
            continue
        if m < cur:                       # 已到期/本月交割，跳过
            continue
        if exact and m != want:
            continue
        key = (abs(m - want), m)
        if best_key is None or key < best_key:
            best, best_key = inst, key
    return best


def ref_prices() -> dict[str, float]:
    """main_sina 最新收盘（实价），用来给仿真报价做体检。"""
    import pandas as pd
    s = pd.read_parquet(ROOT / "db" / "tables" / "main_sina.parquet",
                        columns=["date", "prod", "close"])
    s["prod"] = s["prod"].astype(str).str.upper()
    last = s.sort_values("date").groupby("prod").tail(1)
    return {str(r.prod).upper(): float(r.close) for r in last.itertuples(index=False)}


# ------------------------------------------------------------------ 主流程
def sync_positions(plan_path: Path) -> int:
    """把 CTP 实际持仓同步到 turtle_positions.json（只覆盖本 plan 涉及的品种）。"""
    import subprocess
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    orders = (plan.get("legs") or {}).get("turtle", {}).get("orders") or []
    if not orders:
        print("[sync] plan 里没有 turtle 单")
        return 1
    subprocess.call([sys.executable, "-m", "execution.ctp_account", "--quiet"],
                    cwd=str(ROOT))
    acc = json.loads((LIVE / "ctp_account.json").read_text(encoding="utf-8"))
    # 郑商所是「多/空」分开报的，必须净额（多 - 空），不能取最后一条
    net: dict[str, dict] = {}
    for p in (acc.get("positions") or []):
        inst = p["instrument"]
        sign = -1 if str(p.get("direction")) == "空" else 1
        v = net.setdefault(inst, {"volume": 0, "cost": 0.0})
        q = int(p.get("volume") or 0)
        v["volume"] += sign * q
        v["cost"] += sign * q * float(p.get("avg_price") or 0)
    by_inst = {}
    for inst, v in net.items():
        if v["volume"] == 0:
            by_inst[inst] = {"volume": 0}
            continue
        by_inst[inst] = {"volume": abs(v["volume"]),
                         "direction": "多" if v["volume"] > 0 else "空",
                         "avg_price": abs(v["cost"] / v["volume"])}
    pos_file = ROOT / "execution" / "out" / "turtle" / "turtle_positions_ctp.json"
    cur = json.loads(pos_file.read_text(encoding="utf-8")) if pos_file.exists() else {}
    positions = dict(cur.get("positions") or {})
    for o in orders:
        prod = str(o.get("note", "")).split()[1] if o.get("note") else ""
        prod = prod or re.sub(r"\d.*$", "", o["instrument"]).upper()
        ap = by_inst.get(o["instrument"])
        if not ap or not int(ap.get("volume") or 0):
            positions.pop(prod, None)
            print(f"[sync] {prod:<3} {o['instrument']:<10} 无持仓")
            continue
        stop = None
        m = re.search(r"止损=([0-9.]+)", str(o.get("note") or ""))
        if m:
            stop = float(m.group(1))
        positions[prod] = {
            "pos": 1 if str(ap.get("direction")) == "多" else -1,
            "lots": int(ap.get("volume") or 0),
            "contract": o["instrument"],
            "entry": float(ap.get("avg_price") or 0),
            "stop": stop,
            "opened": (cur.get("positions", {}).get(prod, {}) or {}).get("opened")
            or date.today().isoformat(),
        }
        print(f"[sync] {prod:<3} {o['instrument']:<10} "
              f"{ap.get('direction')} {ap.get('volume')} 手 @ {ap.get('avg_price')}")
    pos_file.parent.mkdir(parents=True, exist_ok=True)
    pos_file.write_text(json.dumps({"as_of": date.today().isoformat(),
                                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                                    "source": "ctp_account",
                                    "positions": positions}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[sync] 持仓已写入 {pos_file}（{len(positions)} 个品种）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="turtle_ctp", description="海龟 CTA → CTP 直连建仓")
    ap.add_argument("--equity", type=float, default=1_000_000)
    ap.add_argument("--lots", type=int, default=1, help="每腿手数（固定，默认 1）")
    ap.add_argument("--risk", type=float, default=0.005, help="按风险算手数时的单笔风险")
    ap.add_argument("--risk-lots", action="store_true", help="按 0.5% 风险算手数（默认固定 1 手）")
    ap.add_argument("--only", default="", help="只做这些品种，逗号分隔")
    ap.add_argument("--max-legs", type=int, default=0)
    ap.add_argument("--dev", type=float, default=0.10, help="仿真报价 vs 真实收盘的容忍偏离")
    ap.add_argument("--force-dev", action="store_true",
                    help="强行无视报价偏离闸门（仿真专用，价格可能是假的市场）")
    ap.add_argument("--wait", type=float, default=15.0, help="行情等待秒数")
    ap.add_argument("--exact-month", action="store_true",
                    help="合约月份必须完全一致（不允许选最近月）")
    ap.add_argument("--close", action="store_true", help="反向平掉 turtle 腿")
    ap.add_argument("--apply", action="store_true", help="生成后立刻真报（ctp_apply_plan --yes）")
    ap.add_argument("--yes", action="store_true", help="跳过 --apply 的二次确认")
    ap.add_argument("--sync", action="store_true", help="只把柜台持仓同步到 turtle_positions.json")
    a = ap.parse_args()

    if a.sync:
        return sync_positions(PLAN)

    # ---------- 平仓模式：按 turtle_positions.json 反手平掉 ----------
    if a.close:
        pos_file = ROOT / "execution" / "out" / "turtle" / "turtle_positions_ctp.json"
        pos = ((json.loads(pos_file.read_text(encoding="utf-8")).get("positions") or {})
               if pos_file.exists() else {})
        if a.only:
            keep = {x.strip().upper() for x in a.only.split(",") if x.strip()}
            pos = {k: v for k, v in pos.items() if k in keep}
        if not pos:
            print("[close] 没有持仓可平")
            return 0
        today_iso = date.today().isoformat()
        orders = []
        for prod, v in pos.items():
            ex = meta_ex = prod_meta().get(prod, {}).get("exchange", "?")
            inst = v.get("contract")
            if not inst:
                continue
            side = "买" if int(v.get("pos") or 0) < 0 else "卖"
            # 上期所/能源中心要区分平今/平昨；当天开的用平今
            if ex in ("SHFE", "INE"):
                off = "closetoday" if str(v.get("opened") or today_iso) == today_iso else "closeyesterday"
            else:
                off = "close"
            orders.append({"instrument": inst, "exchange": ex, "direction": side,
                           "offset": off, "lots": int(v.get("lots") or 1),
                           "price": 0, "margin": 0, "notional": 0,
                           "note": f"海龟平仓 {prod}"})
        plan = {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "capital": a.equity,
                "source": "turtle_ctp_close", "legs": {"turtle": {
                    "target": 0, "orders": orders, "notes": [f"平仓 {len(orders)} 腿"]}}}
        out = LIVE / "plan_turtle_ctp_close.json"
        out.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[close] {out}  {len(orders)} 腿")
        for o in orders:
            print(f"   {o['instrument']:<10} {o['direction']} {o['lots']} 手  {o['offset']}")
        if not a.apply:
            print("[dry] 没报单；加 --apply --yes 真平")
            return 0
        if not a.yes:
            print("[!] 真平仓，确认请加 --yes")
            return 1
        from . import ctp_apply_plan as AP
        sys.argv = [sys.argv[0], "--plan", str(out), "--legs", "turtle", "--yes"]
        rc = AP.main()
        if rc == 0:
            for o in orders:                      # 平掉的品种从持仓里删掉
                prod = str(o.get("note", "")).split()[-1]
                pos.pop(prod, None)
            pos_file.write_text(json.dumps({"as_of": today_iso,
                                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                                            "source": "ctp_close",
                                            "positions": pos}, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            print(f"[close] 持仓文件已更新（剩 {len(pos)} 个品种）")
        return rc

    from .ctp_apply_plan import fetch_quotes   # 复用已有的行情口逻辑
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    book = sim_book()

    # ---------- 1. 海龟目标 ----------
    close, open_, high, low, oi = load_panels()
    sig_date = close.index.max()
    print(f"[data] 信号日 {sig_date.date()}（main_sina 最新）")
    mrates = margin_rates()
    mains = main_contracts(sig_date)
    meta = prod_meta()
    prods = [p.strip().upper() for p in a.only.split(",") if p.strip()] or PRODUCTS

    # ---------- 2. 选合约 ----------
    want: list[dict] = []
    for prod in prods:
        if prod not in close.columns:
            print(f"[skip] {prod} 无日线")
            continue
        c = close[prod].dropna()
        if c.empty:
            continue
        m = mains.get(prod) or {}
        want_ym = m.get("yyyymm")
        if not want_ym:
            _, want_ym = guess_contract(prod, meta.get(prod, {}).get("exchange", "?"), sig_date)
        inst = pick_sim_contract(prod, want_ym, book, exact=a.exact_month)
        if not inst and a.exact_month:
            print(f"[skip] {prod} 柜台没有 {want_ym} 合约（--exact-month）")
            continue
        if not inst:
            print(f"[skip] {prod} 仿真没有可用月份")
            continue
        o = open_[prod].reindex(c.index)
        h = high[prod].reindex(c.index)
        lo = low[prod].reindex(c.index)
        mult = float(meta.get(prod, {}).get("mult") or book[prod][inst]["mult"] or 0)
        st = turtle_state(c, o, h, lo, ENTRY_N, EXIT_N, STOP_N,
                          mult=mult, risk_money=a.equity * a.risk)
        tgt, why = next_target(st)
        if tgt == 0:
            print(f"[flat] {prod:<3} 无持仓目标（{why}）")
            continue
        if a.risk_lots:
            lots = int(round(a.equity * a.risk / max(1e-9, STOP_N * (st["N"] or 0) * mult)))
            lots = max(1, min(lots, 10))
        else:
            lots = a.lots
        want.append({"prod": prod, "inst": inst, "want_ym": want_ym,
                     "target": tgt, "why": why, "lots": lots,
                     "ref": float(c.iloc[-1]), "N": st["N"], "stop": st["stop"],
                     "tick": book[prod][inst]["tick"], "mult": mult,
                     "margin_rate": mrates.get(prod, 0.12)})

    if not want:
        print("[done] 没有要建的仓")
        return 0
    if a.max_legs:
        want = want[:a.max_legs]

    # ---------- 3. 行情 + 闸门 ----------
    codes = sorted({w["inst"] for w in want})
    print(f"[md] 订阅 {len(codes)} 个合约 ...")
    q = fetch_quotes(codes, cfg, wait=a.wait)
    refs = ref_prices()

    rows, keep = [], []
    for w in want:
        d = q.get(w["inst"]) or {}
        bid = _px(d.get("bid"))
        ask = _px(d.get("ask"))
        last = _px(d.get("last")) or ((bid + ask) / 2 if (bid and ask) else (bid or ask))
        vol = _px(d.get("volume"))
        ref = refs.get(w["prod"]) or w["ref"]
        dev = (last / ref - 1) if (last and ref) else None
        reason = []
        need_ask = (w["target"] > 0) != a.close        # 买需要卖一，卖需要买一
        if need_ask and not ask:
            reason.append("无卖一")
        if (not need_ask) and not bid:
            reason.append("无买一")
        if (dev is not None) and abs(dev) > a.dev and not a.force_dev:
            reason.append(f"报价偏离{dev*100:+.1f}%")
        ok = not reason
        side = "买" if (w["target"] > 0) != a.close else "卖"
        if a.close:
            # 平仓：方向反手，手数按 --lots
            side = "卖" if w["target"] > 0 else "买"
        rows.append({**w, "bid": bid, "ask": ask, "last": last, "dev": dev,
                     "ok": ok, "reason": "、".join(reason), "side": side})
        if ok:
            keep.append(rows[-1])

    print("\n" + "-" * 108)
    print(f"{'品种':<4}{'合约':<10}{'方向':<4}{'手':>3}  {'买一':>10}{'卖一':>10}"
          f"{'最新':>10}{'偏离':>8}  {'结论'}")
    print("-" * 108)
    for r in rows:
        dev = f"{r['dev']*100:+.1f}%" if r["dev"] is not None else "-"
        print(f"{r['prod']:<4}{r['inst']:<10}{r['side']:<4}{r['lots']:>3}  "
              f"{r['bid']:>10.1f}{r['ask']:>10.1f}{r['last']:>10.1f}{dev:>8}  "
              f"{'✅' if r['ok'] else '✗ ' + r['reason']}")
    print("-" * 108)

    if not keep:
        print("[done] 没有通过闸门的合约，不生成报单")
        return 0

    # ---------- 4. plan ----------
    orders, margin = [], 0.0
    for r in keep:
        m = r["last"] * r["mult"] * r["margin_rate"] * r["lots"]
        margin += m
        orders.append({
            "instrument": r["inst"], "exchange": meta.get(r["prod"], {}).get("exchange", "?"),
            "direction": r["side"], "lots": int(r["lots"]),
            "price": round(r["last"], 2), "margin": round(m, 0),
            "notional": round(r["last"] * r["mult"] * r["lots"], 0),
            "note": f"海龟 {r['prod']} {'多' if r['target'] > 0 else '空'}（{r['why']}）"
                    f" N={r['N']:.2f} 止损={r['stop']:.2f}",
        })
    plan = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "capital": a.equity,
        "source": "turtle_ctp",
        "signal_date": str(sig_date.date()),
        "legs": {"turtle": {
            "target": round(margin, 0), "orders": orders, "margin": round(margin, 0),
            "notional": round(sum(o["notional"] for o in orders), 0),
            "notes": [f"海龟 {ENTRY_N}/{EXIT_N}/{STOP_N}N，{len(orders)} 腿，保证金占比 "
                      f"{margin / a.equity:.1%}"],
        }},
    }
    PLAN.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps({"ts": plan["ts"], "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[plan] {PLAN}  {len(orders)} 腿 / 保证金 {margin:,.0f} "
          f"({margin / a.equity:.1%} 权益)")
    if margin > a.equity * 0.5:
        print(f"[warn] 保证金超 50% 权益，建议 --lots 1 --only 或减品种")

    if not a.apply:
        print("[dry] 没报单；加 --apply 真报（会走 ctp_apply_plan --yes）")
        return 0
    if not a.yes:
        print("[!] 这是真报单（仿真柜台），确认请加 --yes")
        return 1

    from . import ctp_apply_plan as AP
    sys.argv = [sys.argv[0], "--plan", str(PLAN), "--legs", "turtle", "--yes"]
    return AP.main()


if __name__ == "__main__":
    raise SystemExit(main())
