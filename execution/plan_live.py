# -*- coding: utf-8 -*-
"""把「平衡计划」翻译成仿真柜台**能直接报**的整数手清单。

为什么要这一步：
  * 回测里是「资金份额」，实盘必须是「几手」——而且合约代码要跟柜台一致；
  * 我们的信号用的是 `MO202612C6000` 这种写法，柜台里实际是 `IO2612-C-4000` / `rb2612C3800`，
    而且**这个仿真柜台没有 MO（中证1000 期权）和 IM（中证1000 期货）**，必须替换；
  * 所以：读 targets/权重 → 换成柜台真实代码 → 用实时价算保证金 → 出整数手清单。

用法：
    :: 生成 1000 万平衡版配仓清单（只看，不报单）
    .venv\\Scripts\\python.exe -m execution.plan_live --capital 10000000

    :: 换权重（默认 45/31.5/13.5/10）
    .venv\\Scripts\\python.exe -m execution.plan_live --capital 10000000 --weights 0.45,0.315,0.135,0.10

    :: 不动行情（离线估：用合约表里的价格参考位，快但粗糙）
    .venv\\Scripts\\python.exe -m execution.plan_live --capital 10000000 --no-md

产出：execution/out/live/plan_live.json（V3「计划 vs 实际」读它）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "execution" / "out" / "live"
CFG = LIVE / "ctp.json"
OUT = LIVE / "plan_live.json"
INSTR = LIVE / "instruments.csv"
MAINS = LIVE / "main_contracts.json"

LEGS = ["sv", "fut", "arb", "cs"]
LEG_CN = {"sv": "期权卖方", "fut": "趋势跟踪", "arb": "期权套利", "cs": "估值对冲"}
W_DEFAULT = [0.45, 0.315, 0.135, 0.10]

# 主力品种（趋势腿）：weights_db 里的 sleeve 前缀 → 品种
FUT_PRODUCTS = ["RB", "ZN", "CU", "AL", "I", "J", "JM", "M", "Y", "P", "C", "V",
                "PP", "TA", "MA", "FG", "SA", "SC", "AU", "AG", "NI", "SN", "HC", "RU", "BU"]
DCE = {"m", "y", "p", "c", "i", "j", "jm", "v", "pp", "eb", "eg", "pg", "l", "cs_prod", "a", "b"}
CZCE = {"TA", "MA", "FG", "SA", "CF", "SR", "RM", "OI", "PF", "PK", "AP", "CJ", "SF", "SM", "UR", "PX", "SH", "PR"}
CFFEX = {"IO", "HO", "MO", "IF", "IH", "IC", "IM", "T", "TF", "TS", "TL"}


# ------------------------------------------------------------------ 合约表
class Book:
    def __init__(self, csv_path: Path = INSTR):
        self.rows = {}
        self.by_prod = defaultdict(list)
        for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
            self.rows[r["InstrumentID"]] = r
            self.by_prod[r["ProductID"]].append(r)

    def get(self, code: str):
        return self.rows.get(code)

    def mult(self, code: str) -> int:
        r = self.rows.get(code)
        try:
            return int(float(r["VolumeMultiple"])) if r else 1
        except Exception:
            return 1

    def mrate(self, code: str) -> float:
        r = self.rows.get(code)
        try:
            v = float(r["LongMarginRatio"])
            return v if v < 1 else 0.12        # DBL_MAX 表示没给（期权）
        except Exception:
            return 0.12

    def options_of(self, prod: str, expire6: str, kind: str) -> list[tuple[float, str]]:
        """返回 [(行权价, 柜台代码)]，kind: C/P"""
        out = []
        for r in self.by_prod.get(prod, []):
            if not r["OptionsType"]:
                continue
            code = r["InstrumentID"]
            if kind == "C" and r["OptionsType"] not in ("1",):
                continue
            if kind == "P" and r["OptionsType"] not in ("2",):
                continue
            exp = (r.get("ExpireDate") or "")[:6]
            if exp != expire6:
                continue
            try:
                k = float(r.get("StrikePrice") or 0)
            except Exception:
                continue
            out.append((k, code))
        out.sort()
        return out


def parse_leg(code: str):
    """把各种写法拆成 (product, expire6, kind, strike)。

    支持：MO202612C6000 / IO202612C4700 / rb2612C3600 / m2701-C-3000 / TA703C5000
    """
    code = code.strip()
    m = re.match(r"^([A-Za-z_]+)(\d{4,6})[-]?([CP])[-]?(\d+(?:\.\d+)?)$", code)
    if not m:
        return None
    prod, exp, kind, strike = m.group(1), m.group(2), m.group(3), float(m.group(4))
    if len(exp) == 6:
        y, mo = exp[:4], exp[4:]
    elif len(exp) == 4:
        y, mo = "20" + exp[:2], exp[2:]
    elif len(exp) == 3:
        y, mo = "20" + exp[:1], exp[1:]
    else:
        return None
    return prod, y + mo, kind, strike


def sim_option_code(book: Book, prod: str, expire6: str, kind: str, strike: float) -> str | None:
    """找柜台上同一到期、同一类型、最接近行权价的那张期权。"""
    cands = book.options_of(prod, expire6, kind)
    if not cands:
        return None
    return min(cands, key=lambda x: abs(x[0] - strike))[1]


def option_products(book: Book) -> set[str]:
    return {r["ProductID"] for r in book.rows.values() if r["OptionsType"]}


# ------------------------------------------------------------------ 行情
def quotes(codes: list[str], md_front: str, broker: str, investor: str,
           password: str, wait: float = 12.0) -> dict:
    from openctp_ctp import mdapi as m

    flow = ROOT / "execution" / "out" / "_flow_plan"
    flow.mkdir(parents=True, exist_ok=True)
    ev = threading.Event()
    out: dict[str, dict] = {}
    api = None

    class Spi(m.CThostFtdcMdSpi):
        def OnFrontConnected(self):
            r = m.CThostFtdcReqUserLoginField()
            r.BrokerID, r.UserID, r.Password = broker, investor, password
            api.ReqUserLogin(r, 1)

        def OnRspUserLogin(self, f, i, n, last):
            if i and i.ErrorID:
                print(f"[plan] 行情登录失败 {i.ErrorID}:{i.ErrorMsg}", flush=True)
                ev.set()
                return
            api.SubscribeMarketData([c.encode() for c in codes], len(codes))

        def OnRtnDepthMarketData(self, f):
            try:
                last = float(f.LastPrice)
                bid, ask = float(f.BidPrice1), float(f.AskPrice1)
                mid = (bid + ask) / 2 if bid < 1e30 and ask < 1e30 else last
                best = mid if mid > 0 else last
                if best <= 0:
                    return                      # 空盘口/无成交，别把已有价格冲掉
                out[f.InstrumentID] = {"last": last if last > 0 else mid, "mid": best,
                                       "upper": float(f.UpperLimitPrice),
                                       "lower": float(f.LowerLimitPrice),
                                       "oi": float(f.OpenInterest),
                                       "time": f.UpdateTime}
                ev.set()
            except Exception:
                pass

    api = m.CThostFtdcMdApi.CreateFtdcMdApi(str(flow))
    spi = Spi()
    api.RegisterSpi(spi)
    api.RegisterFront(md_front)
    api.Init()
    time.sleep(1.5)
    t0 = time.time()
    while time.time() - t0 < wait:
        ev.wait(1.0)
        ev.clear()
        if len(out) >= len(codes) * 0.6:
            break
    try:
        api.Release()
    except Exception:
        pass
    print(f"[plan] 行情：{len(out)}/{len(codes)} 个合约有报价", flush=True)
    return out


# ------------------------------------------------------------------ 计划
def load_latest(pattern: str) -> dict:
    files = sorted(LIVE.glob(pattern))
    if not files:
        return {}
    return json.loads(files[-1].read_text(encoding="utf-8"))


def build(capital: float, weights: list[float], book: Book, mains: dict,
          md: dict, targets: dict, arb: dict, fut_weights: dict) -> dict:
    plan = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "capital": capital,
            "weights": dict(zip(LEGS, weights)),
            "legs": {k: {"target": capital * w, "orders": [], "margin": 0.0,
                         "notional": 0.0, "notes": []} for k, w in zip(LEGS, weights)},
            "warnings": [], "total": {}}

    def px(code: str, fallback: float = 0.0) -> float:
        q = md.get(code) or {}
        return float(q.get("mid") or q.get("last") or fallback)

    # ---------- ① 趋势腿：按 weights_db 的品种权重，整数手 ----------
    budget = capital * weights[1]
    prod_w: dict[str, float] = fut_weights or {}
    ranked = sorted(prod_w.items(), key=lambda kv: -kv[1])
    spent_notional, spent_margin = 0.0, 0.0
    for prod, w in ranked:
        if spent_notional >= budget * 0.98:
            break
        main = None
        for cand in (prod, prod.lower(), prod.upper(), prod.capitalize()):
            m = mains.get(cand)
            if m:
                main = m["instrument"]
                break
        if not main:
            continue
        price = px(main)
        if price <= 0:
            continue
        mult = book.mult(main)
        mrate = book.mrate(main)
        one_margin = price * mult * mrate
        one_notional = price * mult
        if one_margin <= 0:
            continue
        want = budget * w
        lots = max(1, int(min(want, budget - spent_notional) // one_notional))
        lots = min(lots, 20)
        mg, nt = lots * one_margin, lots * one_notional
        if spent_margin + mg > capital * weights[1] * 1.15 + 1:
            lots = max(1, int((capital * weights[1] * 1.15 - spent_margin) // one_margin))
            mg, nt = lots * one_margin, lots * one_notional
        plan["legs"]["fut"]["orders"].append({
            "instrument": main, "exchange": (book.get(main) or {}).get("ExchangeID", ""),
            "direction": "买/卖", "lots": lots, "price": round(price, 2),
            "margin": round(mg, 2), "notional": round(nt, 2),
            "note": f"品种权重 {w*100:.1f}%（趋势腿按多周期投票方向择时，方向待信号确认）",
        })
        spent_notional += nt
        spent_margin += mg
    plan["legs"]["fut"]["margin"] = round(spent_margin, 2)
    plan["legs"]["fut"]["notional"] = round(spent_notional, 2)
    plan["legs"]["fut"]["notes"].append(
        f"按 weights_db 品种权重从大到小铺 {len(plan['legs']['fut']['orders'])} 个品种；"
        f"目标名义 {budget/1e4:.0f} 万，实配 {spent_notional/1e4:.0f} 万")

    # ---------- ② 卖方腿：商品期权卖跨式（用柜台原生合约 + 实时价） ----------
    sv_budget = capital * weights[0]
    sv_margin = sv_notional = 0.0
    today = time.strftime("%Y%m%d")
    # 每个有期权的品种，挑一个 12~60 天、行权价最全的到期
    fam_exp: dict[str, dict] = {}
    for code, r in book.rows.items():
        if not r["OptionsType"]:
            continue
        u = (r.get("UnderlyingInstrID") or "").strip()
        fam = re.sub(r"\d+$", "", u)
        if not fam or not (mains.get(fam) or mains.get(fam.lower())):
            continue
        exp = r.get("ExpireDate") or ""
        if exp < today:
            continue
        try:
            dte = (time.mktime(time.strptime(exp, "%Y%m%d")) -
                   time.mktime(time.strptime(today, "%Y%m%d"))) / 86400
        except Exception:
            continue
        if not (12 <= dte <= 60):
            continue
        d = fam_exp.setdefault(fam, {})
        d[exp] = d.get(exp, 0) + 1
    picks = {}
    for fam, exps in fam_exp.items():
        exp = min(exps, key=lambda e: (abs((time.mktime(time.strptime(e, "%Y%m%d")) -
                                           time.mktime(time.strptime(today, "%Y%m%d"))) / 86400 - 30) * 0.5
                                       - min(exps[e], 40) * 0.1))
        picks[fam] = exp
    # 按标的价挑平值跨式
    # 只做流动性最好的 8 个品种（按标的期货持仓量），且期权必须真的有报价
    def _oi(f):
        m = (mains.get(f) or mains.get(f.lower()) or {}).get("instrument")
        return float((md.get(m) or {}).get("oi") or 0)
    picks = dict(sorted(picks.items(), key=lambda kv: -_oi(kv[0]))[:8])
    n_fam = max(1, len(picks))
    per_fam = sv_budget / n_fam
    sv_groups, skipped = [], []
    for fam, exp in sorted(picks.items()):
        main_u = (mains.get(fam) or mains.get(fam.lower()) or {}).get("instrument")
        qu = md.get(main_u) or {}
        px_u = float(qu.get("mid") or qu.get("last") or 0)
        if px_u <= 0:
            continue
        opt_rows = [r for r in book.by_prod.get(fam, []) + book.by_prod.get(fam + "_o", [])
                    if r["OptionsType"] and (r.get("ExpireDate") or "") == exp]
        if not opt_rows:
            # CZCE 风格：产品名带 C/P 后缀
            for p2, rows2 in book.by_prod.items():
                if p2.startswith(fam) and p2 != fam:
                    opt_rows += [r for r in rows2 if r["OptionsType"] and (r.get("ExpireDate") or "") == exp]
        if not opt_rows:
            continue
        by_strike: dict[float, dict] = {}
        for r in opt_rows:
            try:
                k = float(r.get("StrikePrice") or 0)
            except Exception:
                continue
            if k <= 0:
                continue
            by_strike.setdefault(k, {})["C" if r["OptionsType"] == "1" else "P"] = r["InstrumentID"]
        both = sorted([(abs(k - px_u), k, v) for k, v in by_strike.items() if "C" in v and "P" in v])
        if not both:
            continue
        # 从最靠平值的往里挑，直到找到两边都真有报价的那一档
        picked = None
        for dist, kk, vv in both[:6]:
            pc = md.get(vv["C"], {}).get("mid") or md.get(vv["C"], {}).get("last") or 0
            pp = md.get(vv["P"], {}).get("mid") or md.get(vv["P"], {}).get("last") or 0
            if pc > 0 and pp > 0:
                picked = (kk, vv)
                break
        if not picked:
            skipped.append(fam + "（平值档无报价）")
            continue
        k, legs_codes = picked
        mult_u = book.mult(main_u) or 1
        mrate_u = book.mrate(main_u)
        if mrate_u >= 1:
            mrate_u = 0.12
        um = px_u * mult_u * mrate_u          # 标的 1 手保证金
        legs, mg = [], 0.0
        for kind in ("C", "P"):
            code = legs_codes[kind]
            price = md.get(code, {}).get("mid") or md.get(code, {}).get("last") or 0.0
            mult = book.mult(code) or mult_u
            otm = max(0.0, (k - px_u) if kind == "C" else (px_u - k))
            leg_mg = price * mult + max(0.5 * um - 0.5 * otm * mult, 0.5 * um)
            legs.append({"instrument": code, "price": round(float(price), 3), "mult": mult,
                         "margin": leg_mg, "notional": float(price) * mult})
            mg += leg_mg
        if mg <= 0 or any(L["price"] <= 0 for L in legs):
            skipped.append(fam)
            continue
        lots = int(per_fam // mg)
        lots = max(0, min(lots, 10))
        if lots <= 0 and sv_margin + mg <= sv_budget * 1.02:
            lots = 1
        if lots <= 0:
            continue
        for L in legs:
            plan["legs"]["sv"]["orders"].append({
                "instrument": L["instrument"],
                "exchange": (book.get(L["instrument"]) or {}).get("ExchangeID", ""),
                "direction": "卖出开仓", "lots": lots, "price": L["price"],
                "margin": round(lots * L["margin"], 2), "notional": round(lots * L["notional"], 2),
                "note": f"{fam} 卖跨式 K={k:g} 到期 {exp}",
            })
        sv_margin += lots * mg
        sv_notional += sum(lots * L["notional"] for L in legs)
        sv_groups.append(f"{fam}×{lots}")
    plan["legs"]["sv"]["margin"] = round(sv_margin, 2)
    plan["legs"]["sv"]["notional"] = round(sv_notional, 2)
    plan["legs"]["sv"]["notes"].append(
        f"商品期权卖跨式：{len(sv_groups)} 个品种（{'、'.join(sv_groups) or '无'}），"
        f"目标保证金 {sv_budget/1e4:.0f} 万，实配 {sv_margin/1e4:.0f} 万")
    if skipped:
        plan["legs"]["sv"]["notes"].append("期权无报价/盘口为空，暂不配：" + "、".join(skipped))
    if not sv_groups:
        plan["legs"]["sv"]["notes"].append("没有可用期权（要先有行情报价）")

    # ---------- ③ 套利腿：arb_targets 的腿，代码规范化 ----------
    arb_target = capital * weights[2]
    arb_margin = 0.0
    arb_notional = 0.0
    pkgs = 1 if arb_target >= 360000 else 0
    if pkgs:
        for pos in (arb.get("positions") or [])[:1]:
            for leg in (pos.get("legs") or []):
                code_part, qty = str(leg[0]), int(leg[1])
                p = parse_leg(code_part)
                if not p:
                    mf = re.match(r"^([A-Za-z_]+)(\d{4,6})$", code_part)
                    if mf:                       # 期货腿（如 IF202612）→ 换成本品种主力
                        fam = mf.group(1)
                        fut = (mains.get(fam) or mains.get(fam.lower()) or {}).get("instrument")
                        if fut:
                            price = px(fut)
                            mult = book.mult(fut)
                            plan["legs"]["arb"]["orders"].append({
                                "instrument": fut, "exchange": (book.get(fut) or {}).get("ExchangeID", ""),
                                "direction": "卖出开仓" if qty < 0 else "买入开仓", "lots": abs(qty),
                                "price": round(price, 2),
                                "margin": round(abs(qty) * price * mult * book.mrate(fut), 2),
                                "notional": round(abs(qty) * price * mult, 2),
                                "note": f"期货腿（源: {code_part}）",
                            })
                            arb_margin += abs(qty) * price * mult * book.mrate(fut)
                            arb_notional += abs(qty) * price * mult
                    else:
                        plan["legs"]["arb"]["notes"].append(f"无法解析 {code_part}")
                    continue
                prod, exp6, kind, strike = p
                sim = sim_option_code(book, prod, exp6, kind, strike) or sim_option_code(book, "IO", exp6, kind, strike)
                if not sim:
                    plan["legs"]["arb"]["notes"].append(f"柜台无 {code_part}")
                    continue
                price = px(sim)
                mult = book.mult(sim)
                mg = abs(qty) * (price * mult + 0.5 * 30000)
                plan["legs"]["arb"]["orders"].append({
                    "instrument": sim, "exchange": (book.get(sim) or {}).get("ExchangeID", ""),
                    "direction": "卖出开仓" if qty < 0 else "买入开仓", "lots": abs(qty),
                    "price": round(price, 3), "margin": round(mg, 2),
                    "notional": round(abs(qty) * price * mult, 2),
                    "note": f"{pos.get('product')} {pos.get('kind')} K={pos.get('K')}（源: {code_part}）",
                })
                arb_margin += mg
                arb_notional += abs(qty) * price * mult
    plan["legs"]["arb"]["margin"] = round(arb_margin, 2)
    plan["legs"]["arb"]["notional"] = round(arb_notional, 2)
    if not pkgs:
        plan["legs"]["arb"]["notes"].append(f"资金 {arb_target/1e4:.0f} 万 < 1 包（36 万保证金），先不开")

    # ---------- ④ 估值对冲腿：IM 缺失 → IC 代理 ----------
    cs_target = capital * weights[3]
    ic = (mains.get("IC") or {}).get("instrument")
    cs_margin = 0.0
    if ic:
        price = px(ic)
        mult = book.mult(ic)
        mrate = book.mrate(ic)
        basket = price * mult            # 1 手对冲对应的股票篮子
        mg = price * mult * mrate
        need = basket + mg
        if need <= 0:
            plan["legs"]["cs"]["notes"].append("没有 IC 报价，无法估算")
        elif cs_target >= need:
            lots = int(cs_target // need)
            plan["legs"]["cs"]["orders"].append({
                "instrument": ic, "exchange": (book.get(ic) or {}).get("ExchangeID", ""),
                "direction": "卖出开仓（对冲）", "lots": lots, "price": round(price, 2),
                "margin": round(lots * mg, 2), "notional": round(lots * basket, 2),
                "note": f"IC 代理 IM（柜台无 IM）；1 手需股票篮子 {basket/1e4:.0f} 万 + 保证金 {mg/1e4:.1f} 万",
            })
            cs_margin = lots * mg
            plan["legs"]["cs"]["notes"].append(
                f"股票篮子 {lots*basket/1e4:.0f} 万要在券商端买入（CTP 只能做期货），这里只算 IC 对冲 {lots} 手")
        else:
            plan["legs"]["cs"]["notes"].append(
                f"资金 {cs_target/1e4:.0f} 万不够 1 手（需 {need/1e4:.0f} 万 = 篮子 {basket/1e4:.0f} 万 + 保证金 {mg/1e4:.1f} 万），"
                f"要么把 cs 权重抬到 {need/capital*100:.1f}%，要么等资金 ≥ {need/weights[3]/1e4:.0f} 万")
    else:
        plan["legs"]["cs"]["notes"].append("柜台没有 IC/IM 合约")
    plan["legs"]["cs"]["margin"] = round(cs_margin, 2)
    plan["legs"]["cs"]["notional"] = round(plan["legs"]["cs"]["orders"][0]["notional"], 2) if plan["legs"]["cs"]["orders"] else 0.0

    # ---------- 汇总 ----------
    tot_mg = sum(v["margin"] for v in plan["legs"].values())
    tot_nt = sum(v["notional"] for v in plan["legs"].values())
    tot_lots = sum(o["lots"] for v in plan["legs"].values() for o in v["orders"])
    plan["total"] = {"margin": round(tot_mg, 2), "notional": round(tot_nt, 2),
                     "margin_usage": round(tot_mg / capital, 4) if capital else 0,
                     "tickets": tot_lots, "capital": capital}
    for k, w in zip(LEGS, weights):
        L = plan["legs"][k]
        L["target_share"] = w
        L["actual_share_margin"] = round(L["margin"] / tot_mg, 4) if tot_mg else 0
    if plan["total"]["margin_usage"] < 0.5:
        plan["warnings"].append(
            f"保证金只用到 {plan['total']['margin_usage']*100:.1f}%：整数手/合约缺失导致装不满，"
            f"可以把 --capital 调大或补足 cs 腿（IM/IC）")
    if "IM" not in mains:
        plan["warnings"].append("柜台没有 IM（中证1000）：cs 腿用 IC 代理，或让券商开通 IM")
    if not plan["legs"]["sv"]["orders"]:
        plan["warnings"].append("卖方腿没有可执行合约：柜台没有 MO（中证1000 期权）")
    return plan


def load_fut_weights() -> dict:
    files = sorted(LIVE.glob("weights_db_*.csv"))
    if not files:
        return {}
    w = defaultdict(float)
    for r in csv.DictReader(open(files[-1], encoding="utf-8-sig")):
        prod = str(r["sleeve"]).split("|")[0].strip()
        if prod not in FUT_PRODUCTS:
            continue
        try:
            w[prod] += float(r["w"])
        except Exception:
            pass
    return dict(w)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="plan_live")
    ap.add_argument("--capital", type=float, default=1e7)
    ap.add_argument("--weights", default="", help="sv,fut,arb,cs，默认 0.45,0.315,0.135,0.10")
    ap.add_argument("--no-md", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = json.loads(CFG.read_text(encoding="utf-8")) if CFG.exists() else {}
    weights = [float(x) for x in a.weights.split(",")] if a.weights else W_DEFAULT
    book = Book()
    mains = json.loads(MAINS.read_text(encoding="utf-8")).get("map", {}) if MAINS.exists() else {}
    targets = load_latest("targets_*.json")
    arb = load_latest("arb_targets_*.json")
    fut_w = load_fut_weights()

    codes = []
    for k, m in mains.items():
        codes.append(m["instrument"])          # 全部主力（期货 + IC/IF/IH）
    for o in (targets.get("orders") or []):
        for leg in str(o.get("legs") or "").split("|"):
            if leg.strip():
                code = leg.split(":")[0].strip()
                p = parse_leg(code)
                if p:
                    for prod in ([p[0], "IO"] if p[0] == "MO" else [p[0]]):
                        c = sim_option_code(book, prod, p[1], p[2], p[3])
                        if c:
                            codes.append(c)
    md = {}
    if not a.no_md and codes:
        md = quotes(list(dict.fromkeys(codes)), cfg.get("md_front", ""), cfg.get("broker_id", ""),
                    cfg.get("investor", ""), cfg.get("password", ""))
        # 第二轮：把候选期权腿也订阅上（卖方 + 套利）
        extra = []
        try:
            from execution.plan_live import Book as _B
            want_fam = {k.lower(): k for k in mains}
            for p2, rows2 in book.by_prod.items():
                base = p2.rstrip("CP").lower() if p2.endswith(("C", "P")) else p2.lower()
                if base not in want_fam:
                    continue
                for r in rows2:
                    if r["OptionsType"] and (r.get("ExpireDate") or "") >= time.strftime("%Y%m%d"):
                        extra.append(r["InstrumentID"])
        except Exception:
            pass
        for pos in (arb.get("positions") or []):
            for leg in (pos.get("legs") or []):
                p2 = parse_leg(str(leg[0]))
                if p2:
                    for prod in ([p2[0]] + (["IO"] if p2[0] == "MO" else [])):
                        c = sim_option_code(book, prod, p2[1], p2[2], p2[3])
                        if c:
                            extra.append(c)
        extra = [c for c in dict.fromkeys(extra) if c not in md][:220]
        if extra:
            md.update(quotes(extra, cfg.get("md_front", ""), cfg.get("broker_id", ""),
                             cfg.get("investor", ""), cfg.get("password", ""), wait=14))

    plan = build(a.capital, weights, book, mains, md, targets, arb, fut_w)
    OUT.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    if a.json:
        print(json.dumps(plan, ensure_ascii=False))
        return 0

    print(f"\n[plan] 资金 {a.capital/1e4:,.0f} 万 · 权重 " +
          " / ".join(f"{LEG_CN[k]} {w*100:.1f}%" for k, w in zip(LEGS, weights)))
    print(f"{'腿':10s}{'目标':>10s}{'实际保证金':>12s}{'名义':>12s}{'占比':>8s}  明细")
    for k in LEGS:
        L = plan["legs"][k]
        print(f"{LEG_CN[k]:10s}{L['target']/1e4:>9.0f}万{L['margin']/1e4:>11.0f}万"
              f"{L['notional']/1e4:>11.0f}万{L['actual_share_margin']*100:>7.1f}%  "
              f"{len(L['orders'])} 张/组")
        for o in L["orders"][:6]:
            print(f"    {o['instrument']:14s} {o['direction']:8s} {o['lots']:>3d} 手 "
                  f"@{o['price']:>10.2f}  保证金 {o['margin']/1e4:>7.1f} 万")
        for n in L["notes"]:
            print(f"    · {n}")
    t = plan["total"]
    print(f"\n[plan] 合计：保证金 {t['margin']/1e4:,.0f} 万（占用 {t['margin_usage']*100:.1f}%），"
          f"名义 {t['notional']/1e4:,.0f} 万，共 {t['tickets']} 手/张")
    for w in plan["warnings"]:
        print(f"[plan] ⚠ {w}")
    print(f"[plan] 已写 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
