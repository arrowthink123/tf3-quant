# -*- coding: utf-8 -*-
"""V3 看板 · 四策略透视（只读数据接口，不影响 V1 / V2 的任何行为）。

    /api/v3/overview    四腿（卖方/趋势/套利/估值对冲）的资金、收益、风险、对冲、长期曲线

数据来源（全部是已有产物，不重新回测）
    portfolio/out/legs4.parquet    四腿日收益（985 个交易日，2022-08-31 → 2026-10-30）
    portfolio/out/legs5.parquet    同上 + 国债腿
    portfolio/out/combine4.json    官方四腿口径（权重、资金阶梯、相关性）
    portfolio/out/plan_min4.json   最低资金方案（A/B/C 三种模式 × 资金档位）

口径
    日收益 = Σ 敞口_i × 腿_i 的日收益 + 闲置保证金 × 1.5%/年
    年化   = (1+累计)^(244/天数) - 1        （与 portfolio/combine4.py 一致）
    保证金 = Σ 保证金率_i × 敞口_i          （sv 25% / fut 12% / arb 29% / cs 114%）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
LIVE = ROOT / "execution" / "out" / "live"

LEGS = ["sv", "fut", "arb", "cs"]
NAME = {"sv": "期权卖方", "fut": "趋势跟踪", "arb": "期权套利", "cs": "估值对冲"}
FULL = {"sv": "商品期权卖方 · IV 期限结构择时",
        "fut": "商品期货趋势跟踪 · 20 日突破",
        "arb": "期权跨期/跨式套利 · 严格配对",
        "cs": "中证1000 选股 + IM 股指对冲"}
COLOR = {"sv": "#3ddc97", "fut": "#58a6ff", "arb": "#b48ef7", "cs": "#ffb454"}
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14}
W_REC = {"sv": 0.45, "fut": 0.315, "arb": 0.135, "cs": 0.10}
CASH_YIELD = 0.015
ANN = 244.0

SCEN = [
    {"key": "bal", "name": "平衡版（推荐权重）", "e": W_REC, "capital": 1e7,
     "note": "45 / 31.5 / 13.5 / 10，保证金占用约 30%；归档口径年化 5.15%、Calmar 2.11（不计现金）"},
    {"key": "full", "name": "资金饱满版（92% 占用）", "e": {"sv": 1.994, "fut": 0.632, "arb": 0.248, "cs": 0.24},
     "capital": 5e6, "note": "四腿最低资金 500 万方案：2 张 IM + 1.6 组套利，保证金用到 92%"},
    {"key": "min", "name": "最低资金版（200 万）", "e": {"sv": 0.40, "fut": 0.0, "arb": 0.6207, "cs": 0.60},
     "capital": 2e6, "note": "1 张 IM + 1 组套利 + 0.4×卖方，跑得起来的底线；资金不够先砍趋势腿"},
    {"key": "max", "name": "收益最大版", "e": {"sv": 2.80, "fut": 1.75, "arb": 0.0, "cs": 0.0},
     "capital": 5e6, "note": "只做卖方 + 趋势，最大回撤与波动都最大（Calmar 2.01）"},
]

_CACHE: dict[str, tuple[float, object]] = {}


# ------------------------------------------------------------------ 工具
def _r(x, n=6):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, n)


def _stat(r: pd.Series) -> dict:
    r = r.dropna()
    if not len(r):
        return {}
    nav = (1 + r).cumprod()
    tot = float(nav.iloc[-1] - 1)
    yrs = len(r) / ANN
    ann = (1 + tot) ** (1 / yrs) - 1 if tot > -1 else -1.0
    mdd = float((nav / nav.cummax() - 1).min())
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {"total": _r(tot), "annual": _r(ann), "vol": _r(r.std() * np.sqrt(ANN)),
            "sharpe": _r(r.mean() / r.std() * np.sqrt(ANN)) if r.std() else None,
            "mdd": _r(mdd), "calmar": _r(ann / abs(mdd)) if mdd else None,
            "worst_day": _r(r.min()), "best_day": _r(r.max()),
            "worst_month": _r(m.min()), "best_month": _r(m.max()),
            "month_win": _r((m > 0).mean()), "day_win": _r((r > 0).mean()),
            "days": int(len(r)), "months": int(len(m))}


def _monthly(r: pd.Series) -> dict:
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {d.strftime("%Y-%m"): _r(v) for d, v in m.items()}


def _series(e: dict, legs: pd.DataFrame, cash: bool = True) -> pd.Series:
    ex = np.array([float(e.get(c, 0.0)) for c in LEGS])
    mg = float(sum(MARGIN[c] * float(e.get(c, 0.0)) for c in LEGS))
    extra = CASH_YIELD / ANN * max(0.0, 1 - mg) if cash else 0.0
    return pd.Series(legs.values @ ex + extra, index=legs.index)


def _risk_contrib(e: dict, legs: pd.DataFrame) -> dict:
    ex = np.array([float(e.get(c, 0.0)) for c in LEGS])
    cov = legs.cov().values * ANN
    pv = float(ex @ cov @ ex)
    if pv <= 0:
        return {c: 0.0 for c in LEGS}
    return {c: _r(ex[i] * (cov @ ex)[i] / pv) for i, c in enumerate(LEGS)}


def _nav(r: pd.Series) -> list:
    nav = (1 + r.fillna(0)).cumprod() * 100.0
    return [round(float(v), 3) for v in nav.values]


def _dd(r: pd.Series) -> list:
    nav = (1 + r.fillna(0)).cumprod()
    dd = nav / nav.cummax() - 1
    return [round(float(v), 5) for v in dd.values]


def _yearly(r: pd.Series) -> dict:
    g = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)
    return {str(k): _r(v) for k, v in g.items()}


# ------------------------------------------------------------------ 主构建
def build() -> dict:
    legs = pd.read_parquet(OUT / "legs4.parquet")[LEGS]
    legs = legs.dropna()
    dates = legs.index
    labels = [d.strftime("%Y-%m-%d") for d in dates]

    # ---------- 单腿
    leg_pack, navs = {}, {}
    for c in LEGS:
        r = legs[c]
        navs[c] = _nav(r)
        # 收益分解用：逐日收益（前端按情景敞口算贡献曲线）
        cum = (W_REC[c] * r.fillna(0)).cumsum()
        leg_pack[c] = {
            "key": c, "name": NAME[c], "full": FULL[c], "color": COLOR[c],
            "margin_rate": MARGIN[c],
            "perf": _stat(r), "nav": navs[c], "dd": _dd(r),
            "monthly": _monthly(r), "yearly": _yearly(r),
            "ret": [round(float(v), 6) for v in r.fillna(0).values],
            "cum_contrib_bal": [round(float(v), 5) for v in cum.values],
            "weight": W_REC[c],
        }

    # ---------- 相关性
    corr = legs.corr()
    rolling_pairs = [("sv", "fut"), ("arb", "cs"), ("sv", "cs"), ("fut", "cs"), ("sv", "arb"), ("fut", "arb")]
    roll = {}
    for a, b in rolling_pairs:
        s = legs[a].rolling(60).corr(legs[b])
        roll[f"{a}~{b}"] = [_r(v, 4) for v in s.values]

    # ---------- 组合（平衡版）上的对冲分析
    e_bal = W_REC
    port = _series(e_bal, legs, cash=False)      # 对冲分析用不含现金的口径，避免干扰
    contrib = {c: e_bal[c] * legs[c] for c in LEGS}
    var_port = float(port.var())
    wsum_vol = float(sum(abs(e_bal[c]) * legs[c].std() for c in LEGS))
    eps_view = []
    # 组合回撤区间（连续位于前高下方 ≥ 4 天、幅度 ≥ 0.15% 的一段，取最深 5 段）
    nav = (1 + port.fillna(0)).cumprod()
    dd = nav / nav.cummax() - 1
    dv = dd.values
    runs, i = [], 0
    while i < len(dv):
        if dv[i] < -0.0015:
            j = i
            while j + 1 < len(dv) and dv[j + 1] < -0.0015:
                j += 1
            lo = i + int(np.argmin(dv[i:j + 1]))
            start = i
            while start > 0 and dd.iloc[start] > -1e-12:
                break
            runs.append((max(0, i - 1), lo, j))
            i = j + 1
        else:
            i += 1
    rows = []
    for a, lo, b in runs:
        if b - a < 3:
            continue
        seg = slice(a, b + 1)
        legs_seg = {c: _r((1 + legs[c].iloc[seg]).prod() - 1) for c in LEGS}
        best = max(legs_seg, key=lambda k: legs_seg[k] or -9)
        rows.append({
            "start": labels[a], "end": labels[lo],
            "days": int(lo - a),
            "port": _r(float(dv[lo])),
            "legs": legs_seg,
            "best": best, "best_ret": legs_seg[best],
            "offset": _r(sum(v for v in legs_seg.values() if v and v > 0)),
        })
    rows.sort(key=lambda x: x["port"] or 0)
    eps_view = rows[:5]

    # 组合最差 8 天，各腿当天的贡献（单位：%/天，按平衡版权重）
    worst_idx = port.nsmallest(8).index
    worst_days = []
    for d in worst_idx:
        worst_days.append({
            "date": d.strftime("%Y-%m-%d"),
            "port": _r(port.loc[d]),
            "legs": {c: _r(float(contrib[c].loc[d])) for c in LEGS},
        })

    # 每条腿在组合下跌日里的「救场」表现
    per_leg_hedge = []
    down = port < 0
    for c in LEGS:
        up_on_down = float((contrib[c][down] > 0).mean()) if down.any() else 0.0
        off = float(contrib[c][down].sum()) / max(1, int(down.sum()))
        per_leg_hedge.append({
            "key": c, "name": NAME[c], "color": COLOR[c],
            "pct_up_when_port_down": _r(up_on_down),
            "avg_contrib_when_port_down": _r(off),
            "corr_with_port": _r(float(legs[c].corr(port))),
            "corr_with_legs": {k: _r(float(corr.loc[c, k])) for k in LEGS},
            "same_down_months": None,
        })

    # 两两「互补度」：月同向率 + 日同向率
    mret = legs.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    pairs = []
    for i, a in enumerate(LEGS):
        for b in LEGS[i + 1:]:
            pairs.append({
                "a": a, "b": b,
                "name": f"{NAME[a]} ↔ {NAME[b]}",
                "corr": _r(float(corr.loc[a, b])),
                "same_day": _r(float((np.sign(legs[a]) == np.sign(legs[b])).mean())),
                "same_month": _r(float((np.sign(mret[a]) == np.sign(mret[b])).mean())),
                "color": COLOR[a],
            })
    for p in per_leg_hedge:
        p["same_down_months"] = _r(float((mret[p["key"]] < 0).mean()))

    # 分散化比率：等权波动和 / 组合波动
    ratio = {"port_vol": _r(float(port.std() * np.sqrt(ANN))),
             "wsum_vol": _r(wsum_vol * np.sqrt(ANN)),
             "ratio": _r(wsum_vol * np.sqrt(ANN) / float(port.std() * np.sqrt(ANN))),
             "port_mdd": _r(float(dd.min())),
             "worst_leg_mdd": _r(min(float(v["perf"]["mdd"] or 0) for v in leg_pack.values()))}

    # 组合相关性说明（文字洞察，前端直接展示）
    insight = []
    cs_arb = float(corr.loc["cs", "arb"])
    insight.append(f"套利 ↔ 估值对冲 相关系数 {cs_arb:+.2f}：这是整个组合唯一一条稳定的负相关（"
                   f"股票跌时对冲腿赚钱、套利腿同时受益于波动放大），也是 Calmar 能到 2 以上的主因。")
    insight.append(f"卖方 / 趋势 / 估值对冲 三条腿两两相关都在 ±0.02 以内，"
                   f"等于三条独立收益源，加在一起波动只按 √3 增长、收益按 3 增长。")
    insight.append(f"四条腿加权波动和 {wsum_vol * np.sqrt(ANN) * 100:.2f}%，组合实际波动 "
                   f"{ratio['port_vol'] * 100:.2f}%，分散化把风险砍掉 "
                   f"{(1 - ratio['port_vol'] / (wsum_vol * np.sqrt(ANN))) * 100:.0f}%。")
    insight.append(f"组合最大回撤 {ratio['port_mdd'] * 100:.2f}%，最差单腿 {ratio['worst_leg_mdd'] * 100:.2f}%，"
                   f"对冲之后回撤被压到单腿的三分之一量级。")
    # 收益 / 风险错配（平衡版权重）
    rc = _risk_contrib(e_bal, legs)
    ac = {c: e_bal[c] * leg_pack[c]["perf"]["annual"] for c in LEGS}
    tot_ac = sum(ac.values()) or 1
    heavy = max(rc, key=lambda k: rc[k] or 0)
    light = min(LEGS, key=lambda k: abs(rc[k] or 0))
    insight.append(f"收益和风险不是同一个人扛：{NAME[heavy]} 拿走 {ac[heavy] / tot_ac * 100:.0f}% 的收益，"
                   f"但承担了 {rc[heavy] * 100:.0f}% 的风险；{NAME[light]} 只占 {abs(rc[light]) * 100:.1f}% 风险，"
                   f"却稳定贡献 {ac[light] / tot_ac * 100:.1f}% 收益——把低相关、小波动的东西加进来才划算。")

    # ---------- 情景（资金阶梯）
    scen_pack = []
    leg_ann = {c: float(leg_pack[c]["perf"]["annual"] or 0) for c in LEGS}
    for s in SCEN:
        e = {c: float(s["e"].get(c, 0.0)) for c in LEGS}
        r = _series(e, legs, cash=True)
        r0 = _series(e, legs, cash=False)
        mg = sum(MARGIN[c] * e[c] for c in LEGS)
        scen_pack.append({
            "key": s["key"], "name": s["name"], "note": s["note"], "e": {c: _r(e[c], 4) for c in LEGS},
            "capital": s["capital"],
            "margin": _r(mg), "expo": _r(sum(e.values())),
            "perf": _stat(r), "perf_no_cash": _stat(r0),
            "contrib": {c: _r(e[c] * leg_ann[c]) for c in LEGS},
            "risk": _risk_contrib(e, legs),
            "nav": _nav(r), "dd": _dd(r),
            "yearly": _yearly(r), "monthly": _monthly(r),
            "cash": _r(CASH_YIELD * max(0.0, 1 - mg)),
        })

    # 组合月度热力图（平衡版）
    return {
        "ok": True,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "period": {"start": labels[0], "end": labels[-1], "days": int(len(dates))},
        "dates": labels,
        "legs": leg_pack,
        "corr": {"names": LEGS, "label": {c: NAME[c] for c in LEGS},
                 "color": {c: COLOR[c] for c in LEGS},
                 "matrix": [[_r(float(corr.loc[a, b]), 4) for b in LEGS] for a in LEGS]},
        "rolling": {"labels": labels, "pairs": [
            {"key": k, "name": "{} ↔ {}".format(NAME[k.split('~')[0]], NAME[k.split('~')[1]]),
             "values": v} for k, v in roll.items()]},
        "hedge": {"pairs": pairs, "episodes": eps_view, "worst_days": worst_days,
                  "per_leg": per_leg_hedge, "ratio": ratio, "insight": insight},
        "scenarios": scen_pack,
        "ctp": ctp_block(),
        "margin": MARGIN, "weights_recommended": W_REC,
        "notes": [
            "口径：日收益 = Σ 敞口×腿部日收益 + 闲置保证金 1.5%/年；年化 = (1+累计)^(244/天数)-1，与 portfolio/combine4.py 一致。",
            "四腿样本：2022-08-31 → 2026-10-30，985 个交易日（含 2024-02 微盘股流动性危机、2025-04 关税冲击）。",
            "「平衡版」不含现金收益时年化 5.15%、最大回撤 -2.43%、Calmar 2.11，与报告归档_20261119e/f 一致。",
            "数据只读：legs4.parquet（四腿日收益）+ combine4.json + plan_min4.json，不触发任何回测。",
        ],
    }


# ------------------------------------------------------------------ 仿真柜台
def _age_sec(ts: str | None) -> float | None:
    try:
        from datetime import datetime
        ts = str(ts).replace("T", " ")[:19]
        return max(0.0, (datetime.now() - datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")).total_seconds())
    except Exception:
        return None


def ctp_block() -> dict:
    """仿真柜台实况：账户快照 + 主力合约映射（都来自 execution，缺文件就返回 ok=False）。"""
    out = {"ok": False, "note": "", "front": {}, "account": {}, "positions": [],
           "summary": {}, "mains": {}, "instruments": {}, "ts": ""}
    try:
        cfg = json.loads((LIVE / "ctp.json").read_text(encoding="utf-8"))
        out["broker"] = cfg.get("broker_id", "")
        out["investor"] = cfg.get("investor", "")
        out["front"] = {"trade": cfg.get("trade_front", ""), "md": cfg.get("md_front", "")}
        out["api_hint"] = cfg.get("api_version_hint", "")
    except Exception:
        pass
    try:
        snap = json.loads((LIVE / "ctp_account.json").read_text(encoding="utf-8"))
        out["ts"] = snap.get("ts", "")
        out["age_sec"] = _age_sec(out["ts"])
        out["trading_day"] = snap.get("trading_day", "")
        out["account"] = snap.get("account", {})
        out["summary"] = snap.get("summary", {})
        out["positions"] = snap.get("positions", [])
        out["orders"] = snap.get("orders", [])[-12:]
        out["trades"] = snap.get("trades", [])[-12:]
        out["ok"] = bool(snap.get("ok"))
        # 有 ctp_live 的实时文件就叠加最新价/浮动盈亏（优先于柜台滞后的 PositionProfit）
        try:
            lv = json.loads((LIVE / "ctp_account_live.json").read_text(encoding="utf-8"))
            age = _age_sec(lv.get("ts", ""))
            if (age is not None and age < 180) and lv.get("positions"):
                by = {(p.get("instrument"), p.get("direction")): p for p in lv["positions"]}
                for p in out["positions"]:
                    q = by.get((p.get("instrument"), p.get("direction")))
                    if not q:
                        continue
                    p["last"] = q.get("last")
                    p["quote_age"] = q.get("quote_age")
                    if q.get("last"):
                        p["position_profit"] = q.get("live_pnl")
                sm = dict(out.get("summary") or {})
                if (lv.get("summary") or {}).get("live_pnl") is not None:
                    sm["position_profit"] = lv["summary"]["live_pnl"]
                    sm["equity"] = lv["summary"].get("equity_live", sm.get("equity"))
                    out["summary"] = sm
                out["live_ts"] = lv.get("ts")
                out["live_age_sec"] = age
        except Exception:
            pass
    except Exception as e:
        out["note"] = f"没有 ctp_account.json（先跑 python -m execution.ctp_account）：{e}"
    try:
        mi = json.loads((LIVE / "instruments.json").read_text(encoding="utf-8"))
        out["instruments"] = {"ts": mi.get("ts", ""), "count": mi.get("count", 0)}
    except Exception:
        pass
    # 净值历史（每次「同步仿真账户」追加一条）
    try:
        hist = []
        hp = LIVE / "ctp_equity.jsonl"
        if hp.exists():
            for line in hp.read_text(encoding="utf-8").splitlines()[-600:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    hist.append(json.loads(line))
                except Exception:
                    pass
        out["equity_history"] = hist
    except Exception:
        out["equity_history"] = []
    # 计划配仓（execution/plan_live.py 生成）
    try:
        pl = json.loads((LIVE / "plan_live.json").read_text(encoding="utf-8"))
        out["plan"] = {
            "ts": pl.get("ts", ""), "capital": pl.get("capital"), "weights": pl.get("weights"),
            "total": pl.get("total", {}), "warnings": pl.get("warnings", [])[:6],
            "legs": {k: {"target": v.get("target"), "margin": v.get("margin"),
                         "notional": v.get("notional"), "tickets": len(v.get("orders") or []),
                         "notes": (v.get("notes") or [])[:3],
                         "orders": [{kk: o.get(kk) for kk in ("instrument", "direction", "lots", "price", "margin")}
                                    for o in (v.get("orders") or [])[:8]]}
                     for k, v in (pl.get("legs") or {}).items()},
        }
    except Exception:
        out["plan"] = None
    try:
        mc = json.loads((LIVE / "main_contracts.json").read_text(encoding="utf-8"))
        out["mains"] = mc.get("map", {})
        out["mains_ts"] = mc.get("ts", "")
    except Exception:
        pass
    return out


def handle(path: str, q: dict | None = None) -> dict:
    key = "overview"
    hit = _CACHE.get(key)
    now = time.time()
    if hit and now - hit[0] < 300:
        # 柜台数字每次都重新读（账户/持仓变化快，不能跟着 5 分钟缓存走）
        try:
            hit[1]["ctp"] = ctp_block()
        except Exception:
            pass
        return hit[1]
    try:
        val = build()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    _CACHE[key] = (now, val)
    return val


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    d = handle("/api/v3/overview")
    if not d.get("ok"):
        raise SystemExit(d)
    print("period", d["period"])
    for c in LEGS:
        p = d["legs"][c]["perf"]
        print(f"{NAME[c]:6s} 年化 {p['annual']*100:6.2f}%  波动 {p['vol']*100:5.2f}%  "
              f"回撤 {p['mdd']*100:6.2f}%  Calmar {p['calmar']:5.2f}  月胜率 {p['month_win']*100:.0f}%")
    for s in d["scenarios"]:
        p, p0 = s["perf"], s["perf_no_cash"]
        print(f"[{s['name']}] 占用 {s['margin']*100:.0f}% 名义 {s['expo']:.2f}×  "
              f"年化 {p['annual']*100:6.2f}% (无现金 {p0['annual']*100:6.2f}%)  "
              f"回撤 {p['mdd']*100:6.2f}%  Calmar {p['calmar']:.2f}  Sharpe {p['sharpe']:.2f}")
    print("分散化比率", d["hedge"]["ratio"])
