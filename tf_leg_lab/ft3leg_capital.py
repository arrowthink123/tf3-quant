"""三腿/四腿 × 微调模型：加入「合理资金使用率」后的资金曲线（2026-12-03）。

口径全部沿用项目既有定义（不新造）：
  保证金占用系数 MARGIN（每 1 元名义仓位需要的资金）
      sv 期权卖方 0.25 / arb 期权套利 0.29 / cta 商品趋势 0.12 / cs 股指对冲 1.14
      来源 portfolio/{stress_margin,plan_min4,combine4}.py
  闲置现金收益 CASH_YIELD = 1.5%/年（同上）
  硬约束（portfolio/config.yaml）
      总占用目标 70%、硬上限 75%（max_capital_usage）
      期权卖方总资金 ≤ 30%（tail_risk.seller_capital_cap）
      套利保证金 ≤ 65%（risk.arb_margin_cap）
      追保线 100%
  标的口径：1 手 IM 对冲 = 120 万篮子名义；套利 1 包保证金 36 万；卖方 1 组保证金 20 万

输入 out/ft3/ft3_legs_daily.csv（名义 1 单位、日均仓 1）、ft3_best_daily.csv
输出 out/ft3/cap_*.json|csv → ft3leg_capital_report.py 出 PDF
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
F3 = BASE / "tf_leg_lab" / "out" / "ft3"

MARGIN = {"sv": 0.25, "arb": 0.29, "cta": 0.12, "cs": 1.14}
CASH_YIELD = 0.015
TARGET, HARD_CAP = 0.70, 0.75
SV_CAP, ARB_CAP = 0.30, 0.65
UNIT_CS, UNIT_ARB, UNIT_SV = 120e4, 36e4, 20e4       # 名义 120万 / 保证金 36万 / 保证金 20万
C0 = 1000e4

W3 = {"sv": 0.50 / 0.90, "arb": 0.30 / 0.90, "cta": 0.10 / 0.90}
W4 = {"sv": 0.50, "arb": 0.30, "cs": 0.10, "cta": 0.10}
VAR = ["trail", "base", "ft"]
CN = {"sv": "期权卖方", "arb": "期权套利", "cta": "商品海龟CTA", "cs": "股指对冲"}
LBL = {"trail": "不用模型", "base": "零样本", "ft": "微调"}


def perf(r, cash=None) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, win=(r > 0).mean() * 100,
                worst1=r.min() * 100, days=len(r))


def occ_of(w: dict) -> float:
    return sum(w[k] * MARGIN[k] for k in w)


def cap_returns(r_notional: pd.Series, occ1x: float, use: float) -> pd.Series:
    """名义收益 → 资金收益：杠杆 k=use/occ1x，闲置现金按 1.5%/年计息。"""
    k = use / occ1x
    idle = max(0.0, 1 - use)
    return r_notional * k + idle * CASH_YIELD / 252


def occ_path(r_notional: pd.Series, occ1x: float, use: float) -> pd.Series:
    """固定名义（不主动减仓）时，占用随权益涨跌漂移。"""
    k = use / occ1x
    eq = (1 + r_notional * k).cumprod()
    return use / eq


def relever(r_notional: pd.Series, occ1x: float, use: float, freq="M") -> tuple[pd.Series, pd.Series]:
    """每期把占用拉回目标（比例再平衡）。"""
    k0 = use / occ1x
    lev = pd.Series(k0, index=r_notional.index, dtype=float)
    per = r_notional.index.to_period(freq)
    for p in per.unique()[:-1]:
        m = per == p
        eq_end = float((1 + (r_notional[m] * lev[m])).prod())
        lev[per > p] *= 1 / eq_end
    r = r_notional * lev
    return r, lev


def margin_trim(r_notional: pd.Series, occ1x: float, use: float) -> tuple[pd.Series, dict]:
    """占用超 75% 自查线 → 次日按比例减到 70%（模拟真实风控动作）。"""
    k0 = use / occ1x
    eq, k = 1.0, k0
    levs, trims = [], []
    for dt, r in r_notional.items():
        levs.append(k)
        eq *= (1 + k * r)
        occ_now = use * (k / k0) / eq
        if occ_now > HARD_CAP:
            trims.append((dt, occ_now * 100, k / k0))
            k = k * (TARGET / occ_now)
    lev = pd.Series(levs, index=r_notional.index)
    r = r_notional * lev
    eqs = (1 + r).cumprod()
    return r, {"n_trim": len(trims),
               "trims": [(str(d.date()), round(o, 1), round(dl, 2)) for d, o, dl in trims],
               "avg_lev": float(lev.mean()), "end_lev": float(lev.iloc[-1]),
               "end_occ": float(use * (lev.iloc[-1] / k0) / eqs.iloc[-1] * 100)}


def unit_weights(C: float, w: dict, use: float, occ1x: float) -> dict:
    """整数化：cs 手数 / 套利包数 / 卖方组数；cta 视为连续（27 品种）。剩余不投，留现金。"""
    k = use / occ1x
    n_cs = int(np.floor(w.get("cs", 0) * k * C / UNIT_CS))
    n_arb = int(np.floor(w.get("arb", 0) * k * C * MARGIN["arb"] / UNIT_ARB))
    n_sv = int(np.floor(w.get("sv", 0) * k * C * MARGIN["sv"] / UNIT_SV))
    e = {"cs": n_cs * UNIT_CS / C,
         "arb": n_arb * UNIT_ARB / MARGIN["arb"] / C,
         "sv": n_sv * UNIT_SV / MARGIN["sv"] / C}
    used = sum(MARGIN[x] * e[x] for x in e)
    e["cta"] = min(w.get("cta", 0) * k, max(0.0, use - used) / MARGIN["cta"])
    return {"e": e, "n_cs": n_cs, "n_arb": n_arb, "n_sv": n_sv,
            "occ": sum(MARGIN[x] * e[x] for x in e),
            "按设计占用": use * 100, "颗粒度损失pp": (use - sum(MARGIN[x] * e[x] for x in e)) * 100}


def main():
    legs = pd.read_csv(F3 / "ft3_legs_daily.csv", index_col=0, parse_dates=True)
    best = pd.read_csv(F3 / "ft3_best_daily.csv", index_col=0, parse_dates=True)

    # ---------- 组合名义收益
    P = {}
    for tag, W in [("3leg", W3), ("4leg", W4)]:
        for v in VAR:
            P[f"{tag}|{v}"] = sum(legs[f"{k}|{v}"] * W[k] for k in W)
    bw = json.load(open(F3 / "ft3_stats.json", encoding="utf-8"))["best|ercw"]
    P["best"] = sum(best[k] * bw[k] for k in ["sv", "arb", "cta", "cs"])

    def pr(tag):
        """该组合的「名义收益」序列（统一用微调版）。"""
        return P["best"] if tag == "best" else P[f"{tag}|ft"]

    # ---------- 合理使用率：三个约束取最小
    cons = {}
    for tag, W in [("3leg", W3), ("4leg", W4)]:
        occ1 = occ_of(W)
        # 卖方资金 ≤30% → 名义杠杆上限
        k_sv = SV_CAP / (W["sv"] * MARGIN["sv"])
        k_arb = ARB_CAP / (W["arb"] * MARGIN["arb"])
        k_tot = TARGET / occ1
        k = min(k_sv, k_arb, k_tot)
        cons[tag] = {"occ1x": occ1, "k_sv": k_sv, "k_arb": k_arb, "k_tot": k_tot, "k": k, "use": k * occ1,
                     "bind": "卖方30%上限" if k == k_sv else ("总占用70%目标" if k == k_tot else "套利65%上限")}
    occ1_best = occ_of(bw)
    k_best = min(SV_CAP / (bw["sv"] * MARGIN["sv"]), TARGET / occ1_best)
    cons["best"] = {"occ1x": occ1_best, "k": k_best, "use": k_best * occ1_best,
                    "bind": "卖方30%上限" if k_best == SV_CAP / (bw["sv"] * MARGIN["sv"]) else "总占用70%目标"}

    # ---------- 分腿资金占用（三档）
    leg_occ = {}
    for tag in ["3leg", "4leg", "best"]:
        W = {"3leg": W3, "4leg": W4, "best": bw}[tag]
        leg_occ[tag] = {}
        for use in (TARGET, cons[tag]["use"], 0.85):
            k = use / cons[tag]["occ1x"]
            leg_occ[tag][f"{use:.2f}"] = {k2: float(W[k2] * k * MARGIN[k2] * 100) for k2 in W}

    # ---------- 资金曲线：三档使用率
    res, curves, occs = {}, {}, {}
    for tag in ["3leg", "4leg", "best"]:
        for use in sorted({TARGET, round(cons[tag]["use"], 4), 0.85}):
            key = f"{tag}|{use:.2f}"
            r = cap_returns(pr(tag), cons[tag]["occ1x"], use)
            res[key] = {**perf(r), "use": use * 100, "lev": use / cons[tag]["occ1x"]}
            curves[key] = (1 + r).cumprod() * C0
            occs[key] = occ_path(pr(tag), cons[tag]["occ1x"], use) * 100
    # 0.50 保守档
    for tag in ["3leg", "4leg", "best"]:
        key = f"{tag}|0.50"
        r = cap_returns(pr(tag), cons[tag]["occ1x"], 0.50)
        res[key] = {**perf(r), "use": 50.0, "lev": 0.50 / cons[tag]["occ1x"]}
        curves[key] = (1 + r).cumprod() * C0
        occs[key] = occ_path(pr(tag), cons[tag]["occ1x"], 0.50) * 100

    # ---------- 动态再平衡 / 减仓
    dyn = {}
    for tag in ["3leg", "4leg", "best"]:
        use = cons[tag]["use"]
        r_re, lev = relever(pr(tag), cons[tag]["occ1x"], use, "M")
        r_trim, tr = margin_trim(pr(tag), cons[tag]["occ1x"], use)
        dyn[tag] = {"monthly_relever": {**perf(r_re), "avg_lev": float(lev.mean())},
                    "fixed_notional": {**perf(cap_returns(pr(tag), cons[tag]["occ1x"], use)),
                                       "occ_max": float(occs[f"{tag}|{use:.2f}"].max()),
                                       "days_above75": int((occs[f"{tag}|{use:.2f}"] > 75).sum()),
                                       "days_above100": int((occs[f"{tag}|{use:.2f}"] > 100).sum())},
                    "auto_trim": {**perf(r_trim), **{k2: v for k2, v in tr.items() if k2 != "trims"},
                                  "trims": tr["trims"][:8]},
                    "trim_curve": (1 + r_trim).cumprod() * C0,
                    "relever_curve": (1 + r_re).cumprod() * C0}

    # ---------- 保证金压力
    stress = {}
    for tag in ["3leg", "4leg", "best"]:
        r0 = pr(tag)
        use = cons[tag]["use"]
        k = use / cons[tag]["occ1x"]
        w1 = r0.min()
        w5 = r0.rolling(5).sum().min()
        w20 = r0.rolling(20).sum().min()
        rows = []
        for nm, shock in [("最差1日", w1), ("最差5日", w5), ("最差20日", w20)]:
            pnl = shock * k
            eq_after = 1 + pnl
            rows.append({"冲击": nm, "资金盈亏%": round(pnl * 100, 2),
                         "冲击后占用%": round(use / eq_after * 100, 1),
                         "超75%": bool(use / eq_after > HARD_CAP),
                         "需减仓%": round(max(0.0, 1 - HARD_CAP * eq_after / use) * 100, 1)})
        hike = []
        for h in (0.0, 0.20, 0.30, 0.50, 1.00):
            occ = use * (1 + h)
            hike.append({"提保证金": f"+{h*100:.0f}%", "静态占用%": round(occ * 100, 1),
                         "超75%": bool(occ > HARD_CAP), "超100%(追保)": bool(occ > 1.0),
                         "需减仓%": round(max(0.0, 1 - HARD_CAP / occ) * 100, 1)})
        joint = []
        for h in (0.30, 0.50):
            for nm, shock in [("最差5日", w5), ("最差20日", w20)]:
                pnl = shock * k
                occ_after = use * (1 + h) / (1 + pnl)
                joint.append({"情形": f"{nm}+提保{h*100:.0f}%", "资金盈亏%": round(pnl * 100, 1),
                              "占用%": round(occ_after * 100, 1),
                              "会追保": bool(occ_after > 1.0)})
        stress[tag] = {"use": use * 100, "lev": k, "worst": rows, "hike": hike, "joint": joint,
                       "occ_max": float(occs[f"{tag}|{use:.2f}"].max())}

    # ---------- 最低资金门槛（整数化）
    ladder = {}
    for tag in ["4leg", "3leg"]:
        W = {"3leg": W3, "4leg": W4}[tag]
        use = cons[tag]["use"]
        ladder[tag] = []
        for Cm in (200, 300, 500, 800, 1000, 2000, 3000, 5000):
            Cw = Cm * 1e4
            u = unit_weights(Cw, W, use, cons[tag]["occ1x"])
            e = u["e"]
            r = sum(legs[f"{k2}|ft"] * e.get(k2, 0) for k2 in e if e.get(k2, 0))
            r = r + max(0.0, 1 - u["occ"]) * CASH_YIELD / 252
            s = perf(r)
            ladder[tag].append({"C万": Cm, "cs手": u["n_cs"], "套利包": u["n_arb"], "卖方组": u["n_sv"],
                                "cs名义×": round(e["cs"], 2), "arb名义×": round(e["arb"], 2),
                                "sv名义×": round(e["sv"], 2), "cta名义×": round(e["cta"], 2),
                                "占用%": round(u["occ"] * 100, 1),
                                "年化%": round(s["cagr"], 2), "波动%": round(s["vol"], 2),
                                "回撤%": round(s["mdd"], 2), "Calmar": round(s["calmar"], 2)})

    out = {"period": [str(legs.index.min().date()), str(legs.index.max().date()), len(legs)],
           "margin": MARGIN, "cash_yield": CASH_YIELD, "target": TARGET, "hard_cap": HARD_CAP,
           "sv_cap": SV_CAP, "cons": cons, "leg_occ": leg_occ, "res": res,
           "dyn": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("curve")} for k, v in dyn.items()},
           "stress": stress, "ladder": ladder, "C0": C0}
    (F3 / "cap_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    pd.DataFrame(curves).to_csv(F3 / "cap_nav.csv", encoding="utf-8-sig")
    pd.DataFrame(occs).to_csv(F3 / "cap_occ.csv", encoding="utf-8-sig")
    pd.DataFrame({"trim_" + k: v["trim_curve"] for k, v in dyn.items()}).to_csv(F3 / "cap_trim_nav.csv", encoding="utf-8-sig")
    pd.DataFrame({"relever_" + k: v["relever_curve"] for k, v in dyn.items()}).to_csv(F3 / "cap_relever_nav.csv", encoding="utf-8-sig")

    # ---------- 打印
    L = [f"区间 {out['period'][0]} → {out['period'][1]}（{out['period'][2]} 日）", ""]
    for tag in ["3leg", "4leg", "best"]:
        c = cons[tag]
        L.append(f"{tag}: 1x 占用 {c['occ1x']*100:.1f}%  合理使用率 {c['use']*100:.1f}% (杠杆 {c['k']:.2f}x, 约束={c['bind']})")
        for use in (0.50, c["use"], 0.70, 0.85):
            r = res[f"{tag}|{use:.2f}"] if f"{tag}|{use:.2f}" in res else None
            if r is None:
                continue
            L.append(f"   U={use*100:4.1f}% k={r['lev']:.2f}x  年化 {r['cagr']:6.2f}%  波动 {r['vol']:5.2f}%  "
                     f"回撤 {r['mdd']:6.2f}%  Calmar {r['calmar']:5.2f}  Sharpe {r['sharpe']:5.2f}")
    L.append("")
    for tag in ["3leg", "4leg", "best"]:
        d = dyn[tag]
        L.append(f"{tag} 动态: 固定名义 占用峰 {d['fixed_notional']['occ_max']:.1f}% "
                 f"超75% {d['fixed_notional']['days_above75']}天 超100% {d['fixed_notional']['days_above100']}天 | "
                 f"月度拉回 年化 {d['monthly_relever']['cagr']:.2f}% 回撤 {d['monthly_relever']['mdd']:.2f}% | "
                 f"自动减仓 触发 {d['auto_trim']['n_trim']}次 年化 {d['auto_trim']['cagr']:.2f}% 回撤 {d['auto_trim']['mdd']:.2f}%")
    L.append("")
    for tag in ["3leg", "4leg"]:
        L.append(f"--- 门槛 {tag} ---")
        for row in ladder[tag]:
            L.append("  " + " ".join(f"{k} {v}" for k, v in row.items()))
    print("\n".join(L))
    (F3 / "cap_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
