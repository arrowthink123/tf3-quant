"""四腿最低资金方案（不含国债）：卖方 + 趋势 + 套利 + 股指对冲。

两种模式
    A 保底单位：cs 固定 1 手（120 万）、套利固定 1 包（36 万保证金），其余保证金给卖方/趋势
    B 按比例  ：cs 5%、套利 5%、卖方:趋势 = 2.9:1（需资金 ≥2400 万才能让 cs 有 1 手）

用法：python -m portfolio.plan_min4
产出：portfolio/out/plan_min4.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"

CH = ["sv", "fut", "arb", "cs"]
NAME = {"sv": "期权卖方", "fut": "期货趋势", "arb": "期权套利", "cs": "中证1000 对冲"}
MARGIN = {"sv": 0.25, "fut": 0.12, "arb": 0.29, "cs": 1.14}
LEG_ANN = {"sv": 0.0232, "fut": 0.1043, "arb": 0.0081, "cs": 0.0650}
CASH_YIELD = 0.015
CS_UNIT = 120e4          # 1 手 IM 对冲的篮子名义
ARB_UNIT_MARGIN = 36e4   # 套利 1 包保证金（策略卡 11 包 396.7 万 → 单包 36 万）
SV_UNIT_MARGIN = 20e4    # 卖方 1 组保证金（商品期权 10~20 万）


def say(*a):
    print(*a, flush=True)


def stat(legs: pd.DataFrame, e: dict, cash: bool = True) -> dict:
    ex = np.array([e.get(c, 0.0) for c in CH])
    mg = float(sum(MARGIN[c] * e.get(c, 0.0) for c in CH))
    extra = CASH_YIELD / 244 * max(0.0, 1 - mg) if cash else 0.0
    r = pd.Series(legs.values @ ex + extra, index=legs.index)
    nav = (1 + r).cumprod()
    tot = nav.iloc[-1] - 1
    yrs = len(r) / 244
    ann = (1 + tot) ** (1 / yrs) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    cov = legs.cov().values * 244
    pv = float(ex @ cov @ ex)
    risk = {c: float(ex[i] * (cov @ ex)[i] / pv) for i, c in enumerate(CH)} if pv > 0 else {}
    return {"annual": float(ann), "vol": float(r.std() * np.sqrt(244)), "mdd": mdd,
            "calmar": float(ann / abs(mdd)), "sharpe": float(r.mean() / r.std() * np.sqrt(244)),
            "margin": mg, "risk": risk,
            "contrib": {c: float(ex[i] * LEG_ANN[c]) for i, c in enumerate(CH)},
            "exposure": {c: float(ex[i]) for i, c in enumerate(CH)}}


def mode_a(C: float, mass: float = 0.92) -> dict:
    """保底单位：cs 1 手、套利 1 包固定，其余给卖方/趋势。"""
    e = {"cs": CS_UNIT / C, "arb": (ARB_UNIT_MARGIN / MARGIN["arb"]) / C}
    used = MARGIN["cs"] * e["cs"] + MARGIN["arb"] * e["arb"] + SV_UNIT_MARGIN / C
    rest = max(0.0, mass - used)
    k = rest / (MARGIN["sv"] * 2.9 + MARGIN["fut"] * 1.0)
    e["sv"] = SV_UNIT_MARGIN / (MARGIN["sv"] * C) + 2.9 * k
    e["fut"] = 1.0 * k
    return e


def mode_b(C: float, cs_w: float = 0.05, arb_w: float = 0.05, mass: float = 0.92) -> dict:
    e = {"cs": cs_w, "arb": arb_w}
    rest = max(0.0, mass - MARGIN["cs"] * cs_w - MARGIN["arb"] * arb_w)
    k = rest / (MARGIN["sv"] * 2.9 + MARGIN["fut"] * 1.0)
    e["sv"] = 2.9 * k
    e["fut"] = 1.0 * k
    return e


def mode_c(C: float, cs_n: float, arb_margin: float, sv_margin: float, mass: float = 0.92) -> dict:
    """阶梯：cs 手数 / 套利包数 / 卖方组数随资金增长。"""
    e = {"cs": cs_n / C, "arb": (arb_margin / MARGIN["arb"]) / C}
    used = MARGIN["cs"] * e["cs"] + MARGIN["arb"] * e["arb"] + sv_margin / C
    rest = max(0.0, mass - used)
    k = rest / (MARGIN["sv"] * 2.9 + MARGIN["fut"] * 1.0)
    e["sv"] = sv_margin / (MARGIN["sv"] * C) + 2.9 * k
    e["fut"] = 1.0 * k
    return e


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    legs = pd.read_parquet(OUT / "legs4.parquet")[CH]
    res = {"period": {"start": str(legs.index.min().date()), "end": str(legs.index.max().date()),
                      "days": int(len(legs))},
           "legs": {c: stat(legs, {c: 1.0}, cash=False) for c in CH},
           "corr": legs.corr().round(4).to_dict(),
           "units": {"cs_capital": CS_UNIT * 1.14, "arb_margin": ARB_UNIT_MARGIN,
                     "sv_margin": SV_UNIT_MARGIN},
           "mode_a": {}, "mode_b": {}, "mode_c": {}}

    say(f"区间 {res['period']['start']} → {res['period']['end']}（{res['period']['days']} 日）")
    for c in CH:
        s = res["legs"][c]
        say(f"  {NAME[c]:12s} 年化 {s['annual']*100:6.2f}%  波动 {s['vol']*100:5.2f}%  "
            f"回撤 {s['mdd']*100:6.2f}%  Calmar {s['calmar']:5.2f}")

    say("\nA 保底单位模式（cs 1 手 / 套利 1 包固定）")
    for C in (5e6, 1e7, 2e7, 5e7):
        e = mode_a(C)
        s = stat(legs, e)
        res["mode_a"][str(int(C))] = {"e": e, **s}
        say(f"  {C/1e4:5.0f}万: cs {e['cs']*100:4.1f}% 套利 {e['arb']*100:4.1f}% 卖方 {e['sv']:4.2f}× "
            f"趋势 {e['fut']:4.2f}× 占用 {s['margin']*100:3.0f}% | 年化 {s['annual']*100:6.2f}% "
            f"回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:5.2f}")

    say("\nB 按比例模式（cs 5% / 套利 5%）")
    for C in (2.4e7, 5e7, 1e8):
        e = mode_b(C)
        s = stat(legs, e)
        res["mode_b"][str(int(C))] = {"e": e, **s}
        say(f"  {C/1e4:5.0f}万: 卖方 {e['sv']:4.2f}× 趋势 {e['fut']:4.2f}× 占用 {s['margin']*100:3.0f}% | "
            f"年化 {s['annual']*100:6.2f}% 回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:5.2f}")

    say("\nC 阶梯模式（cs 手数 / 套利包数随资金增长）")
    for C, csn, am, sm in [(200e4, 120e4, 36e4, 20e4), (250e4, 120e4, 36e4, 20e4),
                           (300e4, 120e4, 36e4, 20e4), (500e4, 120e4, 36e4, 20e4),
                           (1000e4, 240e4, 59.5e4, 40e4), (2000e4, 480e4, 59.5e4, 60e4),
                           (5000e4, 1200e4, 119e4, 120e4)]:
        e = mode_c(C, csn, am, sm)
        s = stat(legs, e)
        res["mode_c"][str(int(C))] = {"e": e, "cs_contracts": csn / CS_UNIT,
                                      "arb_packages": am / ARB_UNIT_MARGIN, **s}
        say(f"  {C/1e4:5.0f}万: cs {csn/CS_UNIT:2.0f}手 套利 {am/ARB_UNIT_MARGIN:2.0f}包 占用 {s['margin']*100:3.0f}% | "
            f"年化 {s['annual']*100:6.2f}% 回撤 {s['mdd']*100:6.2f}% Calmar {s['calmar']:5.2f}  "
            f"风险 cs {s['risk']['cs']*100:.0f}% fut {s['risk']['fut']*100:.0f}%")

    # 对照：92% 占用下收益最大化（cs/套利清零）
    e_best = {"sv": 2.80, "fut": 1.75, "arb": 0.0, "cs": 0.0}
    res["max_return"] = {"e": e_best, **stat(legs, e_best)}
    say(f"\n收益最大化（cs/套利清零）: 年化 {res['max_return']['annual']*100:.2f}% "
        f"回撤 {res['max_return']['mdd']*100:.2f}% Calmar {res['max_return']['calmar']:.2f}")

    # 含国债版对照（引用 11.58/11.59 的结果）
    res["with_bond"] = {"note": "C 方案 92% 占用（含国债 0.65×）",
                        "annual": 0.2174, "mdd": -0.0892, "calmar": 2.44}

    (OUT / "plan_min4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                        encoding="utf-8")
    say("\n->", OUT / "plan_min4.json")


if __name__ == "__main__":
    main()
