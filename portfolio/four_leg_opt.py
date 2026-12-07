"""四腿最优配比 + 资金使用（2026-12-07）。

四腿（`portfolio/out/legs5_all.parquet`，2022-08-31~2026-11-18，1x）
    sv     期权卖方      cagr 1.79% / vol 1.31%
    arb    期权套利      cagr 0.84% / vol 2.81%
    cs     中证1000增强  cagr 6.41% / vol 8.89%
    trend  商品趋势      cagr 7.81% / vol 10.04%
约束
    Σw ≤ 1（余额按 1.5%/年）；单腿 ≤ 0.45；步长 5%
资金层（与 portfolio/final_portfolio.py 同口径）
    k = min(6%/组合1x波动, 70%/1x占用, 75%/1x占用, 卖方30%上限, 套利65%上限)
产出
    portfolio/out/four_leg/*.csv|json
用法
    .venv\\Scripts\\python.exe -X utf8 portfolio\\four_leg_opt.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
F = OUT / "four_leg"
F.mkdir(parents=True, exist_ok=True)
ANN = 252
LEGS = ["sv", "arb", "cs", "trend"]
MARGIN = {"sv": 0.25, "arb": 0.29, "cs": 1.14, "trend": 0.12}
CN = {"sv": "期权卖方", "arb": "期权套利", "cs": "中证1000增强", "trend": "商品趋势"}
VOLCAP, TARGET, HARD, SVCAP, ARBCAP, CASH = 0.06, 0.70, 0.75, 0.30, 0.65, 0.015
WCAP = 0.45
STEP = 0.05


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    return dict(n=len(r), cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=float(r.mean() / r.std() * np.sqrt(ANN)) if r.std() else np.nan)


def capital(w: dict, vol1: float) -> tuple[float, dict]:
    usage1 = sum(w[k] * MARGIN[k] for k in LEGS)
    caps = {"vol": VOLCAP / vol1, "tgt": TARGET / usage1, "hard": HARD / usage1}
    if w["sv"] > 0:
        caps["sv"] = SVCAP / (w["sv"] * MARGIN["sv"])
    if w["arb"] > 0:
        caps["arb"] = ARBCAP / (w["arb"] * MARGIN["arb"])
    k = min(caps.values())
    bind = min(caps, key=caps.get)
    return k, dict(usage1=usage1 * 100, k=k, bind=bind, usage=k * usage1, caps=caps)


def boot_calmar(r: pd.Series, n: int = 400, block: int = 20, seed: int = 7) -> tuple[float, float, float]:
    a = r.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    nb = len(a) // block
    out = []
    for _ in range(n):
        st = rng.integers(0, len(a) - block + 1, nb)
        ii = np.concatenate([np.arange(s, s + block) for s in st])[:len(a)]
        out.append(perf(pd.Series(a[ii]))["calmar"])
    out = np.array(out)
    return float(np.percentile(out, 5)), float(np.median(out)), float((out > 0).mean() * 100)


def main() -> None:
    global WCAP, LEGS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wcap", type=float, default=WCAP)
    ap.add_argument("--legs", default=",".join(LEGS))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    WCAP = a.wcap
    LEGS = [x.strip() for x in a.legs.split(",") if x.strip()]
    for k in LEGS:
        CN.setdefault(k, {"volL": "买跨式", "spread": "国债价差"}.get(k, k))
        MARGIN.setdefault(k, {"volL": 0.00, "spread": 0.05}.get(k, 0.0))
    global F                      # F 是模块级输出目录；原来在 if 里赋值会把它变成局部变量
    if a.tag:
        F = OUT / f"four_leg_{a.tag}"
    F.mkdir(parents=True, exist_ok=True)
    legs_p = OUT / "legs5_all.parquet"
    if not legs_p.exists():                      # 公开仓库：退回 data/legs/ 的派生快照
        legs_p = BASE / "data" / "legs" / "legs5_all.parquet"
    L = pd.read_parquet(legs_p)[LEGS].dropna()
    say(f"[data] {L.shape[0]} 天  {L.index.min().date()}~{L.index.max().date()}")
    base = {k: perf(L[k]) for k in LEGS}
    for k in LEGS:
        say(f"  {k:6s} {CN[k]:12s} cagr {base[k]['cagr']:5.2f}% vol {base[k]['vol']:5.2f}% "
            f"mdd {base[k]['mdd']:6.2f}% calmar {base[k]['calmar']:.2f}")

    grid = np.round(np.arange(0, WCAP + 1e-9, STEP), 2)
    rows = []
    for wv in itertools.product(grid, repeat=len(LEGS)):
        s = sum(wv)
        if s > 1 + 1e-9 or s < 0.999:          # 只考虑满仓（现金 1.5% 太低，不配）
            continue
        w = dict(zip(LEGS, wv))
        r = sum(w[k] * L[k] for k in LEGS)
        p = perf(r)
        if not np.isfinite(p["calmar"]):
            continue
        k, cap = capital(w, p["vol"] / 100)
        rows.append(dict(**{f"w_{k}": w[k] for k in LEGS},
                         calmar=p["calmar"], cagr=p["cagr"], vol=p["vol"], mdd=p["mdd"],
                         sharpe=p["sharpe"], k=k, usage1=cap["usage1"], usage=cap["usage"] * 100,
                         bind=cap["bind"], cagr_k=p["cagr"] * k, mdd_k=p["mdd"] * k,
                         calmar_k=p["calmar"]))
    S = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    S.to_csv(F / "grid.csv", index=False, encoding="utf-8-sig")
    say(f"[grid] {len(S)} 组可行配比")

    top = S.head(15).copy()
    say("\n[Top15 by 1x Calmar]")
    cols = [f"w_{k}" for k in LEGS] + ["calmar", "cagr", "vol", "mdd", "sharpe", "k", "usage", "cagr_k", "mdd_k", "bind"]
    say(top[cols].round(2).to_string(index=False))

    # 稳定性：Top5 分年 + bootstrap
    say("\n[稳定性：Top5 的 bootstrap Calmar 与分年]")
    stab = []
    for i in range(5):
        w = top.loc[i, [f"w_{k}" for k in LEGS]].to_dict()
        r = sum(w[f"w_{k}"] * L[k] for k in LEGS)
        p5, med, pos = boot_calmar(r)
        yr = (1 + r).groupby(r.index.year).prod() - 1
        stab.append(dict(rank=i + 1, w=tuple(top.loc[i, ["w_sv", "w_arb", "w_cs", "w_trend"]].tolist()),
                         calmar=perf(r)["calmar"], boot_p5=p5, boot_med=med, boot_pos=pos,
                         worst_year=float(yr.min() * 100), pos_years=int((yr > 0).sum()),
                         **{f"y{k}": float(v * 100) for k, v in yr.items()}))
        say(f"  #{i+1} {stab[-1]['w']} 1x Calmar {stab[-1]['calmar']:.2f} "
            f"bootstrap P5 {p5:.2f} 中位 {med:.2f} 正概率 {pos:.0f}% 最差年 {stab[-1]['worst_year']:.2f}% "
            f"正年 {stab[-1]['pos_years']}/{len(yr)}")
    pd.DataFrame(stab).to_csv(F / "stability.csv", index=False, encoding="utf-8-sig")

    # 对照：现行配比 & 之前 profile
    refs = {}
    if set(LEGS) >= {"sv", "arb", "cs", "trend"}:
        refs = {"现行 60/15/10/15（§11.2xx）": dict(sv=0.60, arb=0.15, cs=0.10, trend=0.15),
                "config final_2026_11_trend 45/20/10/25": dict(sv=0.45, arb=0.20, cs=0.10, trend=0.25),
                "等风险（1/vol 归一到 Σ=1）": None}
    cmp = []
    for nm, w in refs.items():
        if w is not None:
            w = dict(w)
            for k in LEGS:
                w.setdefault(k, 0.0)
        else:
            inv = {k: 1 / base[k]["vol"] for k in LEGS}
            tot = sum(inv.values())
            w = {k: v / tot for k, v in inv.items()}
        w = {k: min(w[k], WCAP) for k in LEGS}
        s = sum(w.values())
        w = {k: v / s for k, v in w.items()}
        r = sum(w[k] * L[k] for k in LEGS)
        p = perf(r)
        k, cap = capital(w, p["vol"] / 100)
        cmp.append(dict(name=nm, **{f"w_{k}": round(w[k], 3) for k in LEGS}, **p,
                        k=k, usage=cap["usage"] * 100, bind=cap["bind"], cagr_k=p["cagr"] * k))
    C = pd.DataFrame(cmp)
    C.to_csv(F / "compare.csv", index=False, encoding="utf-8-sig")
    say("\n[对照]")
    say(C.assign(cagr=C.cagr.round(2), vol=C.vol.round(2), mdd=C.mdd.round(2), calmar=C.calmar.round(2),
                 k=C.k.round(2), usage=C.usage.round(1), cagr_k=C.cagr_k.round(2)).to_string(index=False))

    # 最优解分年 + 净值
    i = 0
    w = top.loc[i, [f"w_{k}" for k in LEGS]].to_dict()
    r = sum(w[f"w_{k}"] * L[k] for k in LEGS)
    k, cap = capital({k2: w[f"w_{k2}"] for k2 in LEGS}, perf(r)["vol"] / 100)
    eq = (1 + r * k).cumprod()
    pd.DataFrame({"r1x": r, "r_k": r * k, "eq_k": eq}).to_csv(F / "best_daily.csv", encoding="utf-8-sig")
    (F / "best.json").write_text(json.dumps(dict(
        weights={k2: float(w[f"w_{k2}"]) for k2 in LEGS},
        one_x=perf(r), k=float(k), usage=float(cap["usage"] * 100), bind=cap["bind"],
        caps={kk: float(vv) for kk, vv in cap["caps"].items()},
        at_k=dict(cagr=perf(r)["cagr"] * k, mdd=perf(r)["mdd"] * k,
                  calmar=perf(r)["calmar"]), idx={str(d.date()): float(v) for d, v in eq.items()}
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"\n[best] w={ {k2: round(w[f'w_{k2}'], 2) for k2 in LEGS} } k={k:.2f} 占用 {cap['usage']*100:.1f}% "
        f"绑定 {cap['bind']}；1x 年化 {perf(r)['cagr']:.2f}% / MDD {perf(r)['mdd']:.2f}% / Calmar {perf(r)['calmar']:.2f}"
        f" → k 后年化 {perf(r)['cagr']*k:.2f}% / MDD {perf(r)['mdd']*k:.2f}%")
    say(f"-> {F}")


if __name__ == "__main__":
    main()
