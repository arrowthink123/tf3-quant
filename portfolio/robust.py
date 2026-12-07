"""稳健性测试：权重网格、期货池、期权品种上限、成本、Bootstrap、滚动 Calmar。"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from . import data as D
from . import extend as E

OUT = D.OUT
CAP = 10_000_000.0
SHORT = E.SHORT


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (252 / n) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(ann=float(ann), vol=float(r.std() * np.sqrt(252)),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan,
                total=float(eq.iloc[-1] / CAP - 1))


def sv_cap(cap: float) -> pd.Series:
    d = pickle.load(open(D.QQD / "multi18_results.pkl", "rb"))
    f = pickle.load(open(D.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    daily, caps, W = d["daily"].astype(float), d["caps"], f["W"]
    cols = [c for c in daily.columns if c.split("|")[1].split(" ")[0] in SHORT]
    R = daily.div(caps.reindex(daily.columns), axis=1).fillna(0.0)
    Wa = W.reindex(daily.index, method="ffill").fillna(0.0)
    sub = Wa[cols]
    w = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    # 品种层 20% 上限：按产品聚合后截断，再按比例缩回
    prod = w.T.groupby(lambda c: c.split("|")[0]).sum().T
    prod = prod.div(prod.sum(axis=1), axis=0)
    clipped = prod.clip(upper=cap)
    clipped = clipped.div(clipped.sum(axis=1), axis=0)
    scale = (clipped / prod.replace(0, np.nan)).fillna(0.0)
    w2 = w.copy()
    for c in cols:
        w2[c] = w[c] * scale[c.split("|")[0]].reindex(w.index)
    return (w2 * R[cols]).sum(axis=1) * CAP


def main() -> None:
    d = E.load_all()
    j = pd.concat([d["sv"], d["fut"], d["arb"]], axis=1, sort=True).dropna().loc["2021-09-28":"2026-10-30"]
    j2 = pd.concat([d["sv"], d["fut"], d["arb"]], axis=1, sort=True).dropna().loc["2022-01-04":"2026-10-30"]

    # 1) 权重网格
    grid = []
    for a in np.arange(0.30, 0.61, 0.05):
        for b in np.arange(0.20, 0.51, 0.05):
            c = 1 - a - b
            if c < 0.05 or c > 0.30:
                continue
            p = a * j["sv"] + b * j["fut"] + c * j["arb"]
            q = perf(p)
            grid.append(dict(opt=float(a), fut=float(b), arb=float(c), **q))
    G = pd.DataFrame(grid).sort_values("calmar", ascending=False)
    G.to_csv(OUT / "robust_weight_grid.csv", index=False, encoding="utf-8-sig")

    # 2) 期货池
    fd = pickle.load(open(D.QQD / "fut_results.pkl", "rb"))
    labels = ["41 品种 top25", "64 品种 top25", "64 品种 top40", "64 品种 全部",
              "多因子投票", "投票 vol6"]
    keys = list(fd.keys())
    # 按已知顺序映射：0 41top25, 1 64top25, 2 64top40, 3 64all, 11 多因子投票, 13 投票vol6
    idx = [0, 1, 2, 3, 11, 13]
    rows = []
    for lab, i in zip(labels, idx):
        k = keys[i]
        if not isinstance(fd[k], dict) or "bt" not in fd[k]:
            continue
        f = fd[k]["bt"]["pnl_yuan"]
        jj = pd.concat([j2["sv"], f.rename("fut"), j2["arb"]], axis=1, sort=True).dropna()
        p = 0.50 * jj["sv"] + 0.35 * jj["fut"] + 0.15 * jj["arb"]
        rows.append(dict(期货池=lab, **perf(p)))
    pd.DataFrame(rows).to_csv(OUT / "robust_fut_pools.csv", index=False, encoding="utf-8-sig")

    # 3) 期权卖方品种上限
    rows = []
    for cap in (0.15, 0.20, 0.25, 0.30, 1.00):
        sv = sv_cap(cap)
        jj = pd.concat([sv.rename("sv"), j2["fut"], j2["arb"]], axis=1, sort=True).dropna()
        p = 0.50 * jj["sv"] + 0.35 * jj["fut"] + 0.15 * jj["arb"]
        rows.append(dict(单品种上限=cap, **perf(p)))
    pd.DataFrame(rows).to_csv(OUT / "robust_sv_cap.csv", index=False, encoding="utf-8-sig")

    # 4) 成本压力
    base = 0.50 * j2["sv"] + 0.35 * j2["fut"] + 0.15 * j2["arb"]
    rows = [dict(情景="基准", **perf(base))]
    for ann_drag in (0.002, 0.005, 0.010):
        p = base - ann_drag * CAP / 252
        rows.append(dict(情景=f"额外年化摩擦 {ann_drag*100:.1f}%", **perf(p)))
    # 套利成本 ×2/3
    t = pd.read_csv(D.ROOT / "arb" / "out" / "trades_cr_2020.csv", parse_dates=["entry"])
    for mult in (2, 3):
        add = pd.Series(0.0, index=base.index)
        for r in t.itertuples(index=False):
            if r.entry in add.index:
                add.loc[r.entry] += (mult - 1) * r.cost
        rows.append(dict(情景=f"套利成本 ×{mult}", **perf(base - add)))
    pd.DataFrame(rows).to_csv(OUT / "robust_cost.csv", index=False, encoding="utf-8-sig")

    # 5) Block bootstrap（5 日块，3 年，1000 次）
    rng = np.random.default_rng(11)
    p = base.to_numpy()
    block = 5
    n = 756
    nb = int(np.ceil(n / block))
    stats = []
    for _ in range(1000):
        starts = rng.integers(0, len(p) - block, size=nb)
        draw = np.concatenate([p[s:s + block] for s in starts])[:n]
        x = pd.Series(draw)
        q = perf(x)
        stats.append(q)
    B = pd.DataFrame(stats)
    B.to_csv(OUT / "robust_bootstrap.csv", index=False, encoding="utf-8-sig")

    # 6) 滚动 252 日 Calmar/DD（显式循环，避免 rolling.apply 在 pandas 3 的兼容问题）
    roll = pd.DataFrame(index=base.index)
    for w in (126, 252):
        cals, dds = [], []
        for i in range(w, len(base) + 1):
            q = perf(base.iloc[i - w:i])
            cals.append(q["calmar"])
            dds.append(q["dd"])
        roll[f"calmar_{w}"] = np.nan
        roll[f"dd_{w}"] = np.nan
        roll.iloc[w - 1:, roll.columns.get_loc(f"calmar_{w}")] = cals
        roll.iloc[w - 1:, roll.columns.get_loc(f"dd_{w}")] = dds
    roll.to_csv(OUT / "robust_rolling.csv", encoding="utf-8-sig")

    summary = dict(
        weight_best=G.iloc[0].to_dict(),
        weight_median=G["calmar"].median(),
        weight_p10=G["calmar"].quantile(0.10),
        weight_worst=G.iloc[-1].to_dict(),
        bootstrap_median=B["calmar"].median(), bootstrap_p5=B["calmar"].quantile(0.05),
        bootstrap_p95=B["calmar"].quantile(0.95),
        bootstrap_dd_p5=B["dd"].quantile(0.05), bootstrap_dd_median=B["dd"].median(),
        rolling_calmar_min=float(roll["calmar_252"].min(skipna=True)),
    )
    import json
    (OUT / "robust_summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                        indent=2, default=float), encoding="utf-8")
    print(G.head(8).round(4).to_string(index=False))
    print("bootstrap", {k: round(v, 4) for k, v in summary.items() if isinstance(v, float)})
    print(pd.read_csv(OUT / "robust_fut_pools.csv").round(4).to_string(index=False))
    print(pd.read_csv(OUT / "robust_sv_cap.csv").round(4).to_string(index=False))
    print(pd.read_csv(OUT / "robust_cost.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
