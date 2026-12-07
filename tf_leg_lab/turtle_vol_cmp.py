"""三个波动源（零样本 / 上次微调 rvD / 本次微调 rv15x）在「海龟 CTA」上的对比（2026-12-07）。

两层比较
    ① 预测质量层（可比样本多、结论稳）：共同周频日 × 共同品种上，
       预测的「未来 5 日波动」vs 实际，比 MAE(log) / IC(level) / IC(change)。
    ② 回测层（窗口短、只作参考）：tf_leg_lab/turtle_tf15.py 的 5 个版本，
       共同窗口 2026-09-19~11-18，同品种、同规则、同成本。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np
import pandas as pd

OUT = BASE / "tf_leg_lab" / "out"
P15 = OUT / "rv15_s" / "fc_panel15.csv"


def say(*a):
    print(*a, flush=True)


def daily_vol_panel(d: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    """rv15x 的每-bar 波动 → 日波动（用 (日 RV20 / rv15_now) 中位数换算）。"""
    d = d.copy()
    d["prod"] = d["prod"].astype(str).str.upper()
    lp = np.log(C.where(C > 0)).diff()
    rvD = lp.rolling(20).std()
    ks = {}
    for p, g in d.groupby("prod"):
        if p not in rvD.columns:
            continue
        m = rvD[p].reindex(pd.DatetimeIndex(g["date"].values)).to_numpy()
        r = m / g["rv15_now"].to_numpy()
        r = r[np.isfinite(r) & (r > 0)]
        if len(r) >= 5:
            ks[p] = float(np.median(r))
    d["k"] = d["prod"].map(ks)
    d = d.dropna(subset=["k"])
    d["hat"] = d["rv15_hat"] * d["k"]
    d["now"] = d["rv15_now"] * d["k"]
    return d[["date", "prod", "hat", "now"]]


def main() -> None:
    C = pd.read_parquet(BASE / "db/tables/main_vendor.parquet",
                        columns=["date", "prod", "close"])
    C["date"] = pd.to_datetime(C["date"])
    C["prod"] = C["prod"].astype(str).str.upper()
    C = C[C["close"] > 0].pivot_table(index="date", columns="prod", values="close", aggfunc="last")
    lp = np.log(C).diff()
    fwd5 = lp.rolling(5).std().shift(-5)

    p15 = daily_vol_panel(pd.read_csv(P15, parse_dates=["date"]), C)
    fc = pd.read_parquet(OUT / "fc_panel.parquet")

    rows = []
    for src in ("base", "ft"):
        v = fc[fc["model"] == src].pivot_table(index="date", columns="prod", values="rv_hat20") / np.sqrt(252)
        n = fc[fc["model"] == src].pivot_table(index="date", columns="prod", values="rv_now") / np.sqrt(252)
        rows.append((src, v, n))
    rows.append(("rv15x", p15.pivot_table(index="date", columns="prod", values="hat"),
                 p15.pivot_table(index="date", columns="prod", values="now")))

    W0, W1 = pd.Timestamp("2026-09-19"), pd.Timestamp("2026-11-18")
    prods = sorted(set(p15["prod"]))
    res = {}
    for nm, v, n in rows:
        v = v.loc[W0:W1] if len(v) else v
        n = n.loc[W0:W1] if len(n) else n
        dates = sorted(set(v.index))
        vv, nn, yy = [], [], []

        for d in dates:
            for p in prods:
                if p not in C.columns:
                    continue
                x = v.at[d, p] if d in v.index and p in v.columns else np.nan
                z = n.at[d, p] if d in n.index and p in n.columns else np.nan
                y = fwd5.at[d, p] if d in fwd5.index and p in fwd5.columns else np.nan
                if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
                    vv.append(x); nn.append(z); yy.append(y)
        vv, nn, yy = np.array(vv), np.array(nn), np.array(yy)
        lv, ly, ln = np.log(vv), np.log(yy), np.log(nn)
        res[nm] = dict(n=len(vv),
                       mae_log=float(np.abs(lv - ly).mean()),
                       bias=float(np.mean(lv - ly)),
                       ic_level=float(np.corrcoef(lv, ly)[0, 1]),
                       ic_change=float(np.corrcoef(lv - ln, ly - ln)[0, 1]),
                       ratio=float(np.median(vv / yy)))
        say(f"{nm:8s} n={len(vv):5d} MAE(log)={res[nm]['mae_log']:.4f} bias={res[nm]['bias']:+.3f} "
            f"IC(lv)={res[nm]['ic_level']:+.3f} IC(ch)={res[nm]['ic_change']:+.3f} 预测/实际={res[nm]['ratio']:.2f}")

    # 全样本（不限共同日）的 rv15x，做稳健性对照
    (OUT / "rv15_s" / "vol_src_cmp.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"-> {OUT/'rv15_s'/'vol_src_cmp.json'}")


if __name__ == "__main__":
    main()
