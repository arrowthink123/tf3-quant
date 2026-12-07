"""算出各配比在「波动 6% + 占用 70%」双约束下的当期 k，供写入 portfolio/config.yaml。

口径与 tf_leg_lab/ft4long.py 一致：MARGIN sv .25 / arb .29 / trend .12 / cs 1.14，
CASH 1.5%，卖方 30% / 套利 65% / 总占用 70% / 硬顶 75% / 波动红线 6%。
样本：portfolio/out/legs5_all.parquet（2022-08-31 ~ 2026-11-18，真账本，趋势腿已修正）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ANN = 252
MARGIN = {"sv": 0.25, "arb": 0.29, "trend": 0.12, "cs": 1.14, "volL": 0.0}
CASH = 0.015
TARGET, HARD = 0.70, 0.75
SV_CAP, ARB_CAP, VOL_CAP = 0.30, 0.65, 0.06

PROFILES = {
    "revalidated_2026_11": {"sv": 0.55, "trend": 0.05, "arb": 0.30, "cs": 0.10},
    "final_2026_11_trend": {"sv": 0.45, "arb": 0.20, "cs": 0.10, "trend": 0.25},
    "final_2026_12_A": {"sv": 0.30, "arb": 0.10, "cs": 0.10, "trend": 0.45, "volL": 0.05},
    "rec_2026_12_05(60/15/10/15)": {"sv": 0.60, "arb": 0.15, "cs": 0.10, "trend": 0.15},
}


def main() -> None:
    L = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    out = {}
    for nm, w in PROFILES.items():
        r = sum(L[k] * v for k, v in w.items())
        vol = float(r.std() * np.sqrt(ANN))
        occ1x = float(sum(w[k] * MARGIN.get(k, 0.0) for k in w))
        k_vol = VOL_CAP / vol
        k_occ = TARGET / occ1x
        k_sv = SV_CAP / (w.get("sv", 0) * MARGIN["sv"]) if w.get("sv", 0) > 0 else np.inf
        k_arb = ARB_CAP / (w.get("arb", 0) * MARGIN["arb"]) if w.get("arb", 0) > 0 else np.inf
        k_hard = HARD / occ1x
        k = min(k_vol, k_occ, k_sv, k_arb, k_hard)
        binding = {k_vol: "波动 6%", k_occ: "占用 70%", k_sv: "卖方 30%",
                   k_arb: "套利 65%", k_hard: "占用硬顶 75%"}[k]
        eq = (1 + r * k + (1 - min(k * occ1x, 1.0)) * CASH / ANN).cumprod()
        out[nm] = dict(weights=w, vol_1x=round(vol * 100, 3), occ_1x=round(occ1x * 100, 2),
                       k=round(k, 3), binding=binding,
                       lev_usage=round(k * occ1x * 100, 1),
                       cagr=round(float(eq.iloc[-1] ** (ANN / len(r)) - 1) * 100, 3))
        print(f"{nm:32s} 1x波动 {vol * 100:5.2f}%  1x占用 {occ1x * 100:5.1f}%  "
              f"k={k:4.2f}  受限={binding:10s} 占用 {k * occ1x * 100:5.1f}%  "
              f"年化 {out[nm]['cagr']:5.2f}%")
    (BASE / "tf_leg_lab" / "out" / "k_now.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("\n-> tf_leg_lab/out/k_now.json")


if __name__ == "__main__":
    main()
