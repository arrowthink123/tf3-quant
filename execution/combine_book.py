"""合并账本：套利 + 卖方波动，固定 85/15（×1.15），输出组合净值/保证金/目标权重。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

CAP = 10_000_000.0
OUT = C.OUT / "combined"
OUT.mkdir(parents=True, exist_ok=True)

W_ARB, W_SV, SCALE = 0.85, 0.15, 1.15


def perf(x: pd.Series) -> dict:
    eq = CAP + x.cumsum()
    r = x / eq.shift(1).fillna(CAP)
    n = len(x)
    ann = (eq.iloc[-1] / CAP) ** (252 / n) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(days=int(n), total=float(eq.iloc[-1] / CAP - 1), ann=float(ann),
                vol=float(r.std() * np.sqrt(252)),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)),
                dd=float(dd), calmar=float(ann / abs(dd)) if dd < 0 else np.nan)


def main() -> None:
    arb = pd.read_parquet(C.ROOT / "arb" / "out" / "daily_cr.parquet")
    sv = pd.read_csv(C.ROOT / "execution" / "out" / "paper_c1" / "equity_daily.csv",
                     parse_dates=["date"]).set_index("date")
    j = pd.concat([
        arb[["pnl", "margin"]].rename(columns={"pnl": "arb", "margin": "arb_m"}),
        sv[["pnl", "margin"]].rename(columns={"pnl": "sv", "margin": "sv_m"}),
    ], axis=1).dropna()
    pnl = SCALE * (W_ARB * j["arb"] + W_SV * j["sv"])
    margin = SCALE * (W_ARB * j["arb_m"] + W_SV * j["sv_m"])
    d = pd.DataFrame({"pnl": pnl, "margin": margin})
    d["equity"] = CAP + d["pnl"].cumsum()
    d["daily_ret"] = d["pnl"] / d["equity"].shift(1).fillna(CAP)
    d["margin_usage"] = d["margin"] / d["equity"]
    d.index.name = "date"
    d.to_csv(OUT / "daily.csv", encoding="utf-8-sig")

    p = perf(pnl)
    summary = dict(weights={"arb": W_ARB, "sv": W_SV}, scale=SCALE, perf=p,
                   margin_max=float(margin.max() / CAP),
                   margin_avg=float(margin.mean() / CAP),
                   corr=float(j["arb"].corr(j["sv"])))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                 default=float), encoding="utf-8")
    (OUT / "targets.json").write_text(json.dumps({
        "capital": CAP, "weights": {"arb": W_ARB, "sv": W_SV}, "scale": SCALE,
        "note": "套利=strict conversion/reversal，卖波动=execution/out/paper_c1；保证金峰值约 60%",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
