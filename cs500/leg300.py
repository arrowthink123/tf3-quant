"""把「沪深300 + dslope5」做成一条可以对冲的 cs 腿（2026-12-06）。

流程
    1. 用 dslope5（预测斜率的 20 日变化）在沪深300 代理池里选股（前 35%、市值配权、缓冲带 0.8）；
    2. 得到「多头篮子」日收益（含换手成本）；
    3. 用 **IF 主力**做 β 中性对冲（过去 80 日 β、手数取整、逐日盯市）→ 得到可进组合的 cs 腿；
    4. 同时给出月度 / 触发（−0.5%）两种调仓版本，以及月度/触发的多头（不对冲）版本。

产出
    cs500/out/cs300_{mode}_daily.csv     date, long, hedge, total, rebal
用法
    python -X utf8 -m cs500.leg300
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cs500.search_signals import load, build_signals  # noqa: E402
from cs500.engine import simulate_scores  # noqa: E402

O5 = BASE / "cs500" / "out"
ANN = 244
N = 1e7
MULT = 300          # IF 合约乘数


def hedge_series(long_r: pd.Series, idx_r: pd.Series, fut: pd.DataFrame) -> pd.Series:
    """β 中性空 IF：每天按「过去 80 日 β × 1e7 名义」定手数，逐日盯市。"""
    beta = pd.Series(1.0, index=long_r.index)
    for i, d in enumerate(long_r.index):
        a, b = long_r.iloc[max(0, i - 80):i], idx_r.reindex(long_r.index[:i]).tail(80)
        j = a.index.intersection(b.index)
        if len(j) > 40:
            cv = np.cov(a.reindex(j).values, b.reindex(j).values)
            if np.isfinite(cv).all() and cv[1, 1] > 0:
                beta[d] = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))
        else:
            beta[d] = np.nan
    beta = beta.ffill().fillna(1.0)
    f = fut["price"].reindex(long_r.index).ffill()
    m = np.round(N * beta / (f * MULT))
    dF = fut["adj_close"].reindex(long_r.index).ffill().diff().fillna(0.0)
    return -(m * MULT * dF) / N


def main() -> None:
    P, px, idxs, U = load("cq300")
    P = build_signals(P, px)
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet",
                         columns=["date", "prod", "price", "adj_close"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    mc["date"] = pd.to_datetime(mc["date"])
    fut = mc[mc["prod"] == "IF"].drop_duplicates("date").set_index("date").sort_index()
    idx_r = idxs.pct_change()

    S = P[["date", "code"]].copy()
    S["signal"] = P["dslope5"]
    S = S.dropna(subset=["signal"])
    out = {}
    for mode, kw in (("M", dict(mode="M")), ("T", dict(mode="T", thr=-0.005))):
        B = simulate_scores(S, px, idxs, U, top=0.35, wmode="mcap", buffer=0.8, **kw)
        long_r = B["r_basket"]
        h = hedge_series(long_r, idx_r, fut)
        D = pd.DataFrame({"long": long_r, "hedge": h.reindex(long_r.index).fillna(0.0),
                          "rebal": B["rebal"]})
        D["total"] = D["long"] + D["hedge"]
        D.to_csv(O5 / f"cs300_{mode}_daily.csv", encoding="utf-8-sig")
        out[mode] = D
        eq = (1 + D["total"]).cumprod()
        lq = (1 + D["long"]).cumprod()
        yrs = len(D) / ANN
        print(f"[{mode}] {D.index.min().date()}~{D.index.max().date()} 调仓 {int(B.attrs['rebalances'])} 次")
        print(f"   多头 {((lq.iloc[-1]) ** (1 / yrs) - 1) * 100:6.2f}%  对冲后 "
              f"{((eq.iloc[-1]) ** (1 / yrs) - 1) * 100:6.2f}%  MDD {(eq / eq.cummax() - 1).min() * 100:6.2f}%")


if __name__ == "__main__":
    main()
