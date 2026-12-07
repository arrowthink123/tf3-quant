"""cs1000/live_portfolio_v4.py —— 把「缓冲带 80% + 2×模型 + 1×rev5」做成可执行组合。

对应 工作进度.md §13 待办：把选股规则接进实盘组合，而不是每次从零重排。

规则
----
1. 合成分数 = 2 × z(TimesFM 预测收益) + 1 × z(5 日反转)；
   z 是截面标准化（同一天里横向比较），所以两者量纲一致；
2. 选前 top 比例（默认 35%）的股票，但**缓冲带**：已持有的股票只要还排在前
   top×(1+buffer) 里就继续持有，不因为排名小幅波动被换掉 → 换手大降；
3. 权重用官方最新权重，在选中的股票内归一化；
4. 用 IM 对冲：合约数 = N × β / (IM 价 × 200)，β 用过去 80 日估；
5. 把结果记进 `cs1000/out/v4_forward/`（前向台账，每月一行）。

用法
----
python -m cs1000.live_portfolio_v4 --date 2026-11-18 --top 0.35 --buffer 0.8 --blend 2,1
python -m cs1000.live_portfolio_v4 --date 2026-11-18 --buffer 0        :: 关闭缓冲带（对照）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cs1000.backtest_official import load, load_official_weight

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
FWD = OUT / "v4_forward"
FWD.mkdir(parents=True, exist_ok=True)


def _z(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if sd > 0 else s * 0


def rev5_score(date: str) -> pd.Series:
    px = pd.read_parquet(OUT / "close_hfq.parquet")
    px.index = pd.to_datetime(px.index)
    dt = pd.Timestamp(date)
    h = px.loc[:dt].tail(6)
    if len(h) < 6:
        return pd.Series(dtype=float)
    r5 = h.iloc[-1] / h.iloc[0] - 1
    return -r5          # 反转：过去 5 日跌得多的，分数高


def prev_holdings(before: str) -> pd.Series:
    """上一期持仓（权重）。优先用 track 里的 pos 文件，其次 live_portfolio_off.csv。"""
    files = sorted(OUT.glob(f"track/*_pos.csv"))
    files = [f for f in files if f.name[:10] < before]
    if files:
        d = pd.read_csv(files[-1], dtype={"code": str})
        if "w" in d.columns:
            return d.set_index("code")["w"]
    p = OUT / "live_portfolio_off.csv"
    if p.exists():
        d = pd.read_csv(p, dtype={"code": str})
        return d.set_index("code")["w"]
    return pd.Series(dtype=float)


def build(date: str, top: float = 0.35, N: float = 1e7, buffer: float = 0.8,
          blend: tuple[float, float] = (2.0, 1.0), mult: int = 200,
          beta_win: int = 80, prev_date: str | None = None) -> dict:
    sc_path = OUT / "scores_off" / f"{date}.parquet"
    if not sc_path.exists():
        sc_path = OUT / "scores" / f"{date}.parquet"
    sc = pd.read_parquet(sc_path).set_index("code")
    w = load_official_weight()
    d = load()
    px, im, idx = d["px"], d["im"], d["idx"]

    sc = sc[sc.index.isin(w.index)].copy()
    rev = rev5_score(date).reindex(sc.index)
    s_model = _z(sc["pred_lr"])
    s_rev = _z(rev.fillna(rev.median()))
    sc["score_blend"] = blend[0] * s_model + blend[1] * s_rev

    n = len(sc)
    k = max(1, int(round(n * top)))
    ranked = sc["score_blend"].sort_values(ascending=False)
    rank_pos = pd.Series(np.arange(1, n + 1), index=ranked.index)

    prev = prev_holdings(prev_date or date)
    prev = prev[prev.index.isin(sc.index)]

    keep_zone = int(round(k * (1 + buffer)))
    kept = [c for c in prev.index if rank_pos.get(c, 10**9) <= keep_zone]
    kept = sorted(kept, key=lambda c: rank_pos[c])[:k]
    fill = [c for c in ranked.index if c not in kept][:max(0, k - len(kept))]
    sel = kept + fill

    wt = w.reindex(sel).dropna()
    if wt.empty:                       # 官方权重缺这些票 → 等权兜底
        wt = pd.Series(1.0, index=sel)
    wt = wt / wt.sum()

    dt = pd.Timestamp(date)
    beta = 1.0
    past = px.loc[:dt, wt.index].tail(beta_win).pct_change().dropna()
    if len(past) > 40:
        rp = (past * wt).sum(axis=1)
        ri = idx["close"].pct_change().reindex(rp.index)
        cv = np.cov(rp.values, ri.values)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))
    if not np.isfinite(beta):
        beta = 1.0
    f0 = float(im.loc[im.index[im.index <= dt].max()])
    m = int(round(N * beta / (f0 * mult)))

    lst = pd.read_parquet(OUT / "astock_list.parquet").set_index("code")
    px_real = lst["price"].reindex(wt.index)
    name = lst["name"].reindex(wt.index)
    shares = np.floor(N * wt / px_real / 100) * 100
    shares = shares.fillna(0).astype(int)
    amt = shares * px_real
    used = float(amt.sum())
    held = pd.DataFrame({"code": wt.index, "name": name.values, "w": wt.values,
                         "price": px_real.values, "shares": shares.values,
                         "amount": amt.values, "score_blend": sc["score_blend"].reindex(wt.index).values,
                         "rank": rank_pos.reindex(wt.index).values})
    held = held[held["shares"] > 0].sort_values("amount", ascending=False)
    held["w_actual"] = held["amount"] / used

    # 换手（单边）：与上期权重比较
    old_w = prev.reindex(held["code"]).fillna(0.0).to_numpy()
    turnover = float(np.abs(held["w_actual"].to_numpy() - old_w).sum() / 2)

    res = {"date": date, "top": top, "buffer": buffer, "blend": blend, "N": N,
           "n_scored": int(n), "n_target": k, "n_kept": len(kept), "n_new": len(fill),
           "turnover_oneway": round(turnover, 4),
           "beta_80d": round(beta, 3), "im_price": f0, "contracts": m,
           "invested": round(used, 0), "cash_pct": round((N - used) / N, 4),
           "top10_weight": round(float(held["w_actual"].head(10).sum()), 4),
           "max_single_weight": round(float(held["w_actual"].max()), 4)}
    held.to_csv(FWD / f"{date}_pos.csv", index=False, encoding="utf-8-sig")
    (FWD / f"{date}_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    # 前向台账
    led = FWD / "ledger.csv"
    row = pd.DataFrame([res])
    if led.exists():
        old = pd.read_csv(led)
        row = pd.concat([old, row], ignore_index=True).drop_duplicates(["date", "buffer", "blend"], keep="last")
    row.to_csv(led, index=False, encoding="utf-8-sig")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-11-18")
    ap.add_argument("--top", type=float, default=0.35)
    ap.add_argument("--N", type=float, default=1e7)
    ap.add_argument("--buffer", type=float, default=0.8)
    ap.add_argument("--blend", default="2,1")
    ap.add_argument("--prev", default=None, help="上期日期（缓冲带用），空=自动找最近一期")
    a = ap.parse_args()
    blend = tuple(float(x) for x in a.blend.split(","))
    if len(blend) == 1:
        blend = (blend[0], 0.0)
    res = build(a.date, a.top, a.N, a.buffer, blend, prev_date=a.prev)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
