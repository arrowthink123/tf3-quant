"""官方权重 + TimesFM 排序：**当前可执行组合**（2026-11-18 打分）。

输出
    out/live_portfolio_off.csv     持仓明细（代码/名称/权重/金额/整手股数）
    out/live_portfolio_off.json    对冲手数、β、敞口、现金残差
    out/live_perf_off.json         2026-10-30 → 2026-11-18 的已实现表现（13 个交易日）

2026-11-30 新增（P0-A3）：把回测里唯一有效的两条卖出/排序规则接进实盘生成
    --buffer 0.8   缓冲带：上期持仓只要还在排名前 80% 就不卖（换手 49%→22%，Calmar 0.33→0.72）
    --blend 31     分数融合：3×模型 + 1×rev5（rev5 = 过去 5 日反转）→ 配 --buffer 0.8 时 Calmar 0.78
    状态文件 out/live_state_off.json 记录上期持仓，缓冲带跨期依赖它；首期自动退化为无缓冲。

用法
    python -m cs1000.live_portfolio_official --N 10000000 --top 0.35
    python -m cs1000.live_portfolio_official --N 10000000 --top 0.35 --buffer 0.8 --blend 31
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cs1000.backtest_official import load, load_official_weight

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
DB = Path(__file__).resolve().parents[1] / "db" / "tables"


def say(*a):
    print(*a, flush=True)


def score_path(date: str, blend: str | None) -> Path:
    """打分文件路径。blend=None 走官方/复刻打分；blend='31' 走 3×模型+1×rev5 融合打分。"""
    if blend:
        b = str(blend)
        cands = [OUT / f"scores_c_m{b[0]}_rv5_{b[1:]}", OUT / f"scores_blend{b}"]
        for c in cands:
            if (c / f"{date}.parquet").exists():
                return c / f"{date}.parquet"
        raise SystemExit(f"融合打分不存在：{date}（试过 {[str(c) for c in cands]}）")
    p = OUT / "scores_off" / f"{date}.parquet"
    if p.exists():
        return p
    # 2026-12-07：非调仓日（或当期打分还没算）时，退到「日期 ≤ 目标日的最新一期打分」，
    # 而不是硬要一个不存在的文件 —— 快照/实盘都不会因为差几天而整条腿算不出来。
    for sub in ("scores_off", "scores"):
        d = OUT / sub
        if not d.exists():
            continue
        cand = sorted(x.stem for x in d.glob("*.parquet") if x.stem <= str(date))
        if not cand:
            continue
        if cand[-1] != str(date):
            say(f"[warn] {sub} 无 {date} 打分，退用最近一期 {cand[-1]}（列 {len(cand)} 期）")
        return d / f"{cand[-1]}.parquet"
    return OUT / "scores" / f"{date}.parquet"


def select(sc: pd.DataFrame, w: pd.Series, k: int, rank_key: pd.Series,
           buffer: float | None, state_path: Path) -> tuple[list, dict]:
    """选股：无缓冲 = 直接取前 k 名；有缓冲 = 上期持仓只要还在前 (1-buffer) 分位就留着，缺的用排名补。"""
    info = {"buffer_applied": False, "kept": 0}
    if not buffer:
        return list(rank_key.nlargest(k).index), info
    if not state_path.exists():
        info["note"] = "无上期状态，首期按无缓冲处理"
        return list(rank_key.nlargest(k).index), info
    st = json.loads(state_path.read_text(encoding="utf-8"))
    prev = [c for c in st.get("weights", {}) if c in rank_key.index]
    if not prev:
        return list(rank_key.nlargest(k).index), info
    pct = rank_key.rank(pct=True)
    keep = [c for c in prev if c in pct.index and pct[c] >= 1 - buffer]
    room = k - len(keep)
    add = rank_key.drop(index=[c for c in keep if c in rank_key.index],
                        errors="ignore").nlargest(max(room, 0)).index
    info.update({"buffer_applied": True, "kept": len(keep),
                "prev_n": len(prev), "prev_date": st.get("date")})
    return list(keep) + list(add), info


def build(date: str, top=0.35, N=1e7, mult=200, beta_win=80, save_csv=True,
          buffer: float | None = None, blend: str | None = None,
          state: str = "live_state_off.json", save_state=True) -> dict:
    sc_path = score_path(date, blend)
    w = load_official_weight()
    d = load()
    px, im, idx = d["px"], d["im"], d["idx"]

    sc = pd.read_parquet(sc_path).set_index("code")
    sc = sc[sc.index.isin(w.index)]
    k = int(round(len(sc) * top))
    state_path = OUT / state
    sel, sinfo = select(sc, w, k, sc["score"], buffer, state_path)
    wt = w.reindex(sel).dropna()
    wt = wt / wt.sum()

    dt = pd.Timestamp(date)
    beta = 1.0
    past = px.loc[:dt, wt.index].tail(beta_win).pct_change().dropna()
    if len(past) > 40:
        rp = (past * wt).sum(axis=1)
        ri = idx["close"].pct_change().reindex(rp.index)
        cv = np.cov(rp.values, ri.values)
        beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))
    if not np.isfinite(beta):
        beta = 1.0

    f0 = float(im.loc[im.index[im.index <= dt].max()])
    m = int(round(N * beta / (f0 * mult)))

    # 整手落到 100 股
    lst = pd.read_parquet(OUT / "astock_list.parquet").set_index("code")
    px_real = lst["price"].reindex(wt.index)
    name = lst["name"].reindex(wt.index)
    shares = np.floor(N * wt / px_real / 100) * 100
    shares = shares.fillna(0).astype(int)
    amt = shares * px_real
    used = float(amt.sum())

    held = pd.DataFrame({"code": wt.index, "name": name.values, "w": wt.values,
                         "price": px_real.values, "shares": shares.values,
                         "amount": amt.values})
    held = held[held["shares"] > 0].sort_values("amount", ascending=False)
    held["w_actual"] = held["amount"] / used
    if save_csv:
        held.to_csv(OUT / "live_portfolio_off.csv", index=False, encoding="utf-8-sig")

    hedge_notional = m * f0 * mult
    res = {"date": date, "top": top, "N": N, "n_hold": int(len(held)),
           "buffer": buffer, "blend": blend, "score_src": sc_path.parent.name,
           "select_info": sinfo,
           "beta_80d": beta, "im_price": f0,
           "contracts": m, "hedge_notional": hedge_notional,
           "hedge_ratio": hedge_notional / used if used else None,
           "invested": used, "cash": N - used, "cash_pct": (N - used) / N,
           "top10_weight": float(held["w_actual"].head(10).sum()),
           "max_single_weight": float(held["w_actual"].max()),
           "hhi": float((held["w_actual"] ** 2).sum()),
           "n_official_scored": int(len(sc)), "table": held.to_dict("records")}
    (OUT / f"live_portfolio_off_{int(round(N/1e4))}w.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if save_state:
        state_path.write_text(json.dumps({
            "date": date, "buffer": buffer, "blend": blend,
            "weights": {str(c): float(v) for c, v in wt.items()}},
            indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def realized(d0="2026-10-30", d1="2026-11-18", top=0.35, N=1e7) -> dict:
    """上一期（10-30）组合到 11-18 的已实现业绩：多头 vs 指数 vs 对冲腿。"""
    d = load()
    px, im, idx = d["px"], d["im"], d["idx"]
    w = load_official_weight()
    sc_path = OUT / "scores_off" / f"{d0}.parquet"
    if not sc_path.exists():
        sc_path = OUT / "scores" / f"{d0}.parquet"
    sc = pd.read_parquet(sc_path).set_index("code")
    sc = sc[sc.index.isin(w.index)]
    k = int(round(len(sc) * top))
    sel = sc.nlargest(k, "score").index
    wt = w.reindex(sel).dropna()
    wt = wt / wt.sum()

    t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
    p0 = px.loc[t0, wt.index]
    ok = p0.notna()
    wt, p0 = wt[ok], p0[ok]
    wt = wt / wt.sum()
    p1 = px.loc[t1, wt.index]
    r_long = float(((p1 / p0 - 1) * wt).sum())

    past = px.loc[:t0, wt.index].tail(80).pct_change().dropna()
    rp = (past * wt).sum(axis=1)
    ri = idx["close"].pct_change().reindex(rp.index)
    cv = np.cov(rp.values, ri.values)
    beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))
    if not np.isfinite(beta):
        beta = 1.0
    f0 = float(im.loc[im.index[im.index <= t0].max()])
    f1 = float(im.loc[im.index[im.index <= t1].max()])
    m = int(round(N * beta / (f0 * 200)))
    r_hedge = -m * 200 * (f1 - f0) / N

    ti = idx.index[idx.index <= t1].max()
    bench = float(idx["close"].loc[ti] / idx["close"].loc[t0] - 1)
    bench_tr = float(idx["close_tr"].loc[ti] / idx["close_tr"].loc[t0] - 1)
    res = {"from": d0, "to": d1, "trading_days": int(((px.index > t0) & (px.index <= t1)).sum()),
           "r_long": r_long, "r_hedge": r_hedge, "r_net": r_long + r_hedge,
           "beta": beta, "contracts": m,
           "idx_date": str(pd.Timestamp(ti).date()), "im_change": (f1 / f0 - 1), "idx_000852": bench, "idx_H00852": bench_tr,
           "alpha_vs_idx": r_long - bench}
    (OUT / "live_perf_off.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-11-18")
    ap.add_argument("--top", type=float, default=0.35)
    ap.add_argument("--N", type=float, default=1e7)
    ap.add_argument("--realized", action="store_true")
    ap.add_argument("--buffer", type=float, default=None,
                    help="缓冲带：上期持仓在前 1-buffer 分位内就不卖（0.7/0.8）")
    ap.add_argument("--blend", default=None,
                    help="分数融合代码：31=3×模型+1×rev5、21=2×模型+1×rev5（配 --buffer 用）")
    ap.add_argument("--state", default="live_state_off.json", help="上期持仓状态文件")
    a = ap.parse_args()
    if a.realized:
        say(json.dumps(realized(top=a.top, N=a.N), indent=1, ensure_ascii=False))
    else:
        r = build(a.date, top=a.top, N=a.N, buffer=a.buffer, blend=a.blend,
                  state=a.state)
        say(json.dumps(r, indent=1, ensure_ascii=False))
        h = pd.read_csv(OUT / "live_portfolio_off.csv")
        say("\n前 15 大持仓：")
        say(h.head(15).to_string(index=False))
