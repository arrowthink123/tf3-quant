"""L0 向量化回测：TimesFM 选股 + 中证权重配仓 + IM 对冲。

口径
    多头  每期取 score 前 top 比例，权重 = 复刻指数权重（选中集合内归一化）
    空头  IM 主力（β 中性定手数，滚动 60 日 β，整手取整）
    个股  后复权价（含股息再投）；基准给三套：
          复刻指数（同权重全 1000 只，含股息）→ 纯选股 alpha
          000852（价格指数）、H00852（全收益指数）
    成本  换手 × 单边费率（默认 12bp of 双向成交额）

用法
    python -m cs1000.backtest --top 0.35
    python -m cs1000.backtest --top 0.35 --no-hedge      # 只看多头篮子
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
SC = OUT / "scores"
DB = Path(__file__).resolve().parents[1] / "db" / "tables"


def say(*a):
    print(*a, flush=True)


def load() -> dict:
    d = {"rebal": pd.read_parquet(OUT / "rebal.parquet"),
         "idx": pd.read_parquet(OUT / "index_daily.parquet")}
    d["px"] = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    im = pd.read_parquet(DB / "main_close.parquet")
    d["im"] = im[im["prod"] == "IM"].set_index("date")["price"].sort_index()
    rp = OUT / "replica_ret.parquet"
    d["rep"] = pd.read_parquet(rp)["rep"] if rp.exists() else None
    return d


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(np.corrcoef(pd.Series(a[ok]).rank(), pd.Series(b[ok]).rank())[0, 1])


def run(top=0.35, cost=0.0012, hedge=True, beta_neutral=True, N=1e7, mult=200,
        min_names=50, kind="model", full=False) -> dict:
    d = load()
    rebal, px, idx, im, rep = d["rebal"], d["px"], d["idx"], d["im"], d["rep"]
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    sd = SC if kind == "model" else OUT / f"scores_{kind}"
    model_dates = {p.stem for p in SC.glob("*.parquet")}
    dates = [x for x in dates if (sd / f"{x.date()}.parquet").exists()
             and (kind == "model" or full or x.date().isoformat() in model_dates)]
    if len(dates) < 3:
        raise SystemExit("打分文件不足，先跑 cs1000.signals")

    rows, ics, aux = [], [], []
    prev_w = None
    for i, dt in enumerate(dates):
        if i + 1 < len(dates):
            nxt = dates[i + 1]
        else:
            tgt = (dt + pd.DateOffset(months=1)).normalize()
            cand = px.index[px.index <= tgt]
            nxt = min(cand.max() if len(cand) else px.index.max(), px.index.max())

        uni = rebal[rebal["date"] == dt].set_index("code")["weight"]
        sc = pd.read_parquet(sd / f"{dt.date()}.parquet").set_index("code")
        sc = sc[sc.index.isin(uni.index)]
        if len(sc) < min_names:
            continue
        k = max(min_names, int(round(len(sc) * top)))
        sel = sc.nlargest(k, "score").index

        w = uni.reindex(sel).dropna()
        p0 = px.loc[dt, w.index]
        ok = p0.notna() & (p0 > 0)
        w, p0 = w[ok], p0[ok]
        w = w / w.sum()

        seg = px.loc[dt:nxt, w.index]
        val = (seg.div(p0, axis=1)).mul(w, axis=1).sum(axis=1)
        r_long = val.pct_change().fillna(0.0)

        turn = np.nan if prev_w is None else float(
            np.abs(w.values - prev_w.reindex(w.index).fillna(0.0).values).sum())
        cost_amt = 0.0 if np.isnan(turn) else turn * cost

        # β（用当前权重 + 过去 80 日，不含未来）
        beta = 1.0
        if beta_neutral:
            past = px.loc[:dt, w.index].tail(80).pct_change().dropna()
            if len(past) > 40:
                rp = (past * w).sum(axis=1)
                ri = idx["close"].pct_change().reindex(rp.index)
                cv = np.cov(rp.values, ri.values)
                if cv[1, 1] > 0:
                    beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))

        # 对冲腿（相对 1 单位名义的组合收益）
        m, h_ret = 0, pd.Series(0.0, index=r_long.index)
        if hedge:
            base = im.index[im.index <= dt].max()
            f0 = float(im.loc[base]) if base is not None else np.nan
            m = int(round(N * beta / (f0 * mult))) if f0 > 0 else 0
            fseg = im.reindex(r_long.index).ffill()
            dF = fseg.diff()
            dF.iloc[0] = 0.0                      # 建仓日无盈亏
            h_ret = -m * mult * dF / N

        c_ret = pd.Series(0.0, index=r_long.index)
        if len(c_ret) > 1:
            c_ret.iloc[1] = cost_amt      # 换手成本记在建仓次日，避免与上一期边界日重叠
        else:
            c_ret.iloc[0] = cost_amt
        rows.append(pd.DataFrame({"r_long": r_long, "r_hedge": h_ret, "r_cost": c_ret,
                                  "n_sel": len(w)}))
        aux.append({"date": dt, "turnover": turn, "beta": beta, "contracts": m,
                    "n_sel": len(w)})
        fwd = px.loc[nxt, sc.index] / px.loc[dt, sc.index] - 1
        ics.append({"date": dt, "ic": spearman(sc["score"].values, fwd.values),
                    "fwd_top": float(fwd.nlargest(k).mean()),
                    "fwd_bot": float(fwd.nsmallest(k).mean())})
        prev_w = w

    bt = pd.concat(rows).sort_index()
    bt = bt[~bt.index.duplicated(keep="first")]   # 边界日保留上一期真实收益
    bt["r_tot"] = bt["r_long"] + bt["r_hedge"] - bt["r_cost"]
    auxdf = pd.DataFrame(aux).set_index("date")
    icdf = pd.DataFrame(ics).set_index("date")

    def stat(r: pd.Series, cum=True) -> dict:
        r = r.dropna()
        if len(r) < 20:
            return {}
        nav = (1 + r).cumprod()
        tot = nav.iloc[-1] - 1
        yrs = len(r) / 244
        return {"total": float(tot), "annual": float((1 + tot) ** (1 / yrs) - 1),
                "vol": float(r.std() * np.sqrt(244)),
                "sharpe": float(r.mean() / r.std() * np.sqrt(244)) if r.std() > 0 else np.nan,
                "mdd": float((nav / nav.cummax() - 1).min())}

    bench = idx["close"].pct_change().reindex(bt.index)
    bench_tr = idx["close_tr"].pct_change().reindex(bt.index)
    rep_r = rep.reindex(bt.index) if rep is not None else None

    res = {
        "params": {"score": kind, "top": top, "cost": cost, "hedge": hedge, "beta_neutral": beta_neutral,
                   "N": N, "start": str(dates[0].date()), "end": str(dates[-1].date()),
                   "periods": len(ics)},
        "periods": len(ics),
        "long": stat(bt["r_long"]),
        "hedged": stat(bt["r_tot"]),
        "bench_000852": stat(bench),
        "bench_H00852": stat(bench_tr),
        "replica": stat(rep_r) if rep_r is not None else {},
        "attribution": {
            "long_pnl": float(bt["r_long"].sum()),
            "hedge_pnl": float(bt["r_hedge"].sum()),
            "cost": float(-bt["r_cost"].sum()),
            "alpha_vs_replica": float((bt["r_long"] - rep_r).sum()) if rep_r is not None else np.nan,
            "dividend_in_long": float((rep_r - bench).sum()) if rep_r is not None else np.nan,
        },
        "ic": {"mean": float(icdf["ic"].mean()), "icir": float(
            icdf["ic"].mean() / icdf["ic"].std()) if icdf["ic"].std() > 0 else np.nan,
            "hit": float((icdf["ic"] > 0).mean()),
            "top_minus_bot": float((icdf["fwd_top"] - icdf["fwd_bot"]).mean())},
        "turnover_avg": float(auxdf["turnover"].mean()),
        "beta_avg": float(auxdf["beta"].mean()),
        "contracts_avg": float(auxdf["contracts"].mean()),
        "n_sel_avg": float(auxdf["n_sel"].mean()),
    }
    auxdf.to_parquet(OUT / f"bt_aux_{kind}.parquet")
    bt.to_parquet(OUT / f"bt_daily_{kind}.parquet")
    icdf.to_parquet(OUT / f"bt_ic_{kind}.parquet")
    (OUT / f"bt_metrics_{kind}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def show(res: dict):
    p = res["params"]
    say("=" * 84)
    say(f"[打分源 {p.get('score','model')}]")
    say(f"回测 {p['start']} → {p['end']} 共 {res['periods']} 期 | 选前 {p['top']*100:.0f}% | "
        f"成本 {p['cost']*1e4:.0f}bp×换手 | 对冲={p['hedge']} β中性={p['beta_neutral']}")
    say(f"平均持仓 {res['n_sel_avg']:.0f} 只 | 月换手 {res['turnover_avg']*100:.0f}% | "
        f"平均β {res['beta_avg']:.2f} | 平均空头 {res['contracts_avg']:.0f} 手")
    for k, name in [("hedged", "策略(多空,扣成本)"), ("long", "多头篮子(含股息)"),
                    ("replica", "复刻指数(全1000只)"), ("bench_000852", "官方 000852(价格)"),
                    ("bench_H00852", "官方 H00852(全收益)")]:
        m = res.get(k) or {}
        if not m:
            continue
        say(f"  {name:20s} 累计 {m['total']*100:7.2f}%  年化 {m['annual']*100:6.2f}%  "
            f"波动 {m['vol']*100:5.2f}%  Sharpe {m['sharpe']:5.2f}  最大回撤 {m['mdd']*100:6.2f}%")
    a = res["attribution"]
    say("  收益归因：" + f"选股α {a['alpha_vs_replica']*100:+.2f}%  "
        f"股息 {a['dividend_in_long']*100:+.2f}%  对冲(基差) {a['hedge_pnl']*100:+.2f}%  "
        f"成本 {a['cost']*100:+.2f}%")
    ic = res["ic"]
    say(f"  Rank IC {ic['mean']:+.4f}  ICIR {ic['icir']:+.2f}  胜率 {ic['hit']*100:.0f}%  "
        f"前35% - 后35% 月均 {ic['top_minus_bot']*100:+.2f}%")
    say("=" * 84)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=float, default=0.35)
    ap.add_argument("--cost", type=float, default=0.0012)
    ap.add_argument("--no-hedge", action="store_true")
    ap.add_argument("--no-beta", action="store_true")
    ap.add_argument("--N", type=float, default=1e7)
    ap.add_argument("--full", action="store_true", help="基线用全部调仓期（不限定模型已有期）")
    ap.add_argument("--score", default="model",
                    choices=["model", "rev", "mom", "rand"])
    a = ap.parse_args()
    show(run(top=a.top, cost=a.cost, hedge=not a.no_hedge,
             beta_neutral=not a.no_beta, N=a.N, kind=a.score, full=a.full))
