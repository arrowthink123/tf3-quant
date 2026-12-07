"""L0 回测（官方权重版）：TimesFM 选股 + **官方中证1000权重配仓** + IM 对冲。

与 backtest.py 的唯一区别：**配仓权重可插拔**
    w=official     官方 closeweight（doc/1000.xls，2026-10-30 一期）
    w=official_fb  官权重为主，官方没收录的（时点宇宙内）用复刻流通市值权重补
    w=replica      复刻流通市值权重（= backtest.py 原口径，作为对照）
    w=equal        等权

宇宙（universe）同样可插拔
    uni=pit        时点复刻成分（每月重算，零前视）→ 权重来自 official/replica
    uni=official   官方 2026-10-30 的 1000 只静态名单 → **有未来信息**（幸存者偏差）
                   随机基线可量化这部分偏差，不要单独看绝对收益

其余口径与 backtest.py 完全一致（β 中性、整手取整、12bp 换手成本、后复权价）。

用法
    python -m cs1000.backtest_official --score model --w official_fb --uni pit
    python -m cs1000.backtest_official --suite            # 跑完整对照矩阵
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
DOC = Path(__file__).resolve().parents[1] / "doc"


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 权重文件
def load_official_weight(xls: Path = DOC / "1000.xls") -> pd.Series:
    """读官方权重 xls（最后一列 = 权重 %），返回 code -> w（已归一到 1）。

    .xls 需要 xlrd；venv 里可能没有 → 退到 out/weight_official.parquet
    （由系统 Python 从 doc/1000.xls 一次性解析缓存）。
    """
    cache = OUT / "weight_official.parquet"
    w = None
    if xls.exists():
        for eng in (None, "xlrd", "calamine"):
            try:
                raw = pd.read_excel(xls, header=None, dtype={4: str},
                                    **({"engine": eng} if eng else {}))
                break
            except Exception:                              # noqa: BLE001
                raw = None
        if raw is None and cache.exists():
            t = pd.read_parquet(cache)
            return (t.set_index("code")["w"].astype(float) /
                    t.set_index("code")["w"].astype(float).sum())
        if raw is None:
            raw = pd.read_parquet(OUT / "weight_latest.parquet")
            raw = raw.rename(columns={"w": "weight"})
        # 表头行：找含 “weight” 的行；没有就当作标准 closeweight 格式（第 1 行表头）
        hdr = 0
        for i in range(min(6, len(raw))):
            row = " ".join(str(x) for x in raw.iloc[i].tolist())
            if "weight" in row.lower() or "权重" in row:
                hdr = i
                break
        df = raw.iloc[hdr + 1:].copy()
        cols = raw.iloc[hdr].astype(str).tolist()
        code_col = next(i for i, c in enumerate(cols) if "Constituent Code" in c)
        w_col = next(i for i, c in enumerate(cols) if "weight" in c.lower())
        df = df[df[code_col].astype(str).str.fullmatch(r"\d{6}")]
        w = pd.Series(df[w_col].astype(float).values,
                      index=df[code_col].astype(str).str.zfill(6).values)
    if w is None:                       # 退路：用流水线里已解析好的那份
        t = pd.read_parquet(OUT / "weight_latest.parquet")
        w = t.set_index("code")["w"].astype(float)
    w = w[~w.index.duplicated()]
    return w / w.sum()


def load() -> dict:
    d = {"rebal": pd.read_parquet(OUT / "rebal.parquet"),
         "idx": pd.read_parquet(OUT / "index_daily.parquet"),
         "woff": load_official_weight()}
    d["px"] = pd.read_parquet(OUT / "close_hfq.parquet").ffill()
    im = pd.read_parquet(DB / "main_close.parquet")
    d["im"] = im[im["prod"] == "IM"].set_index("date")["price"].sort_index()
    rp = OUT / "replica_ret.parquet"
    d["rep"] = pd.read_parquet(rp)["rep"] if rp.exists() else None
    d["offuni"] = set(d["woff"].index)
    return d


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(np.corrcoef(pd.Series(a[ok]).rank(), pd.Series(b[ok]).rank())[0, 1])


def stat(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    nav = (1 + r).cumprod()
    tot = nav.iloc[-1] - 1
    yrs = len(r) / 244
    return {"total": float(tot), "annual": float((1 + tot) ** (1 / yrs) - 1),
            "vol": float(r.std() * np.sqrt(244)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)) if r.std() > 0 else np.nan,
            "mdd": float((nav / nav.cummax() - 1).min()),
            "calmar": float((1 + tot) ** (1 / yrs) - 1) /
                      max(1e-9, abs(float((nav / nav.cummax() - 1).min())))}


# ------------------------------------------------------------------ 主回测
def run(score="model", w="official_fb", uni="pit", top=0.35, cost=0.0012,
        hedge=True, beta_neutral=True, N=1e7, mult=200, min_names=50,
        d=None, tag=None, save=True) -> dict:
    d = d or load()
    rebal, px, idx, im, rep, woff = (d["rebal"], d["px"], d["idx"], d["im"],
                                     d["rep"], d["woff"])
    sd = SC if score == "model" else OUT / f"scores_{score}"

    if uni == "pit":
        dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
        dates = [x for x in dates if (sd / f"{x.date()}.parquet").exists()]
    else:                                   # 官方静态名单：用同样的调仓日
        dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
        dates = [x for x in dates if (sd / f"{x.date()}.parquet").exists()]
    if len(dates) < 3:
        raise SystemExit("打分文件不足")

    rows, ics, aux = [], [], []
    prev_w = None
    for i, dt in enumerate(dates):
        if i + 1 < len(dates):
            nxt = dates[i + 1]
        else:
            tgt = (dt + pd.DateOffset(months=1)).normalize()
            cand = px.index[px.index <= tgt]
            nxt = min(cand.max() if len(cand) else px.index.max(), px.index.max())

        if uni == "pit":
            u = rebal[rebal["date"] == dt].set_index("code")["weight"]
            uni_codes = u.index
        else:
            u = woff
            uni_codes = woff.index

        sc = pd.read_parquet(sd / f"{dt.date()}.parquet").set_index("code")
        sc = sc[sc.index.isin(uni_codes)]
        if len(sc) < min_names:
            continue
        k = max(min_names, int(round(len(sc) * top)))
        sel = sc.nlargest(k, "score").index

        # ---- 权重 ----
        if w == "official":
            wt = woff.reindex(sel).dropna()
        elif w == "official_fb":
            wt = woff.reindex(sel)
            miss = wt.isna()
            if uni == "pit":
                wt[miss] = u.reindex(wt.index[miss]).fillna(0.0)
            else:
                wt[miss] = 0.0
            wt = wt[wt > 0]
        elif w == "replica":
            wt = (u.reindex(sel).fillna(0.0) if uni == "pit" else woff.reindex(sel)).dropna()
            wt = wt[wt > 0]
        elif w == "equal":
            wt = pd.Series(1.0, index=sel)
        else:
            raise SystemExit(f"未知权重方案 {w}")
        if len(wt) < min_names:
            continue

        p0 = px.loc[dt, wt.index]
        ok = p0.notna() & (p0 > 0)
        wt, p0 = wt[ok], p0[ok]
        if len(wt) < min_names:
            continue
        wt = wt / wt.sum()

        seg = px.loc[dt:nxt, wt.index]
        val = (seg.div(p0, axis=1)).mul(wt, axis=1).sum(axis=1)
        r_long = val.pct_change().fillna(0.0)

        turn = np.nan if prev_w is None else float(
            np.abs(wt.values - prev_w.reindex(wt.index).fillna(0.0).values).sum())
        cost_amt = 0.0 if np.isnan(turn) else turn * cost

        beta = 1.0
        if beta_neutral:
            past = px.loc[:dt, wt.index].tail(80).pct_change().dropna()
            if len(past) > 40:
                rp = (past * wt).sum(axis=1)
                ri = idx["close"].pct_change().reindex(rp.index)
                cv = np.cov(rp.values, ri.values)
                if cv[1, 1] > 0:
                    beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))

        m, h_ret = 0, pd.Series(0.0, index=r_long.index)
        if hedge:
            base = im.index[im.index <= dt].max()
            f0 = float(im.loc[base]) if base is not None else np.nan
            m = int(round(N * beta / (f0 * mult))) if f0 > 0 else 0
            fseg = im.reindex(r_long.index).ffill()
            dF = fseg.diff()
            dF.iloc[0] = 0.0
            h_ret = -m * mult * dF / N

        c_ret = pd.Series(0.0, index=r_long.index)
        c_ret.iloc[1 if len(c_ret) > 1 else 0] = cost_amt

        rows.append(pd.DataFrame({"r_long": r_long, "r_hedge": h_ret,
                                  "r_cost": c_ret, "n_sel": len(wt)}))
        aux.append({"date": dt, "turnover": turn, "beta": beta, "contracts": m,
                    "n_sel": len(wt), "w_top": float(wt.max()),
                    "w_hhi": float((wt ** 2).sum())})
        fwd = px.loc[nxt, sc.index] / px.loc[dt, sc.index] - 1
        # 注意：top/bottom 必须按**分数**取，不能按未来收益取（2026-11-21 修正：
        # 旧写法 fwd.nlargest(k) 是"未来涨最多的 k 只"，会把 top-bottom 夸大成理论最大价差）
        sel_idx = sc.nlargest(k, "score").index
        bot_idx = sc.nsmallest(k, "score").index
        ics.append({"date": dt, "ic": spearman(sc["score"].values, fwd.values),
                    "fwd_top": float(fwd.reindex(sel_idx).mean()),
                    "fwd_bot": float(fwd.reindex(bot_idx).mean())})
        prev_w = wt

    bt = pd.concat(rows).sort_index()
    bt = bt[~bt.index.duplicated(keep="first")]
    bt["r_tot"] = bt["r_long"] + bt["r_hedge"] - bt["r_cost"]
    auxdf = pd.DataFrame(aux).set_index("date")
    icdf = pd.DataFrame(ics).set_index("date")

    bench = idx["close"].pct_change().reindex(bt.index)
    bench_tr = idx["close_tr"].pct_change().reindex(bt.index)
    rep_r = rep.reindex(bt.index) if rep is not None else None

    res = {
        "params": {"score": score, "w": w, "uni": uni, "top": top, "cost": cost,
                   "hedge": hedge, "beta_neutral": beta_neutral, "N": N,
                   "start": str(dates[0].date()), "end": str(dates[-1].date()),
                   "n_official_codes": int(len(woff)),
                   "n_pit_cover_official": None},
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
        "w_top_avg": float(auxdf["w_top"].mean()),
        "w_hhi_avg": float(auxdf["w_hhi"].mean()),
        "yearly": {}, "hedge_ratio_avg": None,
    }
    # 分年 + 期末净值
    yr = bt["r_tot"].groupby(bt.index.year).apply(lambda r: float((1 + r).prod() - 1))
    res["yearly"] = {str(k): float(v) for k, v in yr.items()}
    res["yearly_long"] = {str(k): float(v) for k, v in
                          bt["r_long"].groupby(bt.index.year).apply(
                              lambda r: float((1 + r).prod() - 1)).items()}
    res["yearly_bench_tr"] = {str(k): float(v) for k, v in
                              bench_tr.groupby(bench_tr.index.year).apply(
                                  lambda r: float((1 + r).prod() - 1)).items()}
    res["nav_end"] = float((1 + bt["r_tot"]).prod())

    if save and tag:
        t = tag
        bt.to_parquet(OUT / f"bt_daily_{t}.parquet")
        icdf.to_parquet(OUT / f"bt_ic_{t}.parquet")
        auxdf.to_parquet(OUT / f"bt_aux_{t}.parquet")
        (OUT / f"bt_metrics_{t}.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def show(res: dict):
    p = res["params"]
    say("=" * 92)
    say(f"[{p['score']} | 权重={p['w']} | 宇宙={p['uni']} ] {p['start']} → {p['end']} "
        f"{res['periods']} 期 | top {p['top']*100:.0f}% | 成本 {p['cost']*1e4:.0f}bp | "
        f"对冲={p['hedge']} | N={p['N']/1e4:.0f}万")
    say(f"平均持仓 {res['n_sel_avg']:.0f} 只 | 月换手 {res['turnover_avg']*100:.0f}% | "
        f"平均β {res['beta_avg']:.2f} | 平均空头 {res['contracts_avg']:.0f} 手 | "
        f"最大单票权重 {res['w_top_avg']*100:.2f}% | HHI {res['w_hhi_avg']:.4f}")
    for k, name in [("hedged", "策略(多空,扣成本)"), ("long", "多头篮子(含股息)"),
                    ("replica", "复刻指数(全1000只)"), ("bench_000852", "官方000852(价格)"),
                    ("bench_H00852", "官方H00852(全收益)")]:
        m = res.get(k) or {}
        if not m:
            continue
        say(f"  {name:22s} 累计 {m['total']*100:7.2f}%  年化 {m['annual']*100:6.2f}%  "
            f"波动 {m['vol']*100:5.2f}%  Sharpe {m['sharpe']:5.2f}  最大回撤 {m['mdd']*100:6.2f}%")
    a = res["attribution"]
    say(f"  归因：选股α {a['alpha_vs_replica']*100:+.2f}%  股息/口径 {a['dividend_in_long']*100:+.2f}%  "
        f"对冲 {a['hedge_pnl']*100:+.2f}%  成本 {a['cost']*100:+.2f}%")
    ic = res["ic"]
    say(f"  Rank IC {ic['mean']:+.4f}  ICIR {ic['icir']:+.2f}  胜率 {ic['hit']*100:.0f}%")
    say("  分年：" + "  ".join(f"{y} {v*100:+.1f}%" for y, v in res["yearly"].items()))
    return res


SUITE = [
    # (score, w, uni, N, top, hedge, tag)
    ("model", "official",    "pit", 1e7, 0.35, True, "off_pit_model"),
    ("rev",   "official",    "pit", 1e7, 0.35, True, "off_pit_rev"),
    ("rand",  "official",    "pit", 1e7, 0.35, True, "off_pit_rand"),
    ("model", "official_fb", "pit", 1e7, 0.35, True, "offfb_pit_model"),
    ("rand",  "official_fb", "pit", 1e7, 0.35, True, "offfb_pit_rand"),
    ("model", "replica",     "pit", 1e7, 0.35, True, "rep_pit_model"),
    ("model", "equal",       "pit", 1e7, 0.35, True, "eq_pit_model"),
    ("model", "official",    "official", 1e7, 0.35, True, "off_offuni_model"),
    ("rev",   "official",    "official", 1e7, 0.35, True, "off_offuni_rev"),
    ("rand",  "official",    "official", 1e7, 0.35, True, "off_offuni_rand"),
    ("model", "equal",       "official", 1e7, 0.35, True, "eq_offuni_model"),
    ("model", "official",    "pit", 2.4e7, 0.35, True, "off_pit_model_24m"),
    ("model", "official",    "pit", 1e7, 0.20, True, "off_pit_model_t20"),
    ("model", "official",    "pit", 1e7, 0.50, True, "off_pit_model_t50"),
    ("model", "official",    "pit", 1e7, 0.35, False, "off_pit_model_nh"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="model")
    ap.add_argument("--w", default="official_fb",
                    choices=["official", "official_fb", "replica", "equal"])
    ap.add_argument("--uni", default="pit", choices=["pit", "official"])
    ap.add_argument("--top", type=float, default=0.35)
    ap.add_argument("--cost", type=float, default=0.0012)
    ap.add_argument("--N", type=float, default=1e7)
    ap.add_argument("--no-hedge", action="store_true")
    ap.add_argument("--no-beta", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--suite", action="store_true")
    a = ap.parse_args()

    if a.suite:
        d = load()
        for score, w, uni, N, top, hg, tag in SUITE:
            r = run(score=score, w=w, uni=uni, N=N, top=top, hedge=hg,
                    d=d, tag=tag)
            show(r)
        return
    tag = a.tag or f"off_{a.uni}_{a.w}_{a.score}"
    show(run(score=a.score, w=a.w, uni=a.uni, top=a.top, cost=a.cost, N=a.N,
             hedge=not a.no_hedge, beta_neutral=not a.no_beta, tag=tag))


if __name__ == "__main__":
    main()
