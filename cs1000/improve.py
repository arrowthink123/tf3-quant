"""回撤/换手优化实验：调仓频率、缓冲带、打分口径、组合信号、波动目标、α 刹车。

在**无前视**口径（复刻权重 + 时点成分）和**官方权重口径**上各跑一遍，比较：

年份口径：52 期 2022-08-31 → 2026-11-18；成本 12bp × 双向换手；IM β 中性（整手取整）。

用法
    python -m cs1000.improve --suite          # 跑全部实验并存 json
    python -m cs1000.improve --one base       # 单跑一个配置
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
SC = OUT / "scores"


def say(*a):
    print(*a, flush=True)


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std() + 1e-12)


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def stat(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    nav = (1 + r).cumprod()
    tot = nav.iloc[-1] - 1
    yrs = len(r) / 244
    mdd = float((nav / nav.cummax() - 1).min())
    return {"total": float(tot), "annual": float((1 + tot) ** (1 / yrs) - 1),
            "vol": float(r.std() * np.sqrt(244)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(244)) if r.std() > 0 else np.nan,
            "mdd": mdd, "calmar": float((1 + tot) ** (1 / yrs) - 1) / max(1e-9, abs(mdd))}


def run(score_col="score", w="replica", freq=1, buffer=None, top=0.35,
        cost=0.0012, N=1e7, mult=200, vol_target=None, brake=None,
        brake_kind="net", cap=None, combo_lam=2.0, score_dir=None,
        hedge=True, d=None, tag=None) -> dict:
    d = d or load()
    rebal, px, idx, im, rep, woff = (d["rebal"], d["px"], d["idx"], d["im"],
                                     d["rep"], d["woff"])
    dates = sorted(pd.Timestamp(x).normalize() for x in rebal["date"].unique())
    sd = Path(score_dir) if score_dir else SC
    dates = [x for x in dates if (sd / f"{x.date()}.parquet").exists()]

    rows, aux = [], []
    prev_w = None
    target_w = None
    net_hist, alpha_hist = [], []      # 已实现日收益 / 超额（用于 vol target / brake）
    for i, dt in enumerate(dates):
        if i + 1 < len(dates):
            nxt = dates[i + 1]
        else:
            tgt = (dt + pd.DateOffset(months=1)).normalize()
            cand = px.index[px.index <= tgt]
            nxt = min(cand.max() if len(cand) else px.index.max(), px.index.max())

        uni = rebal.loc[rebal["date"] == dt].set_index("code")["weight"]
        sc = pd.read_parquet(sd / f"{dt.date()}.parquet").set_index("code")
        sc = sc[sc.index.isin(uni.index)]
        if len(sc) < 50:
            continue
        k = max(50, int(round(len(sc) * top)))

        # ---- 打分口径 ----
        if score_col == "score":
            rank_key = sc["score"]
        elif score_col == "pred_lr":
            rank_key = sc["pred_lr"]
        elif score_col == "combo":     # 2×反转 − 模型（反转用 -过去20日收益标准化）
            i0 = px.index.get_loc(dt)
            past20 = (px.iloc[i0] / px.iloc[max(0, i0 - 20)] - 1).reindex(sc.index)
            rev = zscore(-past20.fillna(past20.median()))
            model = zscore(sc["score"])
            rank_key = combo_lam * rev - model
        else:
            raise SystemExit(score_col)

        do_rebal = (i % freq == 0) or (target_w is None)
        turn = np.nan
        if do_rebal:
            # ---- 选股（含缓冲带）----
            pct = rank_key.rank(pct=True)
            if buffer is not None and target_w is not None:
                keep = [c for c in target_w.index if c in pct.index and pct[c] >= 1 - buffer]
                room = k - len(keep)
                add = rank_key.drop(index=[c for c in keep if c in rank_key.index],
                                    errors="ignore").nlargest(max(room, 0)).index
                sel = list(keep) + list(add)
            else:
                sel = list(rank_key.nlargest(k).index)
            # ---- 配仓 ----
            if w == "replica":
                wt = uni.reindex(sel).dropna()
                wt = wt[wt > 0]
            elif w == "official":
                wt = woff.reindex(sel).dropna()
                wt = wt[wt > 0]
            elif w == "equal":
                wt = pd.Series(1.0, index=sel)
            else:
                raise SystemExit(w)
            if cap is not None:          # 单票权重上限
                for _ in range(20):
                    over = wt > cap
                    if not over.any():
                        break
                    spare = float((wt[over] - cap).sum())
                    wt[over] = cap
                    rest = wt[~over]
                    if len(rest) == 0 or rest.sum() <= 0:
                        break
                    wt[~over] = rest + spare * rest / rest.sum()
            p0 = px.loc[dt, wt.index]
            ok = p0.notna() & (p0 > 0)
            wt, p0 = wt[ok], p0[ok]
            wt = wt / wt.sum()
            if prev_w is not None:
                turn = float(np.abs(wt.values - prev_w.reindex(wt.index).fillna(0.0).values).sum())
            target_w = wt
        else:
            wt = target_w
            if wt is None:
                continue
            p0 = px.loc[dt, wt.index]
            ok = p0.notna() & (p0 > 0)
            wt, p0 = wt[ok], p0[ok]
            wt = wt / wt.sum()
            target_w = wt

        seg = px.loc[dt:nxt, wt.index]
        val = (seg.div(p0, axis=1)).mul(wt, axis=1).sum(axis=1)
        r_long = val.pct_change().fillna(0.0)

        beta = 1.0
        past = px.loc[:dt, wt.index].tail(80).pct_change().dropna()
        if len(past) > 40:
            rp = (past * wt).sum(axis=1)
            ri = idx["close"].pct_change().reindex(rp.index)
            cv = np.cov(rp.values, ri.values)
            if np.isfinite(cv).all() and cv[1, 1] > 0:
                beta = float(np.clip(cv[0, 1] / cv[1, 1], 0.3, 1.8))

        m, h_ret = 0, pd.Series(0.0, index=r_long.index)
        if hedge:
            base = im.index[im.index <= dt].max()
            f0 = float(im.loc[base])
            m = int(round(N * beta / (f0 * mult)))
            fseg = im.reindex(r_long.index).ffill()
            dF = fseg.diff()
            dF.iloc[0] = 0.0
            h_ret = -m * mult * dF / N

        c_ret = pd.Series(0.0, index=r_long.index)
        if do_rebal and prev_w is not None and np.isfinite(turn):
            c_ret.iloc[1 if len(c_ret) > 1 else 0] = turn * cost

        # ---- 杠杆调节（vol target / α 刹车）----
        g = 1.0
        if net_hist:
            hist = pd.Series(net_hist)
            if brake:
                win, thr, scale = brake
                hh = pd.Series(alpha_hist[-win*21:]) if brake_kind == "alpha" else hist.tail(win * 21)
                if len(hh) >= 60:
                    recent = float((1 + hh).prod() - 1)
                    if recent < thr:
                        g = scale
            if vol_target and len(hist) >= 40:
                v = float(hist.tail(40).std() * np.sqrt(244))
                if v > 1e-6:
                    g = min(1.0, vol_target / v)

        r_tot_period = g * (r_long + h_ret) - g * c_ret
        rows.append(pd.DataFrame({"r_long": g * r_long, "r_hedge": g * h_ret,
                                  "r_cost": g * c_ret, "r_tot": r_tot_period,
                                  "gross": g, "n_sel": len(wt)}))
        net_hist.extend(r_tot_period.tolist())
        alpha_hist.extend((g * r_long - g * rep.reindex(r_long.index).fillna(0.0)
                           - g * c_ret).tolist())
        i0 = px.index.get_loc(dt)
        p20 = (px.iloc[i0] / px.iloc[max(0, i0 - 20)] - 1).reindex(wt.index)
        keep_prev = (len(set(wt.index) & set(prev_w.index)) / max(1, len(wt))
                     if prev_w is not None else np.nan)
        aux.append({"date": dt, "turnover": turn, "beta": beta, "contracts": m,
                    "n_sel": len(wt), "gross": g, "rebal": bool(do_rebal),
                    "past20": float((p20 * wt).sum()), "retention": keep_prev})
        prev_w = wt

    bt = pd.concat(rows).sort_index()
    bt = bt[~bt.index.duplicated(keep="first")]
    bt["r_tot"] = bt["r_long"] + bt["r_hedge"] - bt["r_cost"]
    auxdf = pd.DataFrame(aux).set_index("date")
    bench_tr = idx["close_tr"].pct_change().reindex(bt.index)
    rep_r = rep.reindex(bt.index)

    res = {"cfg": {"score_col": score_col, "w": w, "freq": freq, "buffer": buffer,
                   "top": top, "N": N, "vol_target": vol_target,
                   "brake": list(brake) if brake else None,
                   "brake_kind": brake_kind, "cap": cap, "combo_lam": combo_lam,
                   "hedge": hedge,
                   "start": str(dates[0].date()), "end": str(dates[-1].date())},
           "hedged": stat(bt["r_tot"]), "long": stat(bt["r_long"]),
           "bench_H00852": stat(bench_tr),
           "replica": stat(rep_r),
           "turnover_on_rebal": float(np.nanmean(auxdf["turnover"])),
           "name_retention_avg": float(np.nanmean(auxdf["retention"])),
           "hold_months_proxy": float(1 / max(1e-6, 1 - np.nanmean(auxdf["retention"]))),
           "past20_avg": float(np.nanmean(auxdf["past20"])),
           "rebal_per_year": float(244 / (21 * freq)),
           "gross_avg": float(auxdf["gross"].mean()),
           "n_sel_avg": float(auxdf["n_sel"].mean()),
           "yearly": {str(k): float(v) for k, v in
                      bt["r_tot"].groupby(bt.index.year).apply(
                          lambda r: (1 + r).prod() - 1).items()},
           "nav_end": float((1 + bt["r_tot"]).prod())}
    if tag:
        bt.to_parquet(OUT / f"bt_daily_imp_{tag}.parquet")
        (OUT / f"bt_metrics_imp_{tag}.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def show(res):
    c, h = res["cfg"], res["hedged"]
    say(f"{'':2s}{c['score_col']:8s} w={c['w']:8s} freq={c['freq']} buf={c['buffer']} "
        f"top={c['top']:.2f} vt={c['vol_target']} brake={c['brake']}({c['brake_kind']}) "
        f"cap={c['cap']} lam={c['combo_lam']} | "
        f"年化 {h['annual']*100:6.2f}% 回撤 {h['mdd']*100:6.2f}% Sharpe {h['sharpe']:5.2f} "
        f"Calmar {h['calmar']:5.2f} | 换手 {res['turnover_on_rebal']*100:5.0f}% "
        f"留存 {res['name_retention_avg']*100:3.0f}% 前20涨 {res['past20_avg']*100:+.2f}% "
        f"调仓 {res['rebal_per_year']:.1f} 次/年 | 持仓 {res['n_sel_avg']:.0f}")


SUITE = [
    # tag, kwargs
    ("base", dict()),
    ("q_freq3", dict(freq=3)),
    ("q_freq6", dict(freq=6)),
    ("buf50", dict(buffer=0.5)),
    ("buf70", dict(buffer=0.7)),
    ("freq3_buf50", dict(freq=3, buffer=0.5)),
    ("predlr", dict(score_col="pred_lr")),
    ("combo", dict(score_col="combo")),
    ("top20", dict(top=0.20)),
    ("top50", dict(top=0.50)),
    ("vt10", dict(vol_target=0.10)),
    ("vt07", dict(vol_target=0.07)),
    ("brake", dict(brake=(3, -0.03, 0.5))),
    ("freq3_vt10", dict(freq=3, vol_target=0.10)),
    ("freq3_buf50_vt10", dict(freq=3, buffer=0.5, vol_target=0.10)),
    ("eqw", dict(w="equal")),
    ("off_base", dict(w="official")),
    ("off_freq3_buf50", dict(w="official", freq=3, buffer=0.5)),
    ("off_vt10", dict(w="official", vol_target=0.10)),
    ("off_buf50", dict(w="official", buffer=0.5)),
    # 追加：缓冲带更宽 / 组合版
    ("buf60", dict(buffer=0.6)),
    ("buf80", dict(buffer=0.8)),
    ("buf70_vt07", dict(buffer=0.7, vol_target=0.07)),
    ("buf70_freq3", dict(buffer=0.7, freq=3)),
    ("buf70_top50", dict(buffer=0.7, top=0.50)),
    ("combo_lam05", dict(score_col="combo", combo_lam=0.5)),
    ("brake_alpha", dict(brake=(3, -0.02, 0.5), brake_kind="alpha")),
    ("buf70_brake", dict(buffer=0.7, brake=(3, -0.03, 0.6))),
    ("off_buf70", dict(w="official", buffer=0.7)),
    ("off_buf70_cap1", dict(w="official", buffer=0.7, cap=0.01)),
    ("off_buf70_freq3", dict(w="official", buffer=0.7, freq=3)),
    # 第二轮：宽缓冲带 + 风控叠加
    ("buf80_vt07", dict(buffer=0.8, vol_target=0.07)),
    ("buf80_brake", dict(buffer=0.8, brake=(3, -0.03, 0.6))),
    ("buf80_vt07_brake", dict(buffer=0.8, vol_target=0.07, brake=(3, -0.03, 0.6))),
    ("buf70_eqw", dict(buffer=0.7, w="equal")),
    ("buf90", dict(buffer=0.9)),
    ("off_buf70_vt07", dict(w="official", buffer=0.7, vol_target=0.07)),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--one", default=None)
    a = ap.parse_args()
    d = load()
    say(f"官方权重 {len(d['woff'])} 只；行情 {d['px'].shape}")
    if a.suite:
        for tag, kw in SUITE:
            show(run(d=d, tag=tag, **kw))
        return
    tag = a.one or "base"
    kw = dict(SUITE).get(tag)
    if kw is None:
        raise SystemExit(f"未知配置 {tag}，可选：{[t for t, _ in SUITE]}")
    show(run(d=d, tag=tag, **kw))


if __name__ == "__main__":
    main()
