"""股指对冲（cs）增强：三个方案 + 回测（2026-12-05）。

背景
    四腿里 cs 腿 4 年只有 5~6.8% 年化（资金占用却要 1.14），而私募的「中证1000 指增/中性」产品普遍报不错的年化。
    这一版把「他们怎么做的」拆成可测的方案，用我们自己的篮子（cs1000 的 1020 天回测）逐条验证。

三个方案（同一段篮子、同一段 IM 对冲）
    A 纯指增      r_long                     满仓篮子，不减仓 → 指数 + alpha
    B 严格中性    r_tot                      现行 cs 的做法
    C 趋势择时半中性  r_long + h_t·r_hedge     指数在 MA250 之上 h=0.5，之下 h=1.0

另测（都被否掉，写进报告）
    D 基差择时        贴水深→少对冲（想省对冲成本）
    E 雪球/卖 MO put   用期权替代或叠加卖方

口径
    r_long/r_hedge/r_cost/r_tot 来自 cs1000/out/bt_daily_imp_buf80.parquet（缓冲带 80%）
    IM 基差 = 主力合约 / 中证1000 指数 − 1，年化 = 基差 × 365/DTE
    h_t 月度换挡，用 t-1 及以前的指数收盘算 MA（无未来信息）
输出 tf_leg_lab/out/csenh/*.csv|json，供 cs_enh_report.py 出 PDF。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\cs_enh.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out" / "csenh"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 252


def perf(r) -> dict:
    r = pd.Series(r).dropna().astype(float)
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / ANN
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    mo = (1 + r).resample("ME").prod() - 1
    yr = (1 + r).resample("YE").prod() - 1
    return dict(cagr=float(cagr * 100), vol=float(sd * np.sqrt(ANN) * 100), mdd=float(mdd * 100),
                calmar=float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)),
                total=float((eq[-1] - 1) * 100), win=float((r > 0).mean() * 100),
                worst1=float(r.min() * 100), worst_mo=float(mo.min() * 100),
                worst_yr=float(yr.min() * 100), pos_mo=float((mo > 0).mean() * 100),
                days=int(len(r)))


def main():
    say = print
    d = pd.read_parquet(BASE / "cs1000" / "out" / "bt_daily_imp_buf80.parquet")
    d.index = pd.to_datetime(d.index)
    idx = pd.read_parquet(BASE / "cs1000" / "out" / "index_daily.parquet")["close"].reindex(d.index).ffill()
    idxtr = pd.read_parquet(BASE / "cs1000" / "out" / "index_daily.parquet")["close_tr"].reindex(d.index).ffill()
    basis = pd.read_parquet(BASE / "tf_leg_lab" / "out" / "im_basis.parquet")

    # ---------- 市场环境
    env = dict(
        start=str(d.index.min().date()), end=str(d.index.max().date()), days=int(len(d)),
        index_ret=float((idx.iloc[-1] / idx.iloc[0] - 1) * 100),
        index_tr_ret=float((idxtr.iloc[-1] / idxtr.iloc[0] - 1) * 100),
        index_vol=float(idx.pct_change().std() * np.sqrt(ANN) * 100),
        basis_mean=float(basis["basis_ann"].mean() * 100),
        basis_median=float(basis["basis_ann"].median() * 100),
        basis_p05=float(basis["basis_ann"].quantile(0.05) * 100),
        basis_neg=float((basis["basis_ann"] < 0).mean() * 100),
    )
    say(f"[环境] {env['start']}~{env['end']}  {env['days']} 日  指数 {env['index_ret']:+.1f}%  "
        f"波动 {env['index_vol']:.1f}%  IM 年化基差 均值 {env['basis_mean']:.1f}% / 中位 {env['basis_median']:.1f}%")

    # ---------- 对冲比例：MA250 趋势
    def h_path(win=250, hi=0.5, lo=1.0):
        ma = idx.rolling(win).mean()
        sig = (idx > ma)
        h = pd.Series(np.nan, index=d.index)
        per = d.index.to_period("M")
        for p in per.unique():
            m = per == p
            dt = d.index[m][0]
            s = sig[sig.index < dt].dropna()
            h[m] = (hi if bool(s.iloc[-1]) else lo) if len(s) else lo
        return h.ffill().bfill()

    H = h_path()
    legs = {
        "A 纯指增": d["r_long"],
        "B 严格中性": d["r_long"] + d["r_hedge"],
        "C 趋势半中性": d["r_long"] + H * d["r_hedge"],
    }
    res = {k: perf(v) for k, v in legs.items()}
    res["0 中证1000 指数"] = perf(idx.pct_change().fillna(0))
    say("\n[三方案]")
    for k, v in res.items():
        say(f"  {k:12s} 年化 {v['cagr']:6.2f}%  波动 {v['vol']:6.2f}%  回撤 {v['mdd']:7.2f}%  "
            f"Calmar {v['calmar']:5.2f}  Sharpe {v['sharpe']:5.2f}")

    # ---------- 逐年 / 月度
    yearly = pd.DataFrame({k: (1 + v).resample("YE").prod() - 1 for k, v in legs.items()}).mul(100)
    yearly["中证1000"] = ((1 + idx.pct_change().fillna(0)).resample("YE").prod() - 1) * 100
    yearly.index = [t.year for t in yearly.index]
    yearly.to_csv(OUT / "cs_yearly.csv", encoding="utf-8-sig")
    monthly = pd.DataFrame({k: (1 + v).resample("ME").prod() - 1 for k, v in legs.items()}).mul(100)
    monthly.to_csv(OUT / "cs_monthly.csv", encoding="utf-8-sig")

    # ---------- 拆解：alpha / 贴水
    dlog = {}
    for k in ("r_long", "r_hedge", "r_cost"):
        dlog[k] = float(((1 + d[k]).prod() ** (ANN / len(d)) - 1) * 100)
    a = float(((1 + d["r_long"]).prod() ** (ANN / len(d)) - 1) * 100)
    b = float(((1 + d["r_hedge"]).prod() ** (ANN / len(d)) - 1) * 100)
    c = float(((1 + d["r_cost"]).prod() ** (ANN / len(d)) - 1) * 100)
    decomp = dict(basket=a, hedge=b, cost=c, neutral=float(res["B 严格中性"]["cagr"]),
                  beta=float(d["r_long"].cov(idx.pct_change().reindex(d.index)) /
                             idx.pct_change().reindex(d.index).var()),
                  corr_index=float(d["r_long"].corr(idx.pct_change().reindex(d.index))))
    say(f"\n[拆解] 篮子 {a:.2f}% + 空 IM {b:.2f}% + 成本 {c:.2f}% ≈ 中性 {res['B 严格中性']['cagr']:.2f}%"
        f"  beta {decomp['beta']:.2f}  相关 {decomp['corr_index']:.3f}")

    # ---------- 换挡记录
    sw = H[H.diff().abs() > 1e-9]
    switches = [dict(date=str(k.date()), h=float(v)) for k, v in sw.items()]
    say(f"[换挡] {len(switches)} 次: {switches}")

    # ---------- 参数敏感性
    rows = []
    for win in (60, 100, 120, 150, 200, 250):
        for hi in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            h = h_path(win, hi, 1.0)
            p = perf(d["r_long"] + h * d["r_hedge"])
            rows.append({"ma_win": win, "hi": hi, "havg": float(h.mean()), **p})
    sens = pd.DataFrame(rows)
    sens.to_csv(OUT / "cs_sens.csv", index=False, encoding="utf-8-sig")

    # ---------- 被否掉的两个花样
    # D 基差择时
    ba = basis["basis_ann"].reindex(d.index).ffill()
    hd = pd.Series(np.nan, index=d.index)
    for p in d.index.to_period("M").unique():
        m = d.index.to_period("M") == p
        dt = d.index[m][0]
        bv = float(ba.loc[:dt].iloc[-1])
        hd[m] = float(np.clip((bv + 0.30) / 0.28, 0.0, 1.0))     # -30%→0, -2%→1
    hd = hd.ffill().bfill()
    d_leg = d["r_long"] + hd * d["r_hedge"]
    # E 卖 MO put（25Δ，名义 100%）
    put = pd.read_parquet(BASE / "tf_leg_lab" / "out" / "mo_put_p25.parquet").iloc[:, 0].reindex(d.index).fillna(0)
    # 与中性叠加：中性 + 30% 名义的卖 put（占用按 0.15 保证金折算成 100% 本金口径）
    e_leg = legs["B 严格中性"] + 0.30 * put
    rej = {"D 基差择时": perf(d_leg), "E 中性+卖MO put(30%)": perf(e_leg),
           "E 卖put 单独(100%名义)": perf(put)}
    say("\n[否掉的方案]")
    for k, v in rej.items():
        say(f"  {k:22s} 年化 {v['cagr']:6.2f}%  波动 {v['vol']:6.2f}%  回撤 {v['mdd']:7.2f}%  Calmar {v['calmar']:5.2f}")

    # ---------- 放进四腿组合：替换 cs 腿
    L5 = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L5.index = pd.to_datetime(L5.index)
    trend = pd.read_csv(BASE / "tf_leg_lab" / "out" / "long" / "long_legs_W4.csv",
                        index_col=0, parse_dates=True)["trend"]
    rv = pd.read_parquet(BASE / "db" / "tables" / "main_vendor.parquet", columns=["date", "prod", "close"])
    rv["date"] = pd.to_datetime(rv["date"])
    rv["prod"] = rv["prod"].astype(str).str.upper()
    C = rv.pivot_table(index="date", columns="prod", values="close", aggfunc="last").sort_index().where(lambda x: x > 0)
    RV = np.log(C).diff().rolling(20).std() * np.sqrt(ANN)
    sig = RV["IM"].reindex(d.index).ffill()
    ref = sig.expanding(min_periods=15).median().shift(1)
    M = (((ref / sig) ** 1.0).clip(0.5, 2.0))
    M = (M / M.expanding(min_periods=15).mean().shift(1)).clip(0.5, 2.0).fillna(1.0)
    MARGIN = dict(sv=0.25, arb=0.29, cs=1.14, trend=0.12)
    W = {"推荐": {"sv": .60, "arb": .15, "cs": .10, "trend": .15},
         "现行": {"sv": .45, "arb": .20, "cs": .10, "trend": .25}}

    def combo(cs_leg):
        R = pd.DataFrame({"sv": L5["sv"], "arb": L5["arb"], "cs": cs_leg, "trend": trend}).dropna()
        R["cs"] = R["cs"] * M.reindex(R.index).shift(1).fillna(1.0)
        out = {}
        for nm, w in W.items():
            rp = sum(R[k] * v for k, v in w.items())
            occ = sum(w[k] * MARGIN[k] for k in w)
            k_sv = 0.30 / (w["sv"] * 0.25)
            k_tot = 0.70 / occ
            vol = rp.expanding(min_periods=10).std() * np.sqrt(ANN)
            k_vol = (0.06 / vol.fillna(0.05)).clip(0.05, 10)
            per = rp.index.to_period("M")
            k = pd.Series(np.nan, index=rp.index)
            for p in per.unique():
                m = per == p
                prev = k_vol[k_vol.index < rp.index[m][0]]
                kv = float(prev.iloc[-1]) if len(prev) else 1.2
                k[m] = min(k_tot, k_sv, kv)
            r = rp * k.fillna(1.0) + (1 - (k * occ).clip(lower=0)) * 0.015 / ANN
            out[nm] = perf(r)
            out[nm]["k"] = float(k.mean())
            out[nm]["use"] = float(k.mean() * occ * 100)
        return out

    integ = {"cs=现行(B)": combo(legs["B 严格中性"].reindex(L5.index).fillna(0)),
             "cs=严格中性(原始)": combo(L5["cs"]),
             "cs=趋势半中性(C)": combo(legs["C 趋势半中性"].reindex(L5.index).fillna(0)),
             "cs=纯指增(A)": combo(legs["A 纯指增"].reindex(L5.index).fillna(0))}
    say("\n[放进四腿组合]")
    for k, v in integ.items():
        for nm in ("推荐", "现行"):
            x = v[nm]
            say(f"  {k:18s} {nm}: 年化 {x['cagr']:6.2f}% 回撤 {x['mdd']:6.2f}% Calmar {x['calmar']:5.2f} "
                f"k {x['k']:.2f} 占用 {x['use']:.1f}%")

    # ---------- 落盘
    out = dict(env=env, res=res, decomp=decomp, switches=switches,
               rej=rej, integ=integ, sens_best=float(sens.calmar.max()))
    (OUT / "cs_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    pd.DataFrame({k: v for k, v in legs.items()}).to_csv(OUT / "cs_legs.csv", encoding="utf-8-sig")
    pd.DataFrame({"h": H, "index": idx, "ma250": idx.rolling(250).mean()}).to_csv(
        OUT / "cs_h.csv", encoding="utf-8-sig")
    pd.DataFrame({"nav_" + k: (1 + v).cumprod() for k, v in legs.items()}).to_csv(
        OUT / "cs_nav.csv", encoding="utf-8-sig")
    say(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
