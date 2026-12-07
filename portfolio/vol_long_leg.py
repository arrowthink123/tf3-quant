"""C1：波动率「买家」腿 —— 用全链期权数据实测（2026-12-01）。

为什么做这条腿：现有四条腿（卖方/套利/选股/趋势）在有波动率多头时才能真正降尾部，
而买期权与卖期权天然负相关，是唯一可能把 Calmar 从 2.5 推到 3+ 的方向。

数据：`db/tables/options_daily.parquet`（2017-04 ~ 2026-11，全链 + iv + dte + F）
做法（每 21 个交易日建仓一次，每品种独立，等权）：
  1. 选近月（DTE 20~40）平值附近跨式：C+P，按结算价买入；
  2. 持有到 DTE ≤ 5 时按结算价平掉（不提前止盈止损，先看原始赔率）；
  3. 成本按权利金的 2%（双边手续费+滑点）；
  4. 对照组 ①：无条件买（笨办法）；②：只在「隐含波动 < 过去 20 日实际波动」时买（买便宜的波动）。
产出：out/vol_long_trades.parquet、out/vol_long.json、figs/fig_c1_*、报告 04
用法：python -m portfolio.vol_long_leg
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.rpt import FIG, perf, plot_lines, say

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "portfolio" / "out"
DB = BASE / "db" / "tables"

PRODS = ["MO", "IO", "HO", "SR", "CU", "AU", "RB", "MA", "TA", "CF", "RM", "OI",
         "AL", "ZN", "RU", "SC", "PK", "AG", "P", "Y"]
EVERY = 21          # 每 21 个交易日建一次仓
COST = 0.02         # 权利金 2% 的双边成本


def load_chain() -> pd.DataFrame:
    cols = ["date", "prod", "yyyymm", "dte", "contract", "cp", "strike", "close",
            "settle", "volume", "iv", "delta", "F", "mult"]
    d = pd.read_parquet(DB / "options_daily.parquet", columns=cols)
    d = d[d["prod"].isin(PRODS)]
    d = d[d["dte"].notna() & (d["dte"] >= 0) & (d["dte"] <= 45)]
    d["date"] = pd.to_datetime(d["date"])
    px = d["settle"].where(d["settle"] > 0, d["close"])
    d["px"] = px
    d = d[d["px"].notna() & (d["px"] > 0) & d["F"].notna() & (d["F"] > 0)]
    return d


def trades_one(d: pd.DataFrame, prod: str) -> pd.DataFrame:
    x = d[d["prod"] == prod].copy()
    if x.empty:
        return pd.DataFrame()
    x["d"] = (x["strike"] - x["F"]).abs()
    atm = (x.sort_values(["date", "yyyymm", "cp", "d"])
             .groupby(["date", "yyyymm", "cp"], observed=True)
             .head(1))
    C = atm[atm["cp"] == "C"].set_index(["date", "yyyymm"])
    P = atm[atm["cp"] == "P"].set_index(["date", "yyyymm"])
    both = C[["px", "dte", "contract", "strike", "F", "iv", "mult"]].join(
        P[["px", "contract", "iv"]], lsuffix="_c", rsuffix="_p", how="inner")
    both = both[(both["dte"] > 0) & both["px_c"].notna() & both["px_p"].notna()]
    if both.empty:
        return pd.DataFrame()
    both["win"] = np.where((both["dte"] >= 20) & (both["dte"] <= 40), 1, 0)
    cand = both[both["win"] == 1].reset_index()
    if cand.empty:
        return pd.DataFrame()
    cand["off"] = (cand["dte"] - 30).abs()
    pick = (cand.sort_values(["date", "off", "dte"])
                .groupby(["date", "yyyymm"]).head(1))
    dates = sorted(pick["date"].unique())
    sel_dates = dates[::EVERY]

    # 合约价格时间序列（用于平仓）
    pxmap = {c: g.set_index("date")[["px", "dte"]].sort_index()
             for c, g in x.groupby("contract")}

    rows = []
    for dt in sel_dates:
        cand_dt = pick[pick["date"] == dt]
        if cand_dt.empty:
            continue
        r = cand_dt.iloc[0]
        cC, cP = r["contract_c"], r["contract_p"]
        if cC not in pxmap or cP not in pxmap:
            continue
        prem = float(r["px_c"] + r["px_p"])
        if prem <= 0:
            continue
        eC, eP = pxmap[cC], pxmap[cP]
        # 平仓：同合约、日期 > 建仓、dte <= 5，取第一行；没有则用到期前最后一行
        fC = eC.loc[eC.index > dt]
        fP = eP.loc[eP.index > dt]
        if fC.empty or fP.empty:
            continue
        exC = fC[fC["dte"] <= 5]
        exP = fP[fP["dte"] <= 5]
        exit_date_C = exC.index[0] if len(exC) else fC.index[-1]
        exit_date_P = exP.index[0] if len(exP) else fP.index[-1]
        exit_date = max(exit_date_C, exit_date_P)
        c_px = float(fC.loc[exit_date, "px"]) if exit_date in fC.index else float(fC["px"].iloc[-1])
        p_px = float(fP.loc[exit_date, "px"]) if exit_date in fP.index else float(fP["px"].iloc[-1])
        exit_val = c_px + p_px
        ret = exit_val / prem - 1 - COST
        rows.append(dict(prod=prod, entry=dt, exit=exit_date,
                         days=int((exit_date - dt).days), yyyymm=r["yyyymm"],
                         dte_in=float(r["dte"]), prem_pct=prem / float(r["F"]) * 100,
                         iv=float(r["iv_c"]), ret=ret))
    return pd.DataFrame(rows)


def realized_vol(prods) -> pd.DataFrame:
    """品种过去 20 日实际波动（年化），用来判断「隐含贵不贵」。"""
    mc = pd.read_parquet(DB / "main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    px = mc[mc["prod"].isin(prods)].pivot_table(index="date", columns="prod",
                                                values="adj_close", aggfunc="last")
    return np.log(px).diff().rolling(20).std() * np.sqrt(252)


def main():
    say("C1 波动率买家腿：全链期权实测")
    chain = load_chain()
    say(f"期权全链（过滤后）：{len(chain):,} 行，品种 {chain['prod'].nunique()} 个，"
        f"{chain['date'].min().date()} ~ {chain['date'].max().date()}")
    frames = []
    for p in PRODS:
        t = trades_one(chain, p)
        if len(t):
            say(f"  {p}: {len(t)} 笔，平均收益 {t['ret'].mean() * 100:.1f}%，"
                f"胜率 {(t['ret'] > 0).mean() * 100:.0f}%")
            frames.append(t)
    T = pd.concat(frames, ignore_index=True)
    rv = realized_vol(PRODS)
    T["rv20"] = [rv[p].asof(e) if p in rv.columns else np.nan for p, e in zip(T["prod"], T["entry"])]
    T["iv_rv"] = T["iv"] / T["rv20"]
    T.to_parquet(OUT / "vol_long_trades.parquet")
    say(f"\n合计 {len(T)} 笔：平均 {T['ret'].mean() * 100:.2f}%，中位 {T['ret'].median() * 100:.2f}%，"
        f"胜率 {(T['ret'] > 0).mean() * 100:.1f}%，最差 {T['ret'].min() * 100:.1f}%，"
        f"最好 {T['ret'].max() * 100:.1f}%")

    # 组合口径：同一建仓日等权
    def leg(sub: pd.DataFrame, name: str) -> pd.Series:
        g = sub.groupby("entry")["ret"].mean().sort_index()
        g.index = pd.to_datetime(g.index)
        say(f"  [{name}] 建仓 {len(g)} 期，期均 {g.mean() * 100:.2f}%，"
            f"年化(12期) {((1 + g.mean()) ** 12 - 1) * 100:.2f}%，胜率 {(g > 0).mean() * 100:.0f}%")
        return g

    all_l = leg(T, "无条件买跨式")
    cheap = T[T["iv_rv"] < 1.0]
    cheap_l = leg(cheap, "只在 IV<RV 时买")
    very_cheap = T[T["iv_rv"] < 0.9]
    vc_l = leg(very_cheap, "只在 IV<0.9RV 时买")
    expensive = T[T["iv_rv"] > 1.1]
    exp_l = leg(expensive, "只在 IV>1.1RV 时买（反向对照）")

    # ---------- 绩效：逐期收益不能直接复利（权利金只占很小一部分本金）
    # 做法与其它腿一致：把这条腿缩放到「10% 年化波动」，再复利，这样口径可比。
    TARGET = 0.10

    def scaled(s: pd.Series) -> tuple[pd.Series, pd.Series]:
        vol_p = s.expanding(6).std().shift(1) * np.sqrt(12)
        g = (TARGET / vol_p).clip(upper=20).fillna(0.0)
        return s * g, g

    met = {}
    for nm, s in [("无条件", all_l), ("IV<RV", cheap_l), ("IV<0.9RV", vc_l), ("IV>1.1RV", exp_l)]:
        rs, g = scaled(s)
        p = perf(rs.clip(lower=-0.99), freq=12)
        met[nm] = dict(perf=p, n=int(len(s)),
                       mean=float(s.mean() * 100), median=float(s.median() * 100),
                       win=float((s > 0).mean() * 100),
                       vol_raw=float(s.std() * np.sqrt(12) * 100),
                       sharpe_raw=float(s.mean() / s.std() * np.sqrt(12)) if s.std() > 0 else np.nan)
        say(f"{nm}: 期均 {met[nm]['mean']:.2f}%（原始波动 {met[nm]['vol_raw']:.0f}%）→ "
            f"缩放到 10% 波动后 年化 {p['cagr']:.2f}%  MDD {p['mdd']:.2f}%  Calmar {p['calmar']:.2f}")

    def to_m(s: pd.Series) -> pd.Series:
        g = s.groupby(s.index.to_period("M")).mean()
        g.index = g.index.to_timestamp("M")
        return g

    # 与卖方腿的相关性（月度）
    sv = pd.read_parquet(OUT / "legs_trend.parquet")["sv"]
    sv.index = pd.to_datetime(sv.index)
    sv_m = (1 + sv).groupby(sv.index.to_period("M")).prod() - 1
    sv_m.index = sv_m.index.to_timestamp("M")
    corr = {}
    for nm, s in [("无条件", all_l), ("IV<RV", cheap_l), ("IV<0.9RV", vc_l)]:
        j = pd.concat([to_m(s).rename("vol"), sv_m.rename("sv")], axis=1, join="inner").dropna()
        corr[nm] = float(j["vol"].corr(j["sv"])) if len(j) > 6 else np.nan
        say(f"{nm} vs 期权卖方 月度相关：{corr[nm]:+.2f}（{len(j)} 个月）")

    # ---------- 加进组合（月度口径，45/20/10/25 的四腿按同期收益折算成月度）
    legs4 = pd.read_parquet(OUT / "legs_trend.parquet")
    legs4.index = pd.to_datetime(legs4.index)
    W4 = np.array([0.45, 0.20, 0.10, 0.25])
    combo_m = (1 + legs4[["sv", "arb", "cs", "trend"]] @ W4).groupby(
        legs4.index.to_period("M")).prod() - 1
    combo_m.index = combo_m.index.to_timestamp("M")
    addtab = []
    for nm, s in [("无条件", all_l), ("IV<0.9RV", vc_l)]:
        vm = to_m(s).reindex(combo_m.index).fillna(0.0)
        j = pd.concat([vm.rename("vol"), combo_m.rename("base")], axis=1, join="inner").dropna()
        for w in (0.0, 0.05, 0.10, 0.15):
            r = (1 - w) * j["base"] + w * j["vol"]
            p = perf(r, freq=12)
            addtab.append(dict(腿=nm, 权重=w, 年化=p["cagr"], 波动=p["vol"],
                               回撤=p["mdd"], calmar=p["calmar"]))
            say(f"{nm} @{w:.0%}：年化 {p['cagr']:.2f}%  回撤 {p['mdd']:.2f}%  Calmar {p['calmar']:.2f}")
    ADD = pd.DataFrame(addtab)

    f1 = plot_lines({nm: (1 + s).cumprod() for nm, s in
                     [("无条件买跨式", all_l), ("IV<RV 才买", cheap_l), ("IV>1.1RV 才买(对照)", exp_l)]},
                    FIG / "fig_c1_equity.png", "买跨式：三种挑时机方式的累计净值（每期等权）")
    f2 = plot_lines({p: (1 + T[T["prod"] == p].set_index("entry")["ret"]).cumprod()
                     for p in T["prod"].unique()[:8]},
                    FIG / "fig_c1_prod.png", "分品种：无条件买跨式的累计净值（前 8 个品种）")

    res = dict(n_trades=int(len(T)), prods=sorted(T["prod"].unique().tolist()),
               overall=dict(mean=float(T["ret"].mean() * 100),
                            median=float(T["ret"].median() * 100),
                            win=float((T["ret"] > 0).mean() * 100),
                            worst=float(T["ret"].min() * 100),
                            best=float(T["ret"].max() * 100),
                            iv_rv_mean=float(T["iv_rv"].mean()),
                            prem_pct=float(T["prem_pct"].mean())),
               legs={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                         for kk, vv in (v["perf"] if isinstance(v, dict) and "perf" in v else v).items()}
                     for k, v in met.items()},
               legs_raw={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                             for kk, vv in v.items() if kk != "perf"} for k, v in met.items()},
               add=ADD.round(3).to_dict("records"),
               by_prod=(T.groupby("prod")["ret"].agg(["size", "mean"])
                        .assign(mean=lambda d: d["mean"] * 100).round(2)
                        .reset_index().to_dict("records")),
               corr=corr,
               figs=[str(f1), str(f2)])
    (OUT / "vol_long.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                  default=str), encoding="utf-8")
    say("\n-> " + str(OUT / "vol_long.json"))
    return res


if __name__ == "__main__":
    main()
