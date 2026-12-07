"""周内 15m 突破策略回测（用户策略）：开盘 ± 1×ATR15(50) 突破做多，回到开盘价平仓，周五收盘强平。

策略（按用户描述实现，参数化以便敏感性）
    每周期货 15m 数据：周一第一个 bar 的 open = 周开盘价 P0
    ATR = 该合约 15m bar 的 ATR(50)（只用上周及以前的数据，周一开盘时固定）
    入场：P0 + k×ATR 被上穿 → 做多（成交价 = max(该 bar 开盘, 触发价)）
    出场：① 价格回到 P0（≤ P0）→ 平仓；② 没回到 → 周五最后一个 bar 收盘平仓
    成本：单边 2bp（可调）
    组合：同周所有触发品种等权（1 单位名义），未触发的品种该周记 0

数据
    db/tables/web_minute_15m.parquet（具体月份合约，2026-01 起）
    每个品种-周取「该周成交量最大」的合约，只用这个合约的 bar（避免换月跳空）
    ATR 只用这个合约自己的历史（要求 ≥50 根），跨合约不混算

输出 tf_leg_lab/out/wk15/*，供 wk15_report.py 出 PDF。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\wk15.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tf_leg_lab" / "out" / "wk15"
OUT.mkdir(parents=True, exist_ok=True)
D = BASE / "db" / "tables"
ANN_W = 52


def say(*a):
    print(*a, flush=True)


def load_panel():
    w = pd.read_parquet(D / "web_minute_15m.parquet")
    w["prod"] = w["symbol"].str.replace(r"\d+$", "", regex=True).str.upper()
    w = w.drop_duplicates(["symbol", "datetime"]).sort_values(["symbol", "datetime"]).reset_index(drop=True)
    w["wk"] = w["datetime"].dt.to_period("W-SUN")
    return w


def dominant(w, min_bars=60):
    """每个品种-周选「成交量最大」的合约（要求本周 ≥min_bars 根 bar，避免只覆盖半周）。

    注意：15m 表里所有挂牌合约每 15 分钟都有 bar（哪怕零成交），所以不能用 bar 占比选，
    必须用成交量选；也不能只按 bar 数选（会选到远期冷门合约）。
    """
    g = w.groupby(["prod", "wk", "symbol"]).agg(bars=("datetime", "size"), vol=("volume", "sum")).reset_index()
    g = g[g["bars"] >= min_bars]
    pick = g.sort_values(["prod", "wk", "vol"], ascending=[True, True, False]).drop_duplicates(["prod", "wk"])
    return pick[["prod", "wk", "symbol"]]


def atr15(df, n=50):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def backtest(w, picks, k=1.0, cost_bp=2.0, long_only=True, exit_mode="open", reenter=True):
    """返回逐笔交易、每周组合收益、诊断。"""
    trades, diag = [], []
    w = w.merge(picks, on=["prod", "wk", "symbol"], how="inner").sort_values(["symbol", "datetime"])
    for sym, g in w.groupby("symbol"):
        g = g.reset_index(drop=True)
        g["atr"] = atr15(g, 50)
        for wk, gw in g.groupby("wk"):
            if len(gw) < 10:
                continue
            i0 = int(gw.index[0])                                   # 该周第一根 bar 在合约序列里的位置
            gw = gw.reset_index(drop=True)
            atr = g["atr"].iloc[i0 - 1] if i0 >= 1 else np.nan      # 周一开盘时已知的 ATR（上一根 bar）
            if not np.isfinite(atr) or atr <= 0:
                continue
            P0 = float(gw["open"].iloc[0])
            if P0 <= 0:
                continue
            up, dn = P0 + k * atr, P0 - k * atr
            pos, entry, ei = 0, np.nan, None
            exits, stopped = [], False
            for j in range(len(gw)):
                bar = gw.iloc[j]
                if pos == 0:
                    if bar["high"] >= up:
                        pos, entry, ei = 1, max(float(bar["open"]), up), j
                    elif (not long_only) and bar["low"] <= dn:
                        pos, entry, ei = -1, min(float(bar["open"]), dn), j
                    if pos == 0:
                        continue
                # 持仓：先看是否回到开盘价（止损），再看是否周五收盘
                if exit_mode == "open":
                    if (pos > 0 and bar["low"] <= P0) or (pos < 0 and bar["high"] >= P0):
                        px = float(np.clip(P0, bar["low"], bar["high"]))
                        exits.append((pos, entry, px, j, "回到开盘价"))
                        pos = 0
                        if not reenter:
                            stopped = True
                            break
                        continue
                if j == len(gw) - 1:
                    px = float(bar["close"])
                    exits.append((pos, entry, px, j, "周五收盘"))
                    pos = 0
            for p, e, x, j, why in exits:
                gross = (x - e) / e * p
                net = gross - 2 * cost_bp / 1e4
                trades.append(dict(prod=gw["prod"].iloc[0], symbol=sym, wk=str(wk.start_time.date()),
                                   dirn=p, entry=e, exit=x, ret_net=net * 100, ret_gross=gross * 100,
                                   reason=why, bars_held=int(j - ei), atr_pct=atr / P0 * 100,
                                   week_open=P0))
            if not exits:
                diag.append(dict(prod=gw["prod"].iloc[0], wk=str(wk.start_time.date()), traded=0))
            else:
                diag.append(dict(prod=gw["prod"].iloc[0], wk=str(wk.start_time.date()), traded=1))
    T = pd.DataFrame(trades)
    return T, pd.DataFrame(diag)


def weekly_portfolio(T, weeks):
    """等权组合：每周把已触发品种的净收益等权平均（未触发 = 0 仓、不计入分母）。"""
    if len(T) == 0:
        return pd.Series(dtype=float)
    tw = T.groupby("wk")["ret_net"].agg(["mean", "count", "sum"])
    tw = tw.reindex([str(pd.Timestamp(x.start_time).date()) for x in weeks]).fillna(
        {"count": 0, "mean": 0.0, "sum": 0.0})
    return tw


def perf_w(r):
    r = pd.Series(r).dropna() / 100
    if len(r) < 3:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN_W
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    sd = r.std(ddof=1)
    return dict(weeks=int(len(r)), total=float((eq.iloc[-1] - 1) * 100), cagr=float(cagr * 100),
                vol=float(sd * np.sqrt(ANN_W) * 100), mdd=float(mdd * 100),
                calmar=float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
                sharpe=float(r.mean() / sd * np.sqrt(ANN_W)) if sd > 0 else float("nan"),
                win=float((r > 0).mean() * 100))


def main():
    say("[1/5] 载入 15m")
    w = load_panel()
    weeks = sorted(w["wk"].unique())
    say(f"  {len(w):,} 根 bar，{w['prod'].nunique()} 品种，{len(weeks)} 周（{weeks[0].start_time.date()} ~ {weeks[-1].end_time.date()}）")

    picks = dominant(w)
    say(f"  每周主导合约：{len(picks):,} 个（品种×周）")
    cov = picks.groupby("wk")["prod"].nunique()
    say(f"  每周有数据的品种数：首周 {cov.iloc[0]}，末周 {cov.iloc[-1]}，最多 {cov.max()}")

    say("[2/5] 主回测（k=1.0、只做多、回到开盘价平仓）")
    T, DG = backtest(w, picks, k=1.0, long_only=True, exit_mode="open")
    if len(T) == 0:
        say("  [警告] 无交易"); return
    say(f"  交易 {len(T)} 笔，覆盖 {T['prod'].nunique()} 个品种、{T['wk'].nunique()} 周")
    say(f"  胜率 {(T['ret_net']>0).mean()*100:.1f}%，均值 {T['ret_net'].mean():.3f}%，"
        f"出场原因 {T['reason'].value_counts().to_dict()}")

    full_weeks = [x for x in weeks if cov.get(x, 0) >= 20]     # 至少 20 个品种同周可比
    tw = weekly_portfolio(T, full_weeks)
    say(f"  可比周（≥20 品种）：{len(full_weeks)} 周；周均 {tw['mean'].mean():.3f}%")

    say("[3/5] 敏感性：k × 方向 × 出场")
    rows = []
    for k in (0.5, 1.0, 1.5, 2.0):
        for lo in (True, False):
            for em, re in (("open", True), ("open", False), ("hold", True)):
                Tk, _ = backtest(w, picks, k=k, long_only=lo, exit_mode=em, reenter=re)
                pk = weekly_portfolio(Tk, full_weeks)
                st = perf_w(pk["mean"])
                rows.append(dict(k=k, long_only=lo, exit=em, reenter=re, n=int(len(Tk)),
                                 trade_win=float((Tk["ret_net"] > 0).mean() * 100) if len(Tk) else np.nan,
                                 avg=float(Tk["ret_net"].mean()) if len(Tk) else np.nan, **st))
    SENS = pd.DataFrame(rows)
    SENS.to_csv(OUT / "wk15_sens.csv", index=False, encoding="utf-8-sig")
    say(SENS.round(2).to_string(index=False))

    say("[4/5] 分品种")
    by = T.groupby("prod").agg(n=("ret_net", "size"), win=("ret_net", lambda x: (x > 0).mean() * 100),
                               avg=("ret_net", "mean"), med=("ret_net", "median"),
                               worst=("ret_net", "min"), best=("ret_net", "max"),
                               stop_share=("reason", lambda x: (x == "回到开盘价").mean() * 100))
    by["sum"] = T.groupby("prod")["ret_net"].sum()
    by = by.sort_values("sum", ascending=False)
    by.to_csv(OUT / "wk15_byprod.csv", encoding="utf-8-sig")
    say(by.round(2).head(12).to_string())

    say("[4b] 四个主变体 + 成本敏感性")
    VAR = {
        "原始（只做多·回开盘价·可重进）": dict(k=1.0, long_only=True, exit_mode="open", reenter=True),
        "原始但不重进": dict(k=1.0, long_only=True, exit_mode="open", reenter=False),
        "不加止损（持到周五）": dict(k=1.0, long_only=True, exit_mode="hold", reenter=True),
        "双向 + 持到周五": dict(k=1.0, long_only=False, exit_mode="hold", reenter=True),
    }
    vres, vweek = {}, {}
    for nm, cfg in VAR.items():
        Tv, _ = backtest(w, picks, **cfg)
        pk = weekly_portfolio(Tv, full_weeks)
        st = perf_w(pk["mean"])
        st.update(n=int(len(Tv)), trade_win=float((Tv["ret_net"] > 0).mean() * 100),
                  avg=float(Tv["ret_net"].mean()), avg_win=float(Tv.loc[Tv["ret_net"] > 0, "ret_net"].mean()),
                  avg_loss=float(Tv.loc[Tv["ret_net"] <= 0, "ret_net"].mean()),
                  stop_share=float((Tv["reason"] == "回到开盘价").mean() * 100),
                  cfg=cfg)
        vres[nm] = st
        vweek[nm] = pk["mean"]
        say(f"  {nm:24s} n={st['n']:5d} 胜率 {st['trade_win']:5.1f}%  均值 {st['avg']:+.3f}%  "
            f"组合 {st['total']:+.2f}% / {len(pk)} 周  Calmar {st['calmar']:.2f}")

    # 成本敏感性（原始规则）
    cost_rows = []
    for cb in (0.0, 2.0, 5.0):
        Tc, _ = backtest(w, picks, k=1.0, long_only=True, exit_mode="open", reenter=True, cost_bp=cb)
        pk = weekly_portfolio(Tc, full_weeks)
        st = perf_w(pk["mean"])
        cost_rows.append(dict(cost_bp=cb, n=len(Tc), avg=float(Tc["ret_net"].mean()), **st))
    COST = pd.DataFrame(cost_rows)
    COST.to_csv(OUT / "wk15_cost.csv", index=False, encoding="utf-8-sig")
    say(COST.round(2).to_string(index=False))

    # 周收益的 t 值
    import math
    twm = tw["mean"]
    tstat = float(twm.mean() / (twm.std(ddof=1) / math.sqrt(len(twm))))

    # 基准：同期等权「买入持有」（每周所有有数据品种的 周开盘→周收盘）
    wm = w.merge(picks, on=["prod", "wk", "symbol"], how="inner")
    bh = wm.groupby(["prod", "wk"]).agg(o=("open", "first"), c=("close", "last"))
    bh["r"] = (bh["c"] / bh["o"] - 1) * 100
    bhw = bh["r"].unstack(0).mean(axis=1)
    bhw.index = [str(pd.Timestamp(x.start_time).date()) for x in bhw.index]
    bhw = bhw.reindex([str(pd.Timestamp(x.start_time).date()) for x in full_weeks]).dropna()
    BH = dict(weeks=int(len(bhw)), total=float(((1 + bhw / 100).prod() - 1) * 100),
              down=int((bhw < 0).sum()), up=int((bhw > 0).sum()), weekly=[float(x) for x in bhw])
    say(f"  基准 等权买入持有：{BH['weeks']} 周累计 {BH['total']:+.2f}%，跌 {BH['down']} 周 / 涨 {BH['up']} 周")

    say("[5/5] 落盘")
    T.to_csv(OUT / "wk15_trades.csv", index=False, encoding="utf-8-sig")
    DG.to_csv(OUT / "wk15_diag.csv", index=False, encoding="utf-8-sig")
    out = dict(weeks=[str(weeks[0].start_time.date()), str(weeks[-1].end_time.date()), len(weeks)],
               prods=int(w["prod"].nunique()), bars=int(len(w)),
               full_weeks=[str(pd.Timestamp(x.start_time).date()) for x in full_weeks],
               cov={str(pd.Timestamp(k.start_time).date()): int(v) for k, v in cov.items()},
               main=dict(n=int(len(T)), win=float((T["ret_net"] > 0).mean() * 100),
                         avg=float(T["ret_net"].mean()), med=float(T["ret_net"].median()),
                         stop_share=float((T["reason"] == "回到开盘价").mean() * 100),
                         reasons={k: int(v) for k, v in T["reason"].value_counts().items()},
                         port=perf_w(tw["mean"]), port_raw=[float(x) for x in tw["mean"]],
                         port_wk=list(tw.index)),
               sens=SENS.to_dict("records"),
               by=by.round(3).reset_index().to_dict("records"),
               variants={k: {kk: vv for kk, vv in v.items() if kk != "cfg"} for k, v in vres.items()},
               variant_cfg={k: v["cfg"] for k, v in vres.items()},
               cost=COST.to_dict("records"), tstat=tstat, bh=BH)
    pd.DataFrame(vweek).to_csv(OUT / "wk15_variant_weeks.csv", encoding="utf-8-sig")
    (OUT / "wk15_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    say(f"→ {OUT}")


if __name__ == "__main__":
    main()
