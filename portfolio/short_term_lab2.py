"""日内短线深挖（2026-12-06）：在「首 30 分钟动量」成立的基础上继续加料。

已确认（`portfolio/short_term_lab.py`）
    首 30 分钟动量 → 收盘：+3.43bp/笔、t=2.00、日 Sharpe 0.83；反转 −15bp（说明日内是动量）。

本脚本继续测
    ① 进场时点：09:30 / 10:00 / 10:30 / 11:00 / 13:00
    ② 出场：当日收盘 / **次日收盘**（≈ 高手「平均持仓 1 天」）
    ③ 止损：逆向 0.5×ATR(20 日) 触发即平
    ④ 趋势过滤：只在日线 MA20 同向时开仓
    ⑤ 分品种贡献（哪些品种真的动）
    ⑥ 组合口径：等权所有触发品种、目标 10% 波动，与现有五腿的相关
产出
    portfolio/out/stl/intraday2.json / intraday2_byprod.csv / intraday2_daily.csv
用法
    python -X utf8 -m portfolio.short_term_lab2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stl"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 244
COST = 0.0006          # 双边（含滑点）


def say(*a):
    print(*a, flush=True)


def perf(r) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 40:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                sharpe=cagr / vol if vol > 0 else np.nan,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan, days=len(r))


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(BASE / "db/tables/futures_15m.parquet")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["date"] = d["datetime"].dt.normalize()
    d["hm"] = d["datetime"].dt.hour * 60 + d["datetime"].dt.minute
    d["prod"] = d["prod"].astype(str).str.upper()
    d["v"] = d["volume"].fillna(0)
    day = d[(d["hm"] >= 540) & (d["hm"] <= 900)].copy()
    pick = day.groupby(["prod", "date", "symbol"])["v"].sum().reset_index()
    pick = pick.sort_values("v").groupby(["prod", "date"]).tail(1)
    day = day.merge(pick[["prod", "date", "symbol"]], on=["prod", "date", "symbol"])
    # 日线（给趋势过滤 / ATR）
    mc = pd.read_parquet(BASE / "db/tables/main_close.parquet", columns=["date", "prod", "adj_close"])
    mc["date"] = pd.to_datetime(mc["date"])
    mc["prod"] = mc["prod"].astype(str).str.upper()
    px = mc.pivot_table(index="date", columns="prod", values="adj_close", aggfunc="last").sort_index()
    lp = np.log(px.where(px > 0))
    # ⚠ 只用「昨日收盘及以前」的信息：MA20 / ATR / 收盘价全部 shift(1)
    atr = ((px.rolling(20).max() - px.rolling(20).min()) / px).shift(1)
    ma20 = px.rolling(20).mean().shift(1)
    prev_close = px.shift(1)
    return day.sort_values(["prod", "date", "hm"]), pd.DataFrame({"ma20": ma20.stack(), "atr": atr.stack(),
                                                                  "px": prev_close.stack()})


def run_variant(day: pd.DataFrame, dstat: pd.DataFrame, entry_hm=570, exit_next_day=False,
                stop_atr=0.0, trend_filter=False, side="both") -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    dates = sorted(day["date"].unique())
    for (p, dt), g in day.groupby(["prod", "date"]):
        g = g.sort_values("hm")
        pre = g[g["hm"] <= entry_hm]
        if len(pre) < 2:
            continue
        p0 = float(pre.iloc[0]["open"])
        p1 = float(pre.iloc[-1]["close"])
        if p0 <= 0 or p1 <= 0:
            continue
        s = np.sign(p1 / p0 - 1)
        if s == 0:
            continue
        if side == "long" and s < 0:
            continue
        if side == "short" and s > 0:
            continue
        if trend_filter:
            try:
                ma = dstat.loc[(dt, p), "ma20"]
                px0 = dstat.loc[(dt, p), "px"]
            except KeyError:
                continue
            if not np.isfinite(ma) or not np.isfinite(px0):
                continue
            if s > 0 and px0 < ma:
                continue
            if s < 0 and px0 > ma:
                continue
        entry = g[g["hm"] >= entry_hm]
        if entry.empty:
            continue
        e0 = float(entry.iloc[0]["open"])
        atr = dstat.loc[(dt, p), "atr"] if (dt, p) in dstat.index else np.nan
        sl = stop_atr * float(atr) if (stop_atr and np.isfinite(atr)) else 0.0
        exit_px, why = None, "close"
        for _, b in entry.iterrows():
            if sl > 0:
                if s > 0 and float(b["low"]) <= e0 * (1 - sl):
                    exit_px, why = e0 * (1 - sl), "stop"
                    break
                if s < 0 and float(b["high"]) >= e0 * (1 + sl):
                    exit_px, why = e0 * (1 + sl), "stop"
                    break
        if exit_px is None:
            exit_px = float(g.iloc[-1]["close"])
            if exit_next_day:
                i = dates.index(dt)
                if i + 1 < len(dates):
                    g2 = day[(day["prod"] == p) & (day["date"] == dates[i + 1])].sort_values("hm")
                    if not g2.empty:
                        exit_px = float(g2.iloc[-1]["close"])
                        why = "next_close"
        r = s * (exit_px / e0 - 1) - COST
        rows.append(dict(prod=p, date=dt, side=int(s), ret=r, why=why))
    return pd.DataFrame(rows)


def main() -> None:
    day, dstat = load()
    out, trades_all = {}, {}
    say(f"[data] 15m 日盘 {len(day):,} 根 / 品种 {day['prod'].nunique()} / 交易日 {day['date'].nunique()}")

    cfgs = [("基准 30min 动量→收盘", dict()),
            ("进场提前到 10:00", dict(entry_hm=600)),
            ("进场延后到 11:00", dict(entry_hm=660)),
            ("进场延后到 13:00", dict(entry_hm=780)),
            ("持到次日收盘（≈1 天）", dict(exit_next_day=True)),
            ("止损 0.5×ATR", dict(stop_atr=0.5)),
            ("止损 0.3×ATR", dict(stop_atr=0.3)),
            ("趋势过滤（MA20 同向）", dict(trend_filter=True)),
            ("只做多", dict(side="long")),
            ("只做空", dict(side="short")),
            ("趋势过滤 + 止损 0.5ATR", dict(trend_filter=True, stop_atr=0.5))]
    for nm, kw in cfgs:
        T = run_variant(day, dstat, **kw)
        if T.empty:
            continue
        daily = T.groupby("date")["ret"].mean()
        p = perf(daily)
        out[nm] = dict(n=len(T), win=round(float((T.ret > 0).mean() * 100), 1),
                       avg_bp=round(float(T.ret.mean()) * 1e4, 2),
                       t=round(float(T.ret.mean() / T.ret.std(ddof=1) * np.sqrt(len(T))), 2),
                       **{k: round(v, 2) for k, v in p.items()})
        trades_all[nm] = T
        say(f"  {nm:24s} n={len(T):5d} 胜 {out[nm]['win']:4.1f}% 均值 {out[nm]['avg_bp']:+6.2f}bp "
            f"t={out[nm]['t']:+5.2f} | 日频 年化 {p.get('cagr', 0):6.2f}% MDD {p.get('mdd', 0):6.2f}% "
            f"Sharpe {p.get('sharpe', 0):+.2f}")

    best = max(out, key=lambda k: out[k].get("sharpe") or -9)
    say(f"\n[最佳] {best}")
    T = trades_all[best]
    byp = T.groupby("prod")["ret"].agg(["count", "mean"]).assign(
        mean_bp=lambda x: x["mean"] * 1e4).sort_values("mean_bp", ascending=False)
    byp.to_csv(OUT / "intraday2_byprod.csv", encoding="utf-8-sig")

    # 组合口径 + 与现有腿相关
    daily = T.groupby("date")["ret"].mean()
    vol = daily.rolling(60, min_periods=30).std() * np.sqrt(ANN)
    k = (0.10 / vol).shift(1).clip(0.1, 20).fillna(0)
    leg = daily * k
    leg.to_frame("st_intraday").to_csv(OUT / "intraday2_daily.csv", encoding="utf-8-sig")
    L = pd.read_parquet(BASE / "portfolio" / "out" / "legs5_all.parquet")
    L.index = pd.to_datetime(L.index)
    corr = {c: round(float(leg.reindex(L.index).corr(L[c])), 3) for c in L.columns}
    out["_meta"] = dict(best=best, leg10=perf(leg), corr_with_legs=corr,
                        products=int(T["prod"].nunique()), days=int(daily.size),
                        top10=byp.head(10).reset_index().to_dict("records"),
                        bottom5=byp.tail(5).reset_index().to_dict("records"))
    say(f"\n[组合口径] 10% 波动目标：{json.dumps(perf(leg), ensure_ascii=False)}")
    say(f"[与现有腿相关] {corr}")
    (OUT / "intraday2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    say(f"\n分品种前 10：\n{byp.head(10).round(2).to_string()}")
    say(f"-> {OUT/'intraday2.json'}")


if __name__ == "__main__":
    main()
