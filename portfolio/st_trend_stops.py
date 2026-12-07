"""短线带止损止盈的策略搜索（2026-12-06）。

目标（用户要求）：**双向**、**带止损止盈**、**胜率/盈亏比都要看得过去**、**长期稳定**。

数据：`db/raw/fut_sina_daily.parquet`（87 个品种、2005-2026 日线 OHLC）+ 主力连续
（未做换月调整：短线持仓 ≤20 天，影响有限，报告里注明）。

入场（t 日收盘算信号，t+1 开盘进；多空对称）
    DC20 / DC55        收盘突破过去 20/55 日最高（低）点
    MACross            10 日均线上穿/下穿 30 日均线
    MOM20              20 日动量 >0 且价在 MA50 上（多）/反之（空）
    PULLBACK           价在 MA50 上、当日最低触及 MA10 后收回（多）
    SQUEEZE            7 日振幅创 20 日新低后突破前一日高点（双向）

出场（任一先到）
    止损 k×ATR20（k=1.0/1.5/2.0）
    止盈 m×止损距离（m=1.5/2.0/3.0，即 1.5R/2R/3R）
    时间止损 H 日（10/20 日）后按收盘平
    成本：单边 2bp（双边 4bp）
产出
    portfolio/out/stx/{stage1.csv, stage2.csv, best_trades.csv, stats.json}
用法
    python -X utf8 -m portfolio.st_trend_stops
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 252
COST = 0.0002


def say(*a):
    print(*a, flush=True)


def load() -> dict:
    d = pd.read_parquet(BASE / "db/raw/fut_sina_daily.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    d = d.drop_duplicates(["prod", "date"]).sort_values(["prod", "date"])
    out = {}
    for p, g in d.groupby("prod"):
        g = g.set_index("date")
        if len(g) < 400:
            continue
        out[p] = dict(o=g["open"].to_numpy(float), h=g["high"].to_numpy(float),
                      l=g["low"].to_numpy(float), c=g["close"].to_numpy(float),
                      v=g["volume"].to_numpy(float), idx=g.index)
    return out


def signals(a: dict, p: str) -> dict:
    c, h, l = a["c"], a["h"], a["l"]
    n = len(c)
    s = pd.DataFrame(index=a["idx"])
    s["close"] = c
    s["ma10"] = pd.Series(c).rolling(10).mean().to_numpy()
    s["ma30"] = pd.Series(c).rolling(30).mean().to_numpy()
    s["ma50"] = pd.Series(c).rolling(50).mean().to_numpy()
    s["atr"] = pd.Series((pd.Series(h).rolling(20).max() - pd.Series(l).rolling(20).min())).to_numpy() / c
    s["dc20u"] = c > pd.Series(h).rolling(20).max().shift(1).to_numpy()
    s["dc20d"] = c < pd.Series(l).rolling(20).min().shift(1).to_numpy()
    s["dc55u"] = c > pd.Series(h).rolling(55).max().shift(1).to_numpy()
    s["dc55d"] = c < pd.Series(l).rolling(55).min().shift(1).to_numpy()
    s["x_up"] = (s["ma10"] > s["ma30"]) & (s["ma10"].shift(1) <= s["ma30"].shift(1))
    s["x_dn"] = (s["ma10"] < s["ma30"]) & (s["ma10"].shift(1) >= s["ma30"].shift(1))
    mom20 = c / pd.Series(c).shift(20).to_numpy() - 1
    s["mom_up"] = (mom20 > 0) & (c > s["ma50"])
    s["mom_dn"] = (mom20 < 0) & (c < s["ma50"])
    rng7 = (pd.Series(h).rolling(7).max() - pd.Series(l).rolling(7).min()) / pd.Series(c)
    s["sq"] = rng7 < rng7.rolling(20).min().shift(1) * 1.05
    s["pb"] = (c > s["ma50"]) & (l <= s["ma10"]) & (c > s["ma10"])
    return s


ENTRIES = {
    "DC20": ("dc20u", "dc20d"),
    "DC55": ("dc55u", "dc55d"),
    "MACross": ("x_up", "x_dn"),
    "MOM20": ("mom_up", "mom_dn"),
    "PULLBACK": ("pb", None),
    "SQUEEZE": ("dc20u", "dc20d"),
}


def simulate(a: dict, s: pd.DataFrame, ent: str, k=1.5, m=2.0, H=20):
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    lu, ld = ENTRIES[ent]
    up = s[lu].fillna(False).to_numpy() if lu else np.zeros(len(c), bool)
    dn = s[ld].fillna(False).to_numpy() if ld else np.zeros(len(c), bool)
    if ent == "SQUEEZE":
        up = up & s["sq"].fillna(False).to_numpy()
        dn = dn & s["sq"].fillna(False).to_numpy()
    atr = s["atr"].to_numpy()
    n = len(c)
    trades = []
    for i in range(60, n - 2):
        for side, hit in ((1, up[i]), (-1, dn[i])):
            if not hit:
                continue
            e = i + 1
            if not np.isfinite(o[e]) or o[e] <= 0 or not np.isfinite(atr[i]) or atr[i] <= 0:
                continue
            entry = o[e]
            d = k * atr[i] * entry
            stop = entry - side * d
            target = entry + side * m * d
            j2 = min(e + H, n - 1)
            seg_l = l[e + 1:j2 + 1]
            seg_h = h[e + 1:j2 + 1]
            if len(seg_l) == 0:
                continue
            if side > 0:
                hs = np.where(seg_l <= stop)[0]
                ht = np.where(seg_h >= target)[0]
            else:
                hs = np.where(seg_h >= stop)[0]
                ht = np.where(seg_l <= target)[0]
            i_s = hs[0] if len(hs) else 10 ** 6
            i_t = ht[0] if len(ht) else 10 ** 6
            if i_s == i_t == 10 ** 6:
                exit_px, why, jx = c[j2], "time", j2
            elif i_s <= i_t:
                exit_px, why, jx = stop, "stop", e + 1 + i_s
            else:
                exit_px, why, jx = target, "target", e + 1 + i_t
            r_gross = side * (exit_px - entry) / d
            r = r_gross - COST * (entry / d) * 2
            trades.append(dict(prod=None, entry_date=s.index[e], exit_date=s.index[jx],
                               side=side, r=r, why=why, days=jx - e,
                               px_in=entry, stop_dist=d))
    return trades


def stats(R: pd.Series, years: float) -> dict:
    R = R.dropna()
    if len(R) < 30:
        return {}
    wins, losses = R[R > 0], R[R <= 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan
    return dict(trades=int(len(R)), per_year=round(len(R) / years, 1),
                win=round(float((R > 0).mean() * 100), 1),
                avg_win=round(float(wins.mean()), 2) if len(wins) else 0,
                avg_loss=round(float(losses.mean()), 2) if len(losses) else 0,
                payoff=round(float(wins.mean() / abs(losses.mean())), 2) if len(wins) and len(losses) else np.nan,
                profit_factor=round(float(pf), 2), expectancy=round(float(R.mean()), 3),
                med_days=float(pd.Series(R.index).size and 0) or 0)


def main() -> None:
    data = load()
    say(f"[data] {len(data)} 个品种 / {sum(len(a['c']) for a in data.values()):,} 根日线")
    SIG = {p: signals(a, p) for p, a in data.items()}

    # 阶段 1：固定风控，比 6 种入场
    rows1, allR = [], {}
    for ent in ENTRIES:
        Rs, days = [], []
        for p, a in data.items():
            t = simulate(a, SIG[p], ent, k=1.5, m=2.0, H=20)
            for x in t:
                x["prod"] = p
            Rs += t
            days += [x["days"] for x in t]
        T = pd.DataFrame(Rs)
        if T.empty:
            continue
        years = 21.0
        st = stats(T["r"], years)
        st.update(dict(entry=ent, k=1.5, m=2.0, H=20, avg_days=round(float(np.mean(days)), 1)))
        rows1.append(st)
        allR[ent] = T
        say(f"  {ent:9s} 笔 {st['trades']:6d} ({st['per_year']:5.1f}/年) 胜率 {st['win']:5.1f}% "
            f"盈亏比 {st['payoff']:4.2f} PF {st['profit_factor']:4.2f} 期望 {st['expectancy']:+.3f}R "
            f"平均持有 {st['avg_days']:.1f} 天")
    S1 = pd.DataFrame(rows1).sort_values("expectancy", ascending=False)
    S1.to_csv(OUT / "stage1.csv", index=False, encoding="utf-8-sig")
    allR[S1.iloc[0]["entry"]].to_csv(OUT / "stage1_best_trades.csv", index=False, encoding="utf-8-sig")
    say(f"\n阶段1 最佳入场：{S1.iloc[0]['entry']}（期望 {S1.iloc[0]['expectancy']:+.3f}R）")

    # 阶段 2：对前 2 名入场扫 止损×止盈×持有
    rows2 = []
    best2 = S1["entry"].head(2).tolist()
    for ent in best2:
        for k in (1.0, 1.5, 2.0):
            for m in (1.5, 2.0, 3.0):
                for H in (10, 20, 40):
                    Rs, days = [], []
                    for p, a in data.items():
                        t = simulate(a, SIG[p], ent, k=k, m=m, H=H)
                        Rs += t
                        days += [x["days"] for x in t]
                    if len(Rs) < 100:
                        continue
                    T = pd.DataFrame(Rs)
                    st = stats(T["r"], 21.0)
                    st.update(dict(entry=ent, k=k, m=m, H=H, avg_days=round(float(np.mean(days)), 1)))
                    rows2.append(st)
                    say(f"  {ent:9s} k={k} m={m} H={H:2d}: 笔 {st['trades']:6d} 胜 {st['win']:5.1f}% "
                        f"盈亏比 {st['payoff']:4.2f} PF {st['profit_factor']:4.2f} 期望 {st['expectancy']:+.3f}R")
    S2 = pd.DataFrame(rows2).sort_values("expectancy", ascending=False)
    S2.to_csv(OUT / "stage2.csv", index=False, encoding="utf-8-sig")
    say(f"\n阶段2 前 8：\n{S2.head(8).to_string(index=False)}")
    (OUT / "stats.json").write_text(json.dumps(dict(stage1=S1.to_dict("records"),
                                                    stage2=S2.to_dict("records")),
                                               ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT}")


if __name__ == "__main__":
    main()
