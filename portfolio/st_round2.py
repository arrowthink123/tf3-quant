"""短线「带止损止盈」策略的第二轮：加做空镜像 + 组合净值 + 逐年（2026-12-06）。

第一轮（`portfolio.st_trend_stops`）结论：PULLBACK（价在 MA50 上、回调到 MA10 后收回）
+ 止损 1.0×ATR + 止盈 3R 的期望最好（+0.097R/笔、盈亏比 1.49、PF 1.26），但它是**只做多**。

本轮
    ① 加反向 PULLBACK（价在 MA50 下、反弹到 MA10 后收回 → 做空），做真正的双向；
    ② 对候选配置做**组合净值**（每笔风险 1% 权益、最多 8 个同时持仓、逐日盯市）；
    ③ 逐年、逐品种、连续亏损段；并与「只做多」对照。
产出
    portfolio/out/stx/round2_*.csv|json
用法
    python -X utf8 -m portfolio.st_round2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portfolio.st_trend_stops import load, signals, simulate  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
ANN = 252
RISK = 0.01            # 每笔风险 1% 权益
MAXPOS = 30


def say(*a):
    print(*a, flush=True)


def add_short_pullback(s: pd.DataFrame, a: dict) -> pd.DataFrame:
    s = s.copy()
    hi = pd.Series(a["h"], index=s.index)
    s["pb_s"] = (s["close"] < s["ma50"]) & (hi >= s["ma10"]) & (s["close"] < s["ma10"])
    # 趋势过滤：加一条 MA200
    ma200 = pd.Series(a["c"]).rolling(200).mean().to_numpy()
    s["ma200"] = ma200
    s["pb_t"] = s["pb"] & (s["close"] > pd.Series(ma200, index=s.index))
    # 波动过滤：ATR% 低于过去 120 日中位数（不接「大波动」的刀）
    s["pb_v"] = s["pb"] & (s["atr"] < s["atr"].rolling(120).median())
    s["pb_sv"] = s["pb_s"] & (s["atr"] < s["atr"].rolling(120).median())
    return s


def trades_for(data, SIG, ent, k, m, H):
    """返回逐笔（带逐日盯市路径）。"""
    out = []
    for p, a in data.items():
        s = SIG[p]
        lu, ld = ent
        up = s[lu].fillna(False).to_numpy() if lu else np.zeros(len(a["c"]), bool)
        dn = s[ld].fillna(False).to_numpy() if ld else np.zeros(len(a["c"]), bool)
        atr = s["atr"].to_numpy()
        o, h, l, c = a["o"], a["h"], a["l"], a["c"]
        n = len(c)
        for i in range(60, n - 2):
            for side, hit in ((1, up[i]), (-1, dn[i])):
                if not hit:
                    continue
                e = i + 1
                if not np.isfinite(o[e]) or o[e] <= 0 or not np.isfinite(atr[i]) or atr[i] <= 0:
                    continue
                entry = o[e]
                d = k * atr[i] * entry
                stop, target = entry - side * d, entry + side * m * d
                j2 = min(e + H, n - 1)
                seg_l, seg_h = l[e + 1:j2 + 1], h[e + 1:j2 + 1]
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
                    jx, why = j2, "time"
                elif i_s <= i_t:
                    jx, why = e + 1 + int(i_s), "stop"
                else:
                    jx, why = e + 1 + int(i_t), "target"
                px = c[jx] if why == "time" else (stop if why == "stop" else target)
                r = side * (px - entry) / d - 0.0004 * (entry / d)
                path = side * (c[e:jx + 1] - entry) / d
                out.append(dict(prod=p, side=side, i_in=e, i_out=jx, r=r, why=why,
                                days=jx - e, d0=s.index[e], d1=s.index[jx],
                                path=path, dates=s.index[e:jx + 1]))
    return out


def equity(trades, all_dates) -> tuple[pd.Series, int]:
    """每笔风险 1% 权益、最多 30 个同时持仓、逐日盯市。

    修 2026-12-06 的 bug：原来用 `t["i_in"]`（品种内索引）当「全局日历位置」，
    跨品种会错位。现在统一用交易的进出场日期 d0/d1 映射到全局日历。
    """
    cal = pd.DatetimeIndex(all_dates)
    pnl = pd.Series(0.0, index=cal)
    open_cnt = pd.Series(0, index=cal)
    tr = sorted(trades, key=lambda x: x["d0"])
    taken = []
    for t in tr:
        i = cal.get_indexer([t["d0"]])[0]
        j = cal.get_indexer([t["d1"]])[0]
        if i < 0 or j < 0:
            continue
        if open_cnt.iloc[i] >= MAXPOS:
            continue
        taken.append((t, i, j))
        open_cnt.iloc[i:j + 1] += 1
    for t, i, j in taken:
        path = t["path"]
        d = np.diff(np.concatenate([[0.0], path]))[:j - i + 1]
        pnl.iloc[i:i + len(d)] += d * RISK
    return pnl, len(taken)


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ANN))
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                sharpe=cagr / vol if vol > 0 else np.nan,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
                win_year=float((yr > 0).mean() * 100),
                yearly={int(k): round(float(v) * 100, 2) for k, v in yr.items()}, days=len(r))


def main() -> None:
    data = load()
    SIG = {p: add_short_pullback(signals(a, p), a) for p, a in data.items()}
    all_dates = pd.DatetimeIndex(sorted(set().union(*[a["idx"] for a in data.values()])))
    say(f"[data] {len(data)} 品种 / 日历 {len(all_dates)} 天")

    cfgs = [("A 只做多 PULLBACK k1.0 m3 H20", ("pb", None), 1.0, 3.0, 20),
            ("B 只做多 PULLBACK k1.0 m3 H40", ("pb", None), 1.0, 3.0, 40),
            ("C 双向 PULLBACK k1.0 m3 H20", ("pb", "pb_s"), 1.0, 3.0, 20),
            ("D 双向 PULLBACK k1.5 m2 H20", ("pb", "pb_s"), 1.5, 2.0, 20),
            ("E 双向 PULLBACK k1.0 m2 H10", ("pb", "pb_s"), 1.0, 2.0, 10),
            ("F 双向 DC20 k1.5 m2 H20", ("dc20u", "dc20d"), 1.5, 2.0, 20),
            ("G 只做多+MA200 k1.0 m3 H20", ("pb_t", None), 1.0, 3.0, 20),
            ("H 只做多+低波动 k1.0 m3 H20", ("pb_v", None), 1.0, 3.0, 20),
            ("I 双向+低波动 k1.5 m2 H20", ("pb_v", "pb_sv"), 1.5, 2.0, 20)]
    res = {}
    for nm, ent, k, m, H in cfgs:
        T = trades_for(data, SIG, ent, k, m, H)
        if not T:
            continue
        R = pd.Series([t["r"] for t in T])
        wins, losses = R[R > 0], R[R <= 0]
        pnl, n_taken = equity(T, all_dates)
        p = perf(pnl)
        side_break = {}
        for sd in (1, -1):
            rs = pd.Series([t["r"] for t in T if t["side"] == sd])
            if len(rs):
                side_break["long" if sd > 0 else "short"] = dict(
                    n=int(len(rs)), win=round(float((rs > 0).mean() * 100), 1),
                    exp=round(float(rs.mean()), 3))
        res[nm] = dict(trades=len(T), taken=n_taken,
                       win=round(float((R > 0).mean() * 100), 1),
                       avg_win=round(float(wins.mean()), 2), avg_loss=round(float(losses.mean()), 2),
                       payoff=round(float(wins.mean() / abs(losses.mean())), 2),
                       profit_factor=round(float(wins.sum() / abs(losses.sum())), 2),
                       expectancy=round(float(R.mean()), 3),
                       avg_days=round(float(np.mean([t["days"] for t in T])), 1),
                       sides=side_break, **{kk: round(vv, 3) if isinstance(vv, float) else vv
                                            for kk, vv in p.items() if kk != "yearly"},
                       yearly=p["yearly"])
        say(f"[{nm}] 笔 {len(T):6d}（取 {n_taken}）胜 {res[nm]['win']:4.1f}% 盈亏比 {res[nm]['payoff']:.2f} "
            f"PF {res[nm]['profit_factor']:.2f} 期望 {res[nm]['expectancy']:+.3f}R 均持 {res[nm]['avg_days']:.0f} 天 "
            f"| 组合年化 {p['cagr']:5.2f}% 波动 {p['vol']:5.2f}% MDD {p['mdd']:6.2f}% Sharpe {p['sharpe']:4.2f} "
            f"赢年 {p['win_year']:.0f}%")
        pd.DataFrame([{k: v for k, v in t.items() if k not in ("path", "dates")} for t in T]) \
            .to_csv(OUT / f"round2_{nm.split()[0]}_trades.csv", index=False, encoding="utf-8-sig")
        if nm.startswith("C"):
            pnl.to_frame("ret").to_csv(OUT / "round2_C_daily.csv", encoding="utf-8-sig")
            byp = pd.DataFrame([{"prod": t["prod"], "r": t["r"]} for t in T]).groupby("prod")["r"].agg(
                ["count", "mean"]).sort_values("mean", ascending=False)
            byp.to_csv(OUT / "round2_C_byprod.csv", encoding="utf-8-sig")

    (OUT / "round2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {OUT/'round2.json'}")


if __name__ == "__main__":
    main()
