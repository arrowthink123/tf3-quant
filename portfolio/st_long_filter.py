"""G（只做多）的「什么时候可以做多」过滤器测试（2026-12-06）。

G 原本只用「价在 MA200 之上」一条；这里测 8 种「做多判断依据」，看哪一条真的有用：
    T1  close > MA200（原版）
    T2  T1 + MA200 本身在上升（20 日）
    T3  MA50 > MA200 且 close > MA50（均线多头排列）
    T4  T1 + ATR% 低于过去 120 日中位数（不在恐慌波动里接刀）
    T5  T1 + 不追高（close < MA50 × 1.12）
    T6  T2 + T4 + T5（三条一起）
    T7  T1 + 20 日动量在「当天所有品种」里排前 50%（只买强的）
    T8  T3 + T4（排列 + 不在恐慌里）
入场仍是「MA50 之上回调到 MA10 又收回」，止损 1×ATR、止盈 3R、最多 20 天。

产出
    portfolio/out/stx/filters.csv / filters.json
用法
    python -X utf8 -m portfolio.st_long_filter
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
from portfolio.st_round2 import equity, perf  # noqa: E402

OUT = BASE / "portfolio" / "out" / "stx"
ANN = 252


def say(*a):
    print(*a, flush=True)


def build(data: dict) -> tuple[dict, pd.DataFrame]:
    SIG, mom = {}, {}
    for p, a in data.items():
        s = signals(a, p)
        c = pd.Series(a["c"], index=s.index)
        ma200 = c.rolling(200).mean()
        ma50 = s["ma50"]
        atr = s["atr"]
        s["ma200"] = ma200
        base = s["pb"].fillna(False)
        t1 = base & (c > ma200)
        t2 = t1 & (ma200 > ma200.shift(20))
        t3 = base & (ma50 > ma200) & (c > ma50)
        t4 = t1 & (atr < atr.rolling(120).median())
        t5 = t1 & (c < ma50 * 1.12)
        t6 = t2 & (atr < atr.rolling(120).median()) & (c < ma50 * 1.12)
        t8 = t3 & (atr < atr.rolling(120).median())
        for nm, ser in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6), ("T8", t8)):
            s[nm] = ser.fillna(False)
        SIG[p] = s
        mom[p] = (c / c.shift(20) - 1)
    M = pd.DataFrame(mom).sort_index()
    rank = M.rank(axis=1, pct=True)
    for p in SIG:
        t7 = SIG[p]["T1"] & (rank[p].reindex(SIG[p].index) > 0.5).fillna(False)
        SIG[p]["T7"] = t7
    return SIG, rank


def trades_mask(data, SIG, col, k=1.0, m=3.0, H=20):
    """用「多头信号布尔列」逐笔模拟（带逐日盯市路径，供 equity 用）。"""
    out = []
    for p, a in data.items():
        s = SIG[p]
        mask = s[col].fillna(False).to_numpy()
        atr = s["atr"].to_numpy()
        o, h, l, c = a["o"], a["h"], a["l"], a["c"]
        n = len(c)
        for i in range(60, n - 2):
            if not mask[i]:
                continue
            e = i + 1
            if not np.isfinite(o[e]) or o[e] <= 0 or not np.isfinite(atr[i]) or atr[i] <= 0:
                continue
            entry = o[e]
            d = k * atr[i] * entry
            stop, target = entry - d, entry + m * d
            j2 = min(e + H, n - 1)
            seg_l, seg_h = l[e + 1:j2 + 1], h[e + 1:j2 + 1]
            if len(seg_l) == 0:
                continue
            hs = np.where(seg_l <= stop)[0]
            ht = np.where(seg_h >= target)[0]
            i_s = hs[0] if len(hs) else 10 ** 6
            i_t = ht[0] if len(ht) else 10 ** 6
            if i_s == i_t == 10 ** 6:
                jx, why = j2, "time"
            elif i_s <= i_t:
                jx, why = e + 1 + int(i_s), "stop"
            else:
                jx, why = e + 1 + int(i_t), "target"
            px = c[jx] if why == "time" else (stop if why == "stop" else target)
            r = (px - entry) / d - 0.0004 * (entry / d)
            path = (c[e:jx + 1] - entry) / d
            out.append(dict(prod=p, side=1, i_in=e, i_out=jx, r=r, why=why, days=jx - e,
                            path=path, d0=s.index[e], d1=s.index[jx]))
    return out


def main() -> None:
    data = load()
    SIG, rank = build(data)
    say(f"[data] 品种 {len(data)} / 日历 {len(set().union(*[a['idx'] for a in data.values()]))} 天")

    rows = []
    for nm in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        T = trades_mask(data, SIG, nm, k=1.0, m=3.0, H=20)
        if len(T) < 50:
            continue
        R = pd.Series([x["r"] for x in T])
        wins, losses = R[R > 0], R[R <= 0]
        pnl, n_taken = equity(T, pd.DatetimeIndex(sorted(set().union(*[a["idx"] for a in data.values()]))))
        vol = pnl.rolling(120, min_periods=60).std() * np.sqrt(ANN)
        kk = (0.10 / vol).shift(1).clip(0.05, 8).fillna(0)
        leg = (pnl * kk).dropna()
        p = perf(leg)
        rows.append(dict(filter=nm, trades=len(T), taken=n_taken,
                          win=round(float((R > 0).mean() * 100), 1),
                          payoff=round(float(wins.mean() / abs(losses.mean())), 2),
                          pf=round(float(wins.sum() / abs(losses.sum())), 2),
                          exp=round(float(R.mean()), 3),
                          days=round(float(np.mean([x["days"] for x in T])), 1),
                          cagr=round(p["cagr"], 2), mdd=round(p["mdd"], 2),
                          sharpe=round(p["sharpe"], 2), win_year=round(p["win_year"], 0),
                          yearly=p["yearly"]))
        say(f"  {nm}: 笔 {len(T):6d} 胜 {rows[-1]['win']:5.1f}% 盈亏比 {rows[-1]['payoff']:.2f} "
            f"PF {rows[-1]['pf']:.2f} 期望 {rows[-1]['exp']:+.3f}R 均持 {rows[-1]['days']:.0f} 天 | "
            f"10%波动 → 年化 {p['cagr']:5.2f}% MDD {p['mdd']:6.2f}% Sharpe {p['sharpe']:4.2f} 赢年 {p['win_year']:.0f}%")
        pd.DataFrame(T).to_csv(OUT / f"filter_{nm}_trades.csv", index=False, encoding="utf-8-sig")
    D = pd.DataFrame(rows).sort_values("exp", ascending=False)
    D.to_csv(OUT / "filters.csv", index=False, encoding="utf-8-sig")
    (OUT / "filters.json").write_text(json.dumps(D.to_dict("records"), ensure_ascii=False, indent=1), "utf-8")
    say(f"\n{D[['filter','trades','win','payoff','pf','exp','cagr','mdd','sharpe','win_year']].to_string(index=False)}")
    say(f"-> {OUT/'filters.csv'}")


if __name__ == "__main__":
    main()
