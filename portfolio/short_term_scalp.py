"""15 分钟「刮头皮」测试：bar 级别动量 / 反转（2026-12-06）。

为什么再加这一层
    高手的记录是「同一价位分批 5~8 笔、平均持仓 1 天、日内多次进出」，
    在 15 分钟粒度上对应「持有 1~4 根 bar」。前面测的是「首 30 分钟 → 收盘」，
    这里补上真正的「bar 级」动量/反转，看他的做法在我们的数据上是否成立。

口径
    信号：过去 k 根 bar 的收益符号（或 z 值）；持有 h 根 bar（h = 1/2/4）；
    成本：单边 3bp（15m 刮头皮滑点更贵），双边 6bp；
    只做日盘（09:00-15:00），不跨夜。
产出
    portfolio/out/stl/scalp.json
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
ANN = 244
COST = 0.0006


def say(*a):
    print(*a, flush=True)


def main() -> None:
    d = pd.read_parquet(BASE / "db/tables/futures_15m.parquet",
                        columns=["datetime", "prod", "symbol", "open", "high", "low", "close", "volume"])
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["date"] = d["datetime"].dt.normalize()
    d["hm"] = d["datetime"].dt.hour * 60 + d["datetime"].dt.minute
    d["prod"] = d["prod"].astype(str).str.upper()
    d["v"] = d["volume"].fillna(0)
    d = d[(d["hm"] >= 540) & (d["hm"] <= 900)]
    pick = d.groupby(["prod", "date", "symbol"])["v"].sum().reset_index()
    pick = pick.sort_values("v").groupby(["prod", "date"]).tail(1)
    d = d.merge(pick[["prod", "date", "symbol"]], on=["prod", "date", "symbol"])
    d = d.sort_values(["prod", "date", "hm"])
    say(f"[data] {len(d):,} 根 / 品种 {d['prod'].nunique()} / 天 {d['date'].nunique()}")

    rows = []
    for k in (1, 2, 4):
        for h in (1, 2, 4):
            for side in ("both", "long", "short"):
                pnl = []
                for (p, dt), g in d.groupby(["prod", "date"], sort=False):
                    c = g["close"].to_numpy(float)
                    if len(c) < k + h + 2:
                        continue
                    sig = np.sign(c[k:len(c) - h] / c[:len(c) - h - k] - 1)
                    fwd = c[k + h:] / c[k:len(c) - h] - 1
                    if len(sig) != len(fwd):
                        n = min(len(sig), len(fwd))
                        sig, fwd = sig[:n], fwd[:n]
                    s = sig.copy()
                    if side == "long":
                        s[s < 0] = 0
                    elif side == "short":
                        s[s > 0] = 0
                    r = s * fwd
                    r = r[np.isfinite(r)]
                    if len(r):
                        pnl.append(r.mean() - COST)
                if not pnl:
                    continue
                a = np.array(pnl)
                t = a.mean() / a.std(ddof=1) * np.sqrt(len(a)) if a.std() > 0 else 0.0
                rows.append(dict(k=k, hold=h, side=side, pairs=len(a),
                                 avg_bp=round(float(a.mean()) * 1e4, 2), t=round(float(t), 2),
                                 win=round(float((a > 0).mean() * 100), 1)))
                say(f"  动量 k={k} 持有 h={h} {side:5s}: n={len(a):5d} 均值 {rows[-1]['avg_bp']:+6.2f}bp "
                    f"t={rows[-1]['t']:+5.2f} 胜 {rows[-1]['win']:.0f}%")
    T = pd.DataFrame(rows).sort_values("t", ascending=False)
    T.to_csv(OUT / "scalp.csv", index=False, encoding="utf-8-sig")
    say(f"\n[前 8 名]\n{T.head(8).to_string(index=False)}")
    (OUT / "scalp.json").write_text(json.dumps(T.to_dict("records"), ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
