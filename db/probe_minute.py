"""短线动量/速率 探路实验（数据可得性 + 成本墙）

问题：现有 1 分钟数据能不能挖出短线动量/速率策略？
结论口径：所有收益折算成 **tick**（1 跳），并扣掉真实的 round-trip 成本，
          因为日内策略的生死线几乎总是成本，不是信号方向。

数据：db/tables/web_minute_{1,5,15}m.parquet（新浪，1m 4 天 / 5m 16 天 / 15m 46 天）
      合约规格：db/tables/products.parquet（mult / tick）

信号（每个都双方向测试：顺势 = +1，反转 = -1）
  1. mom_k       : 过去 k 根收益
  2. vel_k       : 过去 k 根收益 / (k 根内单根收益波动 × √k)  ——「速率」
  3. accel_2k    : 近 k 根收益 − 前 k 根收益              ——「加速度」

评估：非重叠采样（每 h 根取一次），前瞻 h 根。
      PnL_ticks = dir × (close[t+h] / close[t] − 1) × price / tick − cost_ticks

用法：
    .venv\\Scripts\\python.exe -m db.probe_minute
    .venv\\Scripts\\python.exe -m db.probe_minute --periods 5,15 --cost 2.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"


def load(per: int) -> pd.DataFrame:
    f = TABLES / f"web_minute_{per}m.parquet"
    if not f.exists():
        raise SystemExit(f"{f.name} 不存在，先跑 db.sina_minute")
    return pd.read_parquet(f).sort_values(["symbol", "datetime"])


def spec() -> pd.DataFrame:
    p = pd.read_parquet(TABLES / "products.parquet", columns=["prod", "mult", "tick", "exchange"])
    p["prod"] = p["prod"].str.upper()
    return p.set_index("prod")


def microstructure(d: pd.DataFrame, p: pd.DataFrame, per: int) -> pd.DataFrame:
    """每个合约的微观结构：跳数、零量占比、成本占波动比例。"""
    rows = []
    for sym, g in d.groupby("symbol"):
        prod = sym.rstrip("0123456789")
        if prod not in p.index:
            continue
        tick, mult = float(p.loc[prod, "tick"]), float(p.loc[prod, "mult"])
        c = g["close"].to_numpy()
        r = np.diff(c) / c[:-1]
        ticks = np.diff(c) / tick
        rng = (g["high"] - g["low"]) / tick
        rows.append({
            "symbol": sym, "period": per,
            "px": float(c[-1]), "tick_val": tick * mult,
            "n": len(g),
            "零量bar%": 100 * float((g["volume"] == 0).mean()),
            "中位量/bar": float(g["volume"].median()),
            "1bar_跳数_std": float(np.nanstd(ticks)),
            "典型振幅_跳": float(rng.median()),
            "1bar_波动%": 100 * float(np.nanstd(r) * 1e2),
            "lag1_自相关": float(pd.Series(r).autocorr(1)),
        })
    return pd.DataFrame(rows)


def signals(g: pd.DataFrame, ks: list[int]) -> dict[str, pd.Series]:
    c = g["close"]
    r1 = c.pct_change()
    out = {}
    for k in ks:
        rk = c.pct_change(k)
        out[f"mom_{k}"] = rk
        vol = r1.rolling(k).std() * np.sqrt(k)
        out[f"vel_{k}"] = rk / vol.replace(0, np.nan)
        out[f"accel_{k}"] = rk - c.pct_change(2 * k).shift(k)
    return out


def evaluate(d: pd.DataFrame, p: pd.DataFrame, ks: list[int], hs: list[int],
             cost: float) -> pd.DataFrame:
    """非重叠采样的组合级评估：所有合约一起汇总。"""
    recs = []
    for sym, g in d.groupby("symbol"):
        prod = sym.rstrip("0123456789")
        if prod not in p.index:
            continue
        tick = float(p.loc[prod, "tick"])
        close = g["close"].to_numpy()
        n = len(close)
        sig = signals(g, ks)
        for name, s in sig.items():
            arr = s.to_numpy()
            for h in hs:
                for direction, tag in ((1, "顺势"), (-1, "反转")):
                    pos = direction * np.sign(arr)
                    idx = np.arange(max(ks) * 2, n - h, h)  # 非重叠
                    idx = idx[np.isfinite(arr[idx]) & np.isfinite(pos[idx]) & (pos[idx] != 0)]
                    if len(idx) < 20:
                        continue
                    fwd = close[idx + h] / close[idx] - 1
                    gross_ticks = pos[idx] * fwd * close[idx] / tick
                    recs.append(pd.DataFrame({
                        "symbol": sym, "signal": name, "h": h, "方向": tag,
                        "per": g["period"].iloc[0], "gross": gross_ticks,
                    }))
    if not recs:
        return pd.DataFrame()
    e = pd.concat(recs, ignore_index=True)
    e["net"] = e["gross"] - cost
    agg = e.groupby(["per", "signal", "h", "方向"]).agg(
        n=("net", "size"),
        合约数=("symbol", "nunique"),
        毛_tick=("gross", "mean"), 净_tick=("net", "mean"),
        胜率=("net", lambda x: float((x > 0).mean())),
        t=("net", lambda x: float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if x.std(ddof=1) > 0 else 0),
    ).reset_index()
    agg["毛_tick"] = agg["毛_tick"].round(2)
    agg["净_tick"] = agg["净_tick"].round(2)
    agg["胜率"] = agg["胜率"].round(3)
    agg["t"] = agg["t"].round(1)
    return agg.sort_values(["per", "净_tick"], ascending=[True, False])


def per_symbol(d: pd.DataFrame, p: pd.DataFrame, cost: float) -> pd.DataFrame:
    """最直觉的一条：1 倍波动速率的顺势/反转，5m 与 15m。"""
    rows = []
    for sym, g in d.groupby("symbol"):
        prod = sym.rstrip("0123456789")
        if prod not in p.index:
            continue
        tick = float(p.loc[prod, "tick"])
        close = g["close"].to_numpy()
        r1 = g["close"].pct_change()
        for k, h, tag in ((3, 3, "5m速率顺势"), (3, 3, "5m速率反转"),
                          (4, 4, "15m速率顺势"), (4, 4, "15m速率反转")):
            pass
        for k, h in ((3, 3), (4, 4)):
            rk = g["close"].pct_change(k)
            vol = r1.rolling(k).std() * np.sqrt(k)
            z = (rk / vol.replace(0, np.nan)).to_numpy()
            dirn = 1 if g["period"].iloc[0] == 5 else 1
            for dsign, tag in ((1, "顺势"), (-1, "反转")):
                pos = dsign * np.sign(z)
                idx = np.arange(2 * k, len(close) - h, h)
                idx = idx[np.isfinite(z[idx]) & (pos[idx] != 0)]
                if len(idx) < 20:
                    continue
                fwd = close[idx + h] / close[idx] - 1
                net = pos[idx] * fwd * close[idx] / tick - cost
                rows.append({
                    "symbol": sym, "per": int(g["period"].iloc[0]), "k": k, "h": h,
                    "方向": tag, "n": len(net),
                    "净_tick": round(float(net.mean()), 2),
                    "t": round(float(net.mean() / net.std(ddof=1) * np.sqrt(len(net))), 1)
                    if net.std(ddof=1) > 0 else 0.0,
                })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", default="1,5,15")
    ap.add_argument("--cost", type=float, default=2.5,
                    help="往返成本（tick）：2 = 1跳滑点×2 边，另加 0.5 手续费")
    ap.add_argument("--ks", default="1,3,6,12")
    ap.add_argument("--hs", default="1,3,6,12")
    args = ap.parse_args()

    p = spec()
    ks = [int(x) for x in args.ks.split(",")]
    hs = [int(x) for x in args.hs.split(",")]
    pd.set_option("display.width", 220)

    micro, evals = [], []
    for per in [int(x) for x in args.periods.split(",")]:
        d = load(per)
        m = microstructure(d, p, per)
        micro.append(m)
        print(f"\n=== {per}m 微观结构（前 12，按 1bar 跳数 std） ===")
        print(m.sort_values("1bar_跳数_std", ascending=False).head(12).to_string(index=False))
        e = evaluate(d, p, ks, hs, args.cost)
        evals.append(e)
        print(f"\n=== {per}m 组合级：毛/净 tick（成本 {args.cost}）===")
        print(e.head(15).to_string(index=False))
        ps = per_symbol(d, p, args.cost)
        if len(ps):
            print(f"\n=== {per}m 速率(vol-normalized) 分品种：净 tick 最好/最差 5 ===")
            for kk in sorted(ps["k"].unique()):
                s = ps[ps.k == kk]
                print(f"  k={kk} 顺势最好:\n"
                      + s[s.方向 == "顺势"].nlargest(5, "净_tick").to_string(index=False))
                print(f"  k={kk} 反转最好:\n"
                      + s[s.方向 == "反转"].nlargest(5, "净_tick").to_string(index=False))

    outdir = ROOT / "报告归档_20261124_短线速率数据探路"
    outdir.mkdir(exist_ok=True)
    if micro:
        pd.concat(micro).to_csv(outdir / "微观结构.csv", index=False, encoding="utf-8-sig")
    if evals:
        pd.concat(evals).to_csv(outdir / "信号网格.csv", index=False, encoding="utf-8-sig")
    print(f"\n落盘：{outdir}")


if __name__ == "__main__":
    main()
