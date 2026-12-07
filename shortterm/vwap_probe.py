"""VWAP 动量深挖（1m）：唯一「毛收益 > 成本」的一族，值得单独验一遍

背景
----
`shortterm.momo_suite` 里 28 组策略全部净亏，只有 **VWAP 偏离动量**（价格站在当日 VWAP 上方做多、
下方做空，带 σ 死区）做到毛 82 bp/日 > 成本 63 bp/日、净 +19 bp/日、75% 合约为正 ——
但合约间 t 只有 0.38，且只有 6 个交易日。本脚本专门做压力测试：

1. 死区带宽 band ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}
2. 最短持仓 min_hold ∈ {0, 5, 15} 根（抑制来回翻）
3. 成本 1.5 / 2.5 / 4.0 tick（做市 vs 追价）
4. 逐日、逐合约、逐交易所分布
5. 收盘强平（不留隔夜）

用法
----
    .venv\\Scripts\\python.exe -m shortterm.vwap_probe
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .data import specs
from .momo_suite import load


from .momo_suite import vwap_pos  # noqa: E402  统一实现，避免两份代码不一致


def evaluate(g: pd.DataFrame, band: float, min_hold: int, cost_ticks: float,
             tick: float, flat_close: bool = True) -> pd.DataFrame:
    c = np.asarray(g["_c"], dtype=float)
    v = np.asarray(g["_v"], dtype=float)
    day = np.asarray(g["_day"])
    pos = vwap_pos(c, v, day, band, min_hold)
    if flat_close:  # 每日最后一根收盘强平（不留隔夜）
        for d in pd.unique(day):
            idx = np.flatnonzero(day == d)
            pos[idx[-1]] = 0
    ret = np.concatenate([[0.0], np.diff(c) / c[:-1]])
    # ★ 前视修正：t 根收盘算出的信号，只能吃 t+1 根收益
    pos_lag = np.concatenate([[0.0], pos[:-1]])
    flips = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cb = cost_ticks * tick / c * 1e4
    rows = []
    for d in pd.unique(day):
        m = day == d
        if m.sum() < 30:
            continue
        rows.append({
            "symbol": g["symbol"].iloc[0], "prod": g["prod"].iloc[0], "day": str(d),
            "gross_bp": float((pos_lag[m] * ret[m] * 1e4).sum()),
            "cost_bp": float((flips[m] * cb[m]).sum()),
            "net_bp": float((pos_lag[m] * ret[m] * 1e4).sum() - (flips[m] * cb[m]).sum()),
            "flips": int(flips[m].sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sina", "ctp"], default="sina")
    ap.add_argument("--out", default="报告归档_20261124d_1分钟动量策略")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    d = load(args.source)
    _, tick_s, _ = specs()
    frames = []
    for sym, g in d.groupby("symbol"):
        tick = float(tick_s.get(g["prod"].iloc[0], np.nan))
        if not np.isfinite(tick):
            continue
        g = g.reset_index(drop=True)
        g["_c"] = g["close"].to_numpy(float)
        g["_v"] = g["volume"].to_numpy(float)
        g["_day"] = g["day"].to_numpy()
        frames.append((sym, g, tick))

    rows = []
    for band, mh, ct in itertools.product((0.5, 0.75, 1.0, 1.25, 1.5, 2.0), (0, 5, 15), (1.5, 2.5, 4.0)):
        out = [evaluate(g, band, mh, ct, tick) for _, g, tick in frames]
        e = pd.concat([x for x in out if len(x)], ignore_index=True)
        if not len(e):
            continue
        per_sym = e.groupby("symbol")["net_bp"].mean()
        per_day = e.groupby("day")["net_bp"].mean()
        rows.append({
            "band": band, "min_hold": mh, "cost_tick": ct,
            "毛bp/日": round(float(e.gross_bp.mean()), 1),
            "成本bp/日": round(float(e.cost_bp.mean()), 1),
            "净bp/日": round(float(e.net_bp.mean()), 1),
            "毛/成本": round(float(e.gross_bp.mean() / e.cost_bp.mean()), 2) if e.cost_bp.mean() else np.nan,
            "翻仓/日": round(float(e.flips.mean()), 1),
            "正合约%": round(float(100 * (per_sym > 0).mean()), 1),
            "t(合约间)": round(float(per_sym.mean() / per_sym.std(ddof=1) * np.sqrt(len(per_sym))), 2)
            if per_sym.std(ddof=1) > 0 else np.nan,
            "正天数": int((per_day > 0).sum()), "天数": len(per_day),
            "正日%": round(float(100 * (per_day > 0).mean()), 0),
        })
    r = pd.DataFrame(rows)
    print("=== band × 最短持仓 × 成本（按净 bp/日 排序）===")
    print(r.sort_values("净bp/日", ascending=False).head(18).to_string(index=False))

    # 取一组看分布：band=1.0, min_hold=5, cost=2.5
    best = r.sort_values("净bp/日", ascending=False).iloc[0]
    bd, mh, ct = float(best["band"]), int(best["min_hold"]), float(best["cost_tick"])
    print(f"\n=== 最好一组分布：band={bd} min_hold={mh} cost={ct} ===")
    out = [evaluate(g, bd, mh, ct, tick) for _, g, tick in frames]
    e = pd.concat([x for x in out if len(x)], ignore_index=True)
    per_day = e.groupby("day")["net_bp"].agg(["mean", "size"]).round(1)
    print("逐日：\n" + per_day.to_string())
    per_sym = e.groupby(["prod", "symbol"])["net_bp"].mean().reset_index()
    print("\n最好 8 个合约：\n" + per_sym.nlargest(8, "net_bp").to_string(index=False))
    print("\n最差 8 个合约：\n" + per_sym.nsmallest(8, "net_bp").to_string(index=False))
    print("\n按交易所（品种均值）：")
    ex = pd.read_parquet("db/tables/products.parquet", columns=["prod", "exchange"])
    ex["prod"] = ex["prod"].str.upper()
    m = per_sym.merge(ex.drop_duplicates("prod"), on="prod", how="left")
    print(m.groupby("exchange")["net_bp"].agg(["mean", "size"]).round(1).to_string())

    # 关键：成本（bp/次翻仓）与净收益的关系 —— 决定这策略能不能做，取决于合约贵不贵
    out = [evaluate(g, 1.0, 0, 2.5, tick) for _, g, tick in frames]
    e2 = pd.concat([x for x in out if len(x)], ignore_index=True)
    e2["cost_per_flip"] = e2["cost_bp"] / e2["flips"].replace(0, np.nan)
    per_sym = e2.groupby(["prod", "symbol"]).agg(
        net=("net_bp", "mean"), gross=("gross_bp", "mean"),
        cost=("cost_bp", "mean"), cpf=("cost_per_flip", "median")).reset_index()
    per_sym = per_sym.sort_values("cpf")
    per_sym["组"] = pd.qcut(per_sym["cpf"], 3, labels=["低成本(1/3)", "中", "高成本(1/3)"])
    print()
    print("=== band=1.0 / cost=2.5tick：按「每次翻仓成本(bp)」分三组 ===")
    print(per_sym.groupby("组", observed=True).agg(
        合约数=("symbol", "size"), 毛bp=("gross", "mean"), 净bp=("net", "mean"),
        正合约=("net", lambda x: round(100 * (x > 0).mean(), 1)),
        成本bp=("cpf", "median")).round(1).to_string())
    print()
    print("最便宜的 8 个合约（bp/翻仓 最小）：")
    print(per_sym.head(8)[["prod", "symbol", "cpf", "gross", "net"]].round(2).to_string(index=False))
    print()
    print("最贵的 8 个合约：")
    print(per_sym.tail(8)[["prod", "symbol", "cpf", "gross", "net"]].round(2).to_string(index=False))
    per_sym.to_csv(f"{args.out}/vwap_按合约_{args.source}.csv", index=False, encoding="utf-8-sig")

    out_dir = args.out
    r.to_csv(f"{out_dir}/vwap_网格_{args.source}.csv", index=False, encoding="utf-8-sig")
    e.to_csv(f"{out_dir}/vwap_明细_{args.source}.csv", index=False, encoding="utf-8-sig")
    print(f"\n落盘：{out_dir}/vwap_网格.csv、vwap_明细_best.csv")


if __name__ == "__main__":
    main()
