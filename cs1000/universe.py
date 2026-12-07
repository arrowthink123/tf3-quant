"""中证1000 自建复刻：时点成分 + 权重（零前视偏差，免费）。

思路（中证1000 规则近似）：
    全 A（剔除 ST / 上市不足 1 年 / 当日停牌）按**流通市值**降序
    → 前 800 名 ≈ 沪深300+中证500（中证800）
    → 第 801~1800 名 = 中证1000，权重 ∝ 流通市值

说明：中证官方用「自由流通市值」，本机免费源只有「流通市值」，
      差异主要在国企大股东持股比例；用官方指数日线（000852）做校验，
      跟踪误差达标即认为复刻可用。

用法：
    python -m cs1000.universe            # 生成 rebal.parquet + 复刻校验
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
N_ALL = 800          # 中证800 只数（= 前 800 名剔除）
N_UNI = 1000         # 中证1000 只数
MIN_OBS = 250        # 上市满 1 年（交易日）
START = "2022-08-31"  # IM 期货 2022-07-22 上市，留 1 个月


def say(*a):
    print(*a, flush=True)


def load_px() -> pd.DataFrame:
    return pd.read_parquet(OUT / "close_hfq.parquet")


def load_mcap() -> pd.DataFrame:
    """历史流通市值 = 不复权收盘 × 当期流通股本（新浪真实历史口径）。"""
    m = pd.read_parquet(OUT / "mcap.parquet")
    return m


def st_names() -> set[str]:
    sl = pd.read_parquet(OUT / "astock_list.parquet")
    n = sl.set_index("code")["name"].astype(str)
    return set(n[n.str.contains("ST|退")].index)


def rebalance_dates(px: pd.DataFrame, freq: str = "ME") -> list[pd.Timestamp]:
    idx = px.index[px.index >= pd.Timestamp(START)]
    s = pd.Series(idx, index=idx)
    return [pd.Timestamp(x).normalize() for x in s.resample(freq).max().dropna()]


def build_universe(px: pd.DataFrame, mcap: pd.DataFrame, st: set[str],
                   dates: list[pd.Timestamp]) -> pd.DataFrame:
    obs = px.notna().cumsum()
    mv_all = mcap.ffill()
    rows = []
    for d in dates:
        alive = px.loc[d].notna()                     # 当日有成交（非停牌）
        listed = obs.loc[d] >= MIN_OBS
        mv = mv_all.loc[d].dropna()
        ok = mv.index.intersection(px.columns[alive & listed])
        ok = [c for c in ok if c not in st]
        mv = mv.reindex(ok).sort_values(ascending=False)
        uni = mv.iloc[N_ALL:N_ALL + N_UNI]
        if len(uni) < 800:
            say(f"  [warn] {d.date()} 复刻仅 {len(uni)} 只")
        rows.append(pd.DataFrame({"date": d, "code": uni.index,
                                  "weight": uni.values / uni.values.sum(),
                                  "float_mv": uni.values}))
    return pd.concat(rows, ignore_index=True)


def validate(px: pd.DataFrame, rebal: pd.DataFrame) -> dict:
    """复刻组合（按权重、每日随价漂移、月末重建）vs 官方 000852。"""
    idx = pd.read_parquet(OUT / "index_daily.parquet")
    dates = sorted(rebal["date"].unique())
    ff = px.ffill()
    ret = pix = None
    port_parts = []
    for i, d in enumerate(dates):
        seg_end = dates[i + 1] if i + 1 < len(dates) else ff.index.max()
        w = rebal[rebal["date"] == d].set_index("code")["weight"]
        sub = ff.loc[d:seg_end, w.index]
        r = sub.pct_change().iloc[1:].fillna(0.0)
        port_parts.append((r * w).sum(axis=1))
    pr = pd.concat(port_parts).sort_index()
    ir = idx["close"].pct_change().reindex(pr.index)
    pr.rename("rep").to_frame().to_parquet(OUT / "replica_ret.parquet")
    both = pd.DataFrame({"p": pr, "i": ir}).dropna()
    te = (both["p"] - both["i"]).std() * np.sqrt(244)
    out = {
        "n_days": int(len(both)),
        "corr": float(both["p"].corr(both["i"])),
        "te_annual": float(te),
        "avg_abs_diff_bp": float((both["p"] - both["i"]).abs().mean() * 1e4),
        "port_annual": float((1 + both["p"]).prod() ** (244 / len(both)) - 1),
        "idx_annual": float((1 + both["i"]).prod() ** (244 / len(both)) - 1),
    }
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    px = load_px()
    mcap, st = load_mcap(), st_names()
    dates = rebalance_dates(px)
    say(f"调仓日 {len(dates)} 个：{dates[0].date()} → {dates[-1].date()}")
    rebal = build_universe(px, mcap, st, dates)
    rebal.to_parquet(OUT / "rebal.parquet", index=False)
    say(f"复刻成分: {len(rebal)} 行 / {rebal['code'].nunique()} 只 / "
        f"每期 {int(len(rebal)/len(dates))} 只")
    v = validate(px, rebal)
    (OUT / "replica_check.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    say("复刻校验 vs 官方 000852: " + json.dumps(v, indent=1))
    # 与官方最新成分的重合度
    cons = pd.read_parquet(OUT / "cons_latest.parquet")
    off = set(cons["code"].astype(str))
    last = set(rebal[rebal["date"] == rebal["date"].max()]["code"])
    say(f"最新一期与官方成分重合: {len(last & off)}/{len(off)} = {len(last&off)/len(off)*100:.1f}%")


if __name__ == "__main__":
    main()
