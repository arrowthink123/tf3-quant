"""日内 15 分钟突破策略：用「预测波动」定止损宽度与仓位（2026-12-07）。

规则（同一套，只换止损/仓位算法）
    区间：20 根 15 分钟收盘价的高低点（含前一日，因果）
    进场：当前 bar 收盘突破区间上/下沿 → 下一根开盘进，日内只做一次
    止损：k × 当日预测波动 × 价格（k=1.0）
    出场：止损 / 当日最后一根收盘强平（不留隔夜）
    仓位：每笔风险 0.5% × 1000 万 / 止损距离（止损越宽，手数越小）
三个变体
    atr   无模型：止损 = 2 × ATR20(15m)
    base  零样本 TimesFM：止损 = 1.0 × 预测日波动（rv_hat × √当日 bar 数）
    rv15x 本次微调（s2）：同上
产出
    portfolio/out/intraday_tf.json / _trades.parquet
用法
    .venv\\Scripts\\python.exe -X utf8 portfolio\\intraday_tf.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
TF = BASE / "tf_leg_lab" / "out" / "rv15_s"
EQ0, RISK, COST_BP = 1e7, 0.005, 1.0     # 单边 1bp（15 分钟日内，滑点另计）
K_STOP = 1.0
T0, T1 = "2026-08-01", "2026-12-07"


def say(*a):
    print(*a, flush=True)


def load_bars() -> pd.DataFrame:
    d = pd.read_parquet(BASE / "db/tables/futures_15m.parquet",
                        columns=["datetime", "symbol", "open", "high", "low", "close", "volume"])
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d[(d["datetime"] >= T0) & (d["datetime"] <= T1)]
    d = d[d["close"] > 0].dropna(subset=["open", "high", "low", "close"])
    d["t"] = d["datetime"].dt.strftime("%H:%M")
    d = d[(d["t"] >= "09:00") & (d["t"] <= "15:00")]          # 只做日盘
    d["day"] = d["datetime"].dt.normalize()
    d = d.drop_duplicates(["symbol", "datetime"]).sort_values(["symbol", "datetime"])
    return d


def load_vol() -> dict:
    out = {}
    for tag, fn in (("base", "fc_daily_base.csv"), ("rv15x", "fc_daily_s2.csv")):
        p = TF / fn
        if not p.exists():
            say(f"[warn] 缺 {p}")
            continue
        v = pd.read_csv(p, parse_dates=["date"])
        v["symbol"] = v["symbol"].astype(str)
        v["key"] = list(zip(v["symbol"], v["date"]))
        out[tag] = dict(hat=dict(zip(v["key"], v["rv_hat"])),
                        now=dict(zip(v["key"], v["rv_now"])))
    return out


def perf(daily_r: pd.Series) -> dict:
    r = daily_r.dropna()
    if not len(r):
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std()
    return dict(days=len(r), cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=r.mean() / sd * np.sqrt(252) if sd else np.nan)


def run(variant: str, bars: pd.DataFrame, vols: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    trades = []
    for sym, g in bars.groupby("symbol", sort=False):
        if len(g) < 300:
            continue
        o, hi, lo, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        day = g["day"].to_numpy()
        n = len(g)
        hit = pd.Series(c).rolling(20).max().shift(1).to_numpy()
        lot = pd.Series(lo).rolling(20).min().shift(1).to_numpy()
        atr = (pd.Series(hi - lo).rolling(20).mean()).to_numpy()
        # 当日 bar 数（用于把每-bar 波动换成日波动）
        bars_per_day = pd.Series(day).map(pd.Series(day).value_counts()).to_numpy(float)
        last_of_day = np.append(day[1:] != day[:-1], True)
        rr, sym_vol, sym_now = [], [], []
        for i in range(n):
            d0 = pd.Timestamp(day[i])
            key = (sym, d0)
            if variant in ("atr", "atr_size", "filter"):
                src = vols.get("rv15x", {})
            else:
                src = vols.get(variant, {})
            sym_vol.append(src.get("hat", {}).get(key, np.nan))
            sym_now.append(src.get("now", {}).get(key, np.nan))
        sym_vol = np.asarray(sym_vol, float)
        sym_now = np.asarray(sym_now, float)
        pos, entry, stop, sd, mscale = 0, np.nan, np.nan, np.nan, 1.0
        for i in range(1, n):
            if day[i] != day[i - 1]:
                if pos:      # 理论上上一根已平，保险
                    px = c[i - 1]
                    pnl = (px - entry) * pos
                    trades.append(dict(symbol=sym, day=day[i - 1], side=pos, entry=entry, exit=px,
                                       sd=sd, R=(pnl / sd if sd else np.nan) * mscale, reason="换日强平"))
                    pos = 0
            if pos:
                if (pos > 0 and lo[i] <= stop) or (pos < 0 and hi[i] >= stop):
                    fill = min(o[i], stop) if pos > 0 else max(o[i], stop)
                    pnl = (fill - entry) * pos
                    trades.append(dict(symbol=sym, day=day[i], side=pos, entry=entry, exit=fill,
                                       sd=sd, R=(pnl / sd if sd else np.nan) * mscale, reason="止损"))
                    pos = 0
                elif last_of_day[i]:
                    pnl = (c[i] - entry) * pos
                    trades.append(dict(symbol=sym, day=day[i], side=pos, entry=entry, exit=c[i],
                                       sd=sd, R=(pnl / sd if sd else np.nan) * mscale, reason="收盘"))
                    pos = 0
                if pos and variant != "atr" and np.isfinite(sym_vol[i]) and sym_vol[i] > 0:
                    sd_new = K_STOP * sym_vol[i] * np.sqrt(max(bars_per_day[i], 8.0)) * entry
                    if np.isfinite(sd_new) and sd_new > 0:
                        stop = entry - pos * sd_new
                        sd = sd_new
                continue
            if not np.isfinite(hit[i - 1]) or not np.isfinite(lot[i - 1]):
                continue
            long_ok, short_ok = c[i - 1] > hit[i - 1], c[i - 1] < lot[i - 1]
            if not (long_ok or short_ok):
                continue
            pos_new = 1 if long_ok else -1
            m1 = 1.0
            if variant in ("atr", "atr_size", "filter"):
                sd_new = 2.0 * atr[i - 1]
                if not np.isfinite(sd_new) or sd_new <= 0:
                    continue
                if variant == "filter":
                    v, nz = sym_vol[i - 1], sym_now[i - 1]
                    if np.isfinite(v) and np.isfinite(nz) and nz > 0 and v / nz > 1.0:
                        continue
                if variant == "atr_size":
                    v, nz = sym_vol[i - 1], sym_now[i - 1]
                    if np.isfinite(v) and np.isfinite(nz) and v > 0:
                        m1 = float(np.clip(nz / v, 0.5, 2.0))
            else:
                v = sym_vol[i - 1]
                if not np.isfinite(v) or v <= 0:
                    continue
                sd_new = K_STOP * v * np.sqrt(max(bars_per_day[i - 1], 8.0)) * o[i]
            entry, stop, sd, pos = o[i], o[i] - pos_new * sd_new, sd_new, pos_new
            mscale = m1
        if pos:
            pnl = (c[-1] - entry) * pos
            trades.append(dict(symbol=sym, day=day[-1], side=pos, entry=entry, exit=c[-1],
                               sd=sd, R=(pnl / sd if sd else np.nan) * mscale, reason="结束"))
    T = pd.DataFrame(trades)
    if not len(T):
        return pd.DataFrame(), T
    # 组合口径：当日所有信号等权，合计风险 0.5%/日（万一全部止损，当天亏 0.5%）
    T["cost_R"] = 2 * COST_BP / 1e4 / (T["sd"] / T["entry"]).replace(0, np.nan)
    T["net_R"] = T["R"] - T["cost_R"].fillna(0)
    g = T.groupby("day")
    daily = RISK * g["net_R"].mean()          # 当日平均 R × 0.5%
    T["pnl"] = T["net_R"] * RISK * EQ0 / g["day"].transform("size")
    T["net"] = T["pnl"]
    return daily, T


def main() -> None:
    bars = load_bars()
    say(f"[bars] {len(bars):,} 根 / {bars['symbol'].nunique()} 合约 / "
        f"{bars['day'].nunique()} 天 / {bars['day'].min().date()}~{bars['day'].max().date()}")
    vols = load_vol()
    say(f"[vol] {[(k, len(v)) for k, v in vols.items()]}")

    res, allT = {}, {}
    for v in ("atr", "atr_size", "filter", "base", "rv15x"):
        daily, T = run(v, bars, vols)
        res[v] = perf(daily)
        allT[v] = T
        if len(T):
            res[v].update(n=len(T), win=float((T["net_R"] > 0).mean() * 100),
                          avg_R=float(T["net_R"].mean()), med_R=float(T["net_R"].median()),
                          pf=float(T["net_R"][T["net_R"] > 0].sum() / -T["net_R"][T["net_R"] < 0].sum())
                          if (T["net_R"] < 0).any() else np.nan,
                          sum_R=float(T["net_R"].sum()),
                          n_day=float(T.groupby("day").size().mean()))
        say(f"[{v}] {json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in res[v].items()}, ensure_ascii=False)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "intraday_tf.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(allT, names=["variant"]).to_parquet(OUT / "intraday_tf_trades.parquet")
    say(f"-> {OUT/'intraday_tf.json'}")


if __name__ == "__main__":
    main()
