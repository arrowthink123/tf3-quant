"""① 把 Ross 的风控结构（结构位止损 + 1R 移动止损）套到日线趋势腿上

问题
----
现有趋势腿（`portfolio/fut_close.py`：60 日动量 top25 / 波动率倒数配权 / 21 日调仓 /
8% 目标波动 / 免交易带 2%）只有「调仓」一个出场条件，没有止损。
Ross Hook 的止损逻辑（钩子低点 / 1R 移动止损）能不能提高这条腿的 Calmar？

做法
----
不引用外部 qiquan 引擎，用 `main_vendor` 日线 OHLC 自己重建同一条腿（同一套信号参数），
然后在**同一个引擎**里对比 6 种止损口径 —— 只有同引擎对比才有意义：

    none        无止损（基线，只在调仓时换仓）
    struct      结构位止损：10 日摆动低点 − 0.5×ATR14（多）/ 摆动高点 + 0.5×ATR（空）
    struct_1r   结构位 + 赚到 1R 后把止损推到「最高收盘 − 1R」（Ross 式移动止损）
    struct_2r   同上，但赚到 2R 才移动，之后跟「最高收盘 − 2R」
    chand_3atr  Chandelier：最高收盘 − 3×ATR14（对照，非 Ross）
    time_60     不用价格止损，只把持仓强制限制在 60 个交易日（对照）

用法
----
    .venv\\Scripts\\python.exe -m shortterm.trend_stop            # 全口径对比
    .venv\\Scripts\\python.exe -m shortterm.trend_stop --scan      # 参数敏感性
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .data import specs

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "db" / "tables"


def load(prods: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """**换月复权**后的日线 OHLC。

    为什么必须复权：main_vendor 是主连，换月当天有假跳空（前作 v5：2/3 的 alpha 来自
    换月假跳空）。这里用 main_close 的 adj_close/price 作为复权因子，乘到 OHLC 上：
        adj_x = x × (adj_close / price)
    这样换月当天的价格序列连续，止损位、摆动高低点、ATR 才有意义。
    """
    mv = pd.read_parquet(TABLES / "main_vendor.parquet")
    adj = pd.read_parquet(TABLES / "main_close.parquet",
                          columns=["date", "prod", "price", "adj_close"])
    for df in (mv, adj):
        df["date"] = pd.to_datetime(df["date"])
        df["prod"] = df["prod"].str.upper()
    j = mv.merge(adj, on=["date", "prod"], how="inner")
    j["f"] = j["adj_close"] / j["price"]
    j = j[np.isfinite(j["f"]) & (j["f"] > 0) & (j["close"] > 0) & (j["volume"] > 0)]
    for c in ("open", "high", "low", "close"):
        j[f"adj_{c}"] = j[c] * j["f"]
    if prods:
        j = j[j["prod"].isin(prods)]
    out = {}
    for p, g in j.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        r = g["adj_close"].pct_change()
        keep = ~(r.abs() > 0.30)          # 数据错误（CS 7 元 → 1924 之类）
        keep &= ~(g["adj_high"] < g["adj_low"])
        g = g[keep].reset_index(drop=True)
        if len(g) < 300:
            continue
        out[p] = pd.DataFrame({"date": g["date"], "open": g["adj_open"],
                               "high": g["adj_high"], "low": g["adj_low"],
                               "close": g["adj_close"], "volume": g["volume"]})
    return out


def _atr(g: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = g["high"], g["low"], g["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def prep(data: dict[str, pd.DataFrame], mom: int = 60, atr_n: int = 14) -> pd.DataFrame:
    """长表：date / prod / close / high / low / open / ret / vol20 / mom / atr / swing_lo / swing_hi"""
    rows = []
    for p, g in data.items():
        gg = g.copy()
        gg["ret"] = gg["close"].pct_change()
        gg["vol20"] = gg["ret"].rolling(20).std()
        gg["mom"] = gg["close"] / gg["close"].shift(mom) - 1
        gg["atr"] = _atr(gg, atr_n)
        gg["swing_lo"] = gg["low"].rolling(10).min()
        gg["swing_hi"] = gg["high"].rolling(10).max()
        gg["prod"] = p
        rows.append(gg[["date", "prod", "open", "high", "low", "close", "ret",
                        "vol20", "mom", "atr", "swing_lo", "swing_hi"]])
    d = pd.concat(rows, ignore_index=True)
    return d.sort_values(["date", "prod"]).reset_index(drop=True)


def backtest(d: pd.DataFrame, top_n: int = 25, rebal: int = 21, band: float = 0.02,
             vol_target: float = 0.08, cost_bp: float = 5.0,
             stop_mode: str = "none", stop_atr: float = 0.5, trail_r: float = 1.0,
             chand_atr: float = 3.0, max_hold: int = 60,
             start: str = "2013-01-01", end: str = "2026-11-18") -> pd.DataFrame:
    """返回逐日：ret_gross / ret_net / n_pos / n_stop。"""
    dates = sorted(d["date"].unique())
    by_date = {k: v for k, v in d.groupby("date")}
    dates = [x for x in dates if pd.Timestamp(start) <= x <= pd.Timestamp(end)]
    px = d.pivot_table(index="date", columns="prod", values="close").ffill()
    ret = px.pct_change()
    vol = d.pivot_table(index="date", columns="prod", values="vol20")
    mom = d.pivot_table(index="date", columns="prod", values="mom")
    atr = d.pivot_table(index="date", columns="prod", values="atr")
    slo = d.pivot_table(index="date", columns="prod", values="swing_lo")
    shi = d.pivot_table(index="date", columns="prod", values="swing_hi")

    w = pd.Series(dtype=float)           # 目标权重
    pos: dict[str, dict] = {}            # 实际持仓：dir / entry / stop / r / hi / lo / bars
    out = []
    last_rebal = -10 ** 9
    gross_hist: list[float] = []
    for i, dt in enumerate(dates):
        r_t = ret.loc[dt] if dt in ret.index else None
        # --- 1. 用昨收权重算今日收益
        day_ret = 0.0
        if len(w) and r_t is not None:
            day_ret = float((w * r_t.reindex(w.index).fillna(0)).sum())
        # --- 2. 止损/移动止损（用今日 high/low/close 判定）
        n_stop = 0
        exited = []
        if stop_mode != "none" and pos:
            for p, st in list(pos.items()):
                if p not in px.columns or dt not in px.index:
                    continue
                c0 = px.at[dt, p]
                a0 = atr.at[dt, p]
                if not np.isfinite(c0):
                    continue
                st["bars"] += 1
                if st["dir"] > 0:
                    st["hi"] = max(st["hi"], c0)
                else:
                    st["lo"] = min(st["lo"], c0)
                if stop_mode in ("struct", "struct_1r", "struct_2r"):
                    if stop_mode != "struct" and np.isfinite(a0) and a0 > 0:
                        gain = (st["hi"] - st["entry"]) / st["R"] if st["dir"] > 0 else \
                               (st["entry"] - st["lo"]) / st["R"]
                        if gain >= trail_r:
                            cand = st["hi"] - trail_r * st["R"] if st["dir"] > 0 else \
                                   st["lo"] + trail_r * st["R"]
                            st["stop"] = max(st["stop"], cand) if st["dir"] > 0 else \
                                         min(st["stop"], cand)
                elif stop_mode == "chand_3atr" and np.isfinite(a0):
                    cand = st["hi"] - chand_atr * a0 if st["dir"] > 0 else st["lo"] + chand_atr * a0
                    st["stop"] = max(st["stop"], cand) if st["dir"] > 0 else min(st["stop"], cand)
                hit = (c0 <= st["stop"]) if st["dir"] > 0 else (c0 >= st["stop"])
                timeout = stop_mode == "time_60" and st["bars"] >= max_hold
                if hit or timeout:
                    exited.append(p)
                    n_stop += 1
        for p in exited:
            pos.pop(p, None)
            w = w.drop(p, errors="ignore")
        # --- 3. 调仓
        turnover = 0.0
        if i - last_rebal >= rebal:
            last_rebal = i
            m0 = mom.loc[dt] if dt in mom.index else None
            v0 = vol.loc[dt] if dt in vol.index else None
            if m0 is not None and v0 is not None:
                ok = m0.notna() & v0.notna() & (v0 > 0) & np.isfinite(m0)
                cand = m0[ok].reindex(m0[ok].abs().sort_values(ascending=False).index).head(top_n)
                w_new = pd.Series(0.0, index=cand.index)
                for p in cand.index:
                    w_new[p] = np.sign(cand[p]) / v0[p]
                if w_new.abs().sum() > 0:
                    w_new /= w_new.abs().sum()
                # 目标波动缩放（用过去 60 日组合收益的波动）
                if len(gross_hist) >= 20:
                    pv = float(np.std(gross_hist[-60:], ddof=1)) * np.sqrt(252)
                    k = vol_target / pv if pv > 0 else 1.0
                    k = float(np.clip(k, 0.2, 3.0))
                    w_new *= k
                # 免交易带：偏离 < band 的仓位不动
                target = w_new.reindex(w.index.union(w_new.index)).fillna(0.0)
                cur = w.reindex(target.index).fillna(0.0)
                keep = (target - cur).abs() < band
                target[keep] = cur[keep]
                turnover = float((target - cur).abs().sum())
                w = target[target.abs() > 1e-12]
                # 开新仓：记录入场价/初始止损
                for p in w.index:
                    if p in pos:
                        continue
                    if dt not in px.index or not np.isfinite(px.at[dt, p]):
                        continue
                    dirn = int(np.sign(w[p]))
                    entry = float(px.at[dt, p])
                    R = np.nan
                    stop = np.nan
                    a0 = atr.at[dt, p]
                    if stop_mode in ("struct", "struct_1r", "struct_2r"):
                        if dirn > 0 and np.isfinite(slo.at[dt, p]):
                            stop = float(slo.at[dt, p] - stop_atr * (a0 if np.isfinite(a0) else 0))
                        elif dirn < 0 and np.isfinite(shi.at[dt, p]):
                            stop = float(shi.at[dt, p] + stop_atr * (a0 if np.isfinite(a0) else 0))
                    elif stop_mode == "chand_3atr" and np.isfinite(a0):
                        stop = float(entry - dirn * chand_atr * a0)
                    elif stop_mode == "time_60":
                        stop = -np.inf if dirn > 0 else np.inf
                    if not np.isfinite(stop) or (dirn > 0 and stop >= entry) or \
                       (dirn < 0 and stop <= entry):
                        stop = float(entry - dirn * 0.03 * entry)  # 兜底 3%
                    R = abs(entry - stop)
                    pos[p] = dict(dir=dirn, entry=entry, stop=stop, R=R,
                                  hi=entry, lo=entry, bars=0)
        gross_hist.append(day_ret)
        net = day_ret - turnover * cost_bp / 1e4
        out.append({"date": dt, "ret_gross": day_ret, "ret_net": net,
                    "n_pos": len(w), "n_stop": n_stop, "turnover": turnover})
    return pd.DataFrame(out).set_index("date")


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return {"年化%": round(cagr * 100, 2), "波动%": round(vol * 100, 2),
            "Sharpe": round(cagr / vol, 2), "最大回撤%": round(dd * 100, 2),
            "Calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan,
            "年数": round(yrs, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    data = load()
    d = prep(data)
    print(f"品种 {d['prod'].nunique()}  日期 {d['date'].min().date()} ~ {d['date'].max().date()}")

    modes = [("none", {}), ("struct", {}), ("struct_1r", {"trail_r": 1.0}),
             ("struct_2r", {"trail_r": 2.0}), ("chand_3atr", {}), ("time_60", {})]
    rows = []
    for name, kw in modes:
        bt = backtest(d, stop_mode=name, **kw)
        for seg, (s, e) in {"2013-2026": ("2013-01-01", "2026-11-18"),
                            "2019-2026": ("2019-01-01", "2026-11-18"),
                            "2022-2026": ("2022-08-31", "2026-11-18")}.items():
            m = metrics(bt["ret_net"].loc[s:e])
            m.update({"口径": name, "区间": seg,
                      "止损次数/年": round(bt["n_stop"].loc[s:e].sum() / max(len(bt.loc[s:e]) / 252, 1e-9), 1),
                      "换手/年": round(bt["turnover"].loc[s:e].sum() / max(len(bt.loc[s:e]) / 252, 1e-9), 2)})
            rows.append(m)
        if args.out:
            bt.to_csv(args.out.replace(".csv", f"_{name}.csv"), encoding="utf-8-sig")
    r = pd.DataFrame(rows)
    cols = ["口径", "区间", "年化%", "波动%", "Sharpe", "最大回撤%", "Calmar", "止损次数/年", "换手/年"]
    print(r[cols].to_string(index=False))

    if args.scan:
        print("\n=== 参数敏感性（2019-2026 净口径）===")
        rows = []
        for sm, sa, tr in itertools.product(("struct_1r", "struct_2r"), (0.0, 0.5, 1.0), (1.0, 1.5, 2.0, 3.0)):
            bt = backtest(d, stop_mode=sm, stop_atr=sa, trail_r=tr)
            m = metrics(bt["ret_net"].loc["2019-01-01":])
            m.update({"stop": sm, "stop_atr": sa, "trail_r": tr})
            rows.append(m)
        print(pd.DataFrame(rows)[["stop", "stop_atr", "trail_r", "年化%", "最大回撤%", "Calmar"]]
              .sort_values("Calmar", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
