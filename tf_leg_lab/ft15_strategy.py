"""15 分钟短线策略回测（v2）：用模型预测的「2 小时波动」直接驱动方向与价位。

数据修正（关键）
    原表混了「主力连续 X0」与具体合约，按成交量去重会在两者间来回跳（13.8% 的 K 线换合约，
    这类的 |收益| 均值 178bp vs 平常 23bp）→ 策略会被假跳空打爆。
    本版**只用 X0 连续序列**（`tf_leg_lab/ft15_panel.py` 已按此重建，预测也重算）。

策略（三个版本规则完全一致，只有波动预测 S 不同）
    S_t   : per-bar 对数收益标准差（naive = 当前 rv16；base/ft = 模型 h=8 预测）
    σ4h   = 4 × S_t
    regime= S_t / median(rv16 过去 96 根)        # 预测波动 vs 最近一天典型波动
    回归模式（regime < 0.85）：|ln(close/VWAP32)| ≥ 1.2σ4h 时反向进，目标 VWAP（≤2σ4h）
    突破模式（regime > 1.30）：收盘破前 8 根高/低点时顺势进，目标 2σ4h
    止损 1.5σ4h、最长持有 N 根、日内平仓、单品种同时只 1 仓
    仓位：每笔风险 0.25% 本金（10M），单品种名义 ≤25%
    成本：往返 2 跳；另外要求「目标距离 ≥ 4 倍成本」才进场（成本过滤）

协议：10 月 = 验证月（用于选参数与早停），11 月 = 测试月（只看一次）。
用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_strategy.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))
OUT = BASE / "tf_leg_lab" / "out"

import numpy as np
import pandas as pd

VARIANTS = ["naive", "base", "ft"]
START, END = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-29")
RISK = 0.0025
MAX_NOTIONAL = 0.25
EQUITY0 = 1e7
COST_TICKS = 2.0
CN = {"naive": "不用模型（当前波动外推）", "base": "TimesFM3 零样本", "ft": "TimesFM3 微调"}

DEFAULT = dict(expand=1.30, contract=0.85, dev=1.2, tp_k=2.0, stop_k=1.5, hold=16,
               cost_mult=4.0, max_sigma=0.05, min_sigma=0.0015)


def say(*a):
    print(*a, flush=True)


def perf_daily(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 10:
        return {}
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, days=len(r), worst_day=r.min() * 100)


def prep():
    B = pd.read_parquet(OUT / "bars15.parquet").sort_values(["prod", "datetime"]).reset_index(drop=True)
    spec = pd.read_parquet(BASE / "db/tables/products.parquet", columns=["prod", "mult", "tick"])
    spec["prod"] = spec["prod"].str.upper()
    spec = spec.drop_duplicates("prod").set_index("prod")
    P = pd.read_parquet(OUT / "fc15_panel.parquet")
    data = {}
    for p, g in B.groupby("prod"):
        if p not in spec.index or len(g) < 200:
            continue
        g = g.reset_index(drop=True)
        dt = pd.DatetimeIndex(g["datetime"])
        sig = {}
        for v in ("base", "ft"):
            s = P[(P["prod"] == p) & (P["model"] == v)].set_index("datetime")["sig8"]
            sig[v] = s.reindex(dt).ffill().to_numpy()
        sig["naive"] = g["rv16"].to_numpy()
        rv = g["rv16"].to_numpy()
        denom = pd.Series(rv).rolling(96, min_periods=24).median().shift(1).to_numpy()
        mdt = pd.DatetimeIndex(P[(P["prod"] == p)]["datetime"].unique())
        marks = dt.isin(mdt)
        data[p] = dict(n=len(g), dt=dt, day=np.asarray(dt.date),
                       o=g["open"].to_numpy(), h=g["high"].to_numpy(),
                       l=g["low"].to_numpy(), c=g["close"].to_numpy(),
                       hi8=g["high"].rolling(8).max().shift(1).to_numpy(),
                       lo8=g["low"].rolling(8).min().shift(1).to_numpy(),
                       vwap=g["vwap32"].to_numpy(), sig=sig, denom=denom, marks=marks,
                       mult=float(spec.loc[p, "mult"]), tick=float(spec.loc[p, "tick"]))
    return data


def run(data, variant, cost_ticks=COST_TICKS, **kw):
    prm = dict(DEFAULT); prm.update(kw)
    trades = []
    for p, D in data.items():
        sig = D["sig"][variant]
        c, o, h, l = D["c"], D["o"], D["h"], D["l"]
        hi8, lo8, vwap, denom, marks, day = D["hi8"], D["lo8"], D["vwap"], D["denom"], D["marks"], D["day"]
        n = D["n"]
        cost_bp = cost_ticks * D["tick"] / c * 1e4          # 逐根近似（按收盘价）
        i = 0
        pos = None
        while i < n - 2:
            d = D["dt"][i]
            if d < START:
                i += 1
                continue
            if d > END:
                break
            # 当日最后一根之前必须平仓
            if pos is not None and (i + 1 >= n or day[i + 1] != pos["day"]):
                px = c[i]
                gross = (px - pos["entry"]) * pos["dir"] * pos["qty"] * D["mult"]
                trades.append(dict(prod=p, mode=pos["mode"], side=pos["dir"], entry_t=pos["entry_t"],
                                   exit_t=d, entry=pos["entry"], exit=px, qty=pos["qty"],
                                   pnl=gross - pos["cost"], risk=pos["risk"], reason="收盘平",
                                   ret_bp=(px / pos["entry"] - 1) * 1e4 * pos["dir"],
                                   notional=pos["notional"], cost_bp=pos["cost_bp"],
                                   regime=pos["regime"], sig4h=pos["sig4h"]))
                pos = None
                i += 1
                continue
            if pos is not None:
                stop_hit = (pos["dir"] > 0 and l[i] <= pos["stop"]) or (pos["dir"] < 0 and h[i] >= pos["stop"])
                tp_hit = (pos["dir"] > 0 and h[i] >= pos["tp"]) or (pos["dir"] < 0 and l[i] <= pos["tp"])
                px = reason = None
                if stop_hit:
                    px = min(o[i], pos["stop"]) if pos["dir"] > 0 else max(o[i], pos["stop"])
                    reason = "止损"
                elif tp_hit:
                    px = max(o[i], pos["tp"]) if pos["dir"] > 0 else min(o[i], pos["tp"])
                    reason = "止盈"
                elif i - pos["i0"] >= prm["hold"]:
                    px, reason = c[i], "到期"
                if px is not None:
                    gross = (px - pos["entry"]) * pos["dir"] * pos["qty"] * D["mult"]
                    trades.append(dict(prod=p, mode=pos["mode"], side=pos["dir"], entry_t=pos["entry_t"],
                                       exit_t=d, entry=pos["entry"], exit=px, qty=pos["qty"],
                                       pnl=gross - pos["cost"], risk=pos["risk"], reason=reason,
                                       ret_bp=(px / pos["entry"] - 1) * 1e4 * pos["dir"],
                                       notional=pos["notional"], cost_bp=pos["cost_bp"],
                                       regime=pos["regime"], sig4h=pos["sig4h"]))
                    pos = None
                    i += 1
                    continue
            if pos is None and marks[i] and np.isfinite(sig[i]) and sig[i] > 0 \
                    and np.isfinite(denom[i]) and denom[i] > 0:
                s = sig[i]
                s4 = s * 4.0
                px = c[i]
                if prm["min_sigma"] <= s4 <= prm["max_sigma"] * 4:
                    regime = s / denom[i]
                    dev = np.log(px / vwap[i]) / s4 if np.isfinite(vwap[i]) and vwap[i] > 0 else np.nan
                    direction = 0
                    tp = stop = None
                    mode = None
                    if regime < prm["contract"] and np.isfinite(dev) and abs(dev) >= prm["dev"]:
                        mode = "回归"
                        direction = -1 if dev > 0 else 1
                        tp = vwap[i]
                        if abs(np.log(tp / px)) > prm["tp_k"] * s4:      # 目标太远就退回固定倍数
                            tp = px * np.exp(direction * prm["tp_k"] * s4)
                    elif regime > prm["expand"]:
                        if np.isfinite(hi8[i]) and c[i] > hi8[i]:
                            mode, direction, tp = "突破", 1, px * np.exp(prm["tp_k"] * s4)
                        elif np.isfinite(lo8[i]) and c[i] < lo8[i]:
                            mode, direction, tp = "突破", -1, px * np.exp(-prm["tp_k"] * s4)
                    if mode is not None and i + 1 < n and day[i + 1] == day[i]:
                        entry = o[i + 1]
                        tp = entry * (tp / px)          # 用下一根开盘重标定
                        stop = entry * np.exp(-direction * prm["stop_k"] * s4)
                        stop_dist = abs(entry - stop)
                        tp_dist_bp = abs(tp / entry - 1) * 1e4
                        if stop_dist > 0 and np.isfinite(stop_dist) and tp_dist_bp >= prm["cost_mult"] * cost_bp[i]:
                            qty = RISK * EQUITY0 / (stop_dist * D["mult"])
                            qty = min(qty, MAX_NOTIONAL * EQUITY0 / (entry * D["mult"]))
                            qty = float(np.floor(qty))
                            if qty >= 1:
                                cb = cost_ticks * D["tick"] / entry * 1e4
                                cost = qty * D["mult"] * D["tick"] * cost_ticks
                                pos = dict(dir=direction, entry=entry, stop=stop, tp=tp, qty=qty,
                                           risk=RISK * EQUITY0, cost=cost, cost_bp=cb, i0=i + 1,
                                           day=day[i + 1], entry_t=D["dt"][i + 1], mode=mode,
                                           notional=qty * D["mult"] * entry,
                                           regime=regime, sig4h=s4)
                                i += 2
                                continue
            i += 1
    return pd.DataFrame(trades)


def stats_of(tr: pd.DataFrame, label: str) -> dict:
    if len(tr) == 0:
        return dict(variant=label, n_trades=0)
    d = tr.groupby(pd.Grouper(key="exit_t", freq="D"))["pnl"].sum()
    r = d.reindex(pd.date_range(START, END, freq="D")).fillna(0.0) / EQUITY0
    st = perf_daily(r)
    R = tr["pnl"] / tr["risk"]
    st.update(n_trades=len(tr), win=(tr["pnl"] > 0).mean() * 100, avg_R=R.mean(),
              med_R=R.median(), pf=float(tr.loc[tr["pnl"] > 0, "pnl"].sum() /
                                         max(-tr.loc[tr["pnl"] < 0, "pnl"].sum(), 1e-9)),
              avg_bp=tr["ret_bp"].mean(), cost_bp=tr["cost_bp"].mean(),
              avg_hold=float((tr["exit_t"] - tr["entry_t"]).dt.total_seconds().mean() / 900),
              turnover=float(tr["notional"].sum()), pnl=float(tr["pnl"].sum()))
    return dict(variant=label, **st)


def main():
    data = prep()
    say(f"[data] {len(data)} 品种，决策点 {sum(d['marks'].sum() for d in data.values()):,}")

    say("\n[A] 默认参数：三个版本")
    default_stats, all_tr = [], {}
    for v in VARIANTS:
        tr = run(data, v)
        tr["exit_t"] = pd.to_datetime(tr["exit_t"]); tr["entry_t"] = pd.to_datetime(tr["entry_t"])
        tr["R"] = tr["pnl"] / tr["risk"]
        all_tr[v] = tr
        default_stats.append(stats_of(tr, v))
        say(f"  {v}: {len(tr)} 笔")
    S = pd.DataFrame(default_stats)
    S.to_csv(OUT / "ft15_stats.csv", index=False, encoding="utf-8-sig")
    say(S.round(3).to_string(index=False))
    for v in VARIANTS:
        all_tr[v].to_parquet(OUT / f"ft15_trades_{v}.parquet")

    say("\n[B] 分月 / 分模式 / 分品种")
    rows = []
    for v in VARIANTS:
        tr = all_tr[v]
        for tag, lo, hi in (("10月(验证)", "2026-10-01", "2026-10-31"), ("11月(测试)", "2026-11-01", "2026-11-30")):
            t = tr[(tr["exit_t"] >= lo) & (tr["exit_t"] <= hi)]
            if len(t):
                rows.append(dict(variant=v, period=tag, n=len(t), win=(t["pnl"] > 0).mean() * 100,
                                 avg_R=t["R"].mean(), sum_pnl=t["pnl"].sum(), avg_bp=t["ret_bp"].mean(),
                                 pf=float(t.loc[t["pnl"] > 0, "pnl"].sum() /
                                          max(-t.loc[t["pnl"] < 0, "pnl"].sum(), 1e-9))))
    pd.DataFrame(rows).to_csv(OUT / "ft15_bymonth.csv", index=False, encoding="utf-8-sig")

    rows = []
    for v in VARIANTS:
        tr = all_tr[v]
        for mode in ("突破", "回归"):
            t = tr[tr["mode"] == mode]
            if len(t):
                rows.append(dict(variant=v, mode=mode, n=len(t), win=(t["pnl"] > 0).mean() * 100,
                                 avg_R=t["R"].mean(), sum_pnl=t["pnl"].sum(), avg_bp=t["ret_bp"].mean(),
                                 avg_hold=t["exit_t"].sub(t["entry_t"]).dt.total_seconds().mean() / 900))
    pd.DataFrame(rows).to_csv(OUT / "ft15_bymode.csv", index=False, encoding="utf-8-sig")

    rows = []
    for v in VARIANTS:
        for p, g in all_tr[v].groupby("prod"):
            rows.append(dict(variant=v, prod=p, n=len(g), avg_R=g["R"].mean(),
                             pnl=g["pnl"].sum(), win=(g["pnl"] > 0).mean() * 100))
    pd.DataFrame(rows).to_csv(OUT / "ft15_byprod.csv", index=False, encoding="utf-8-sig")

    say("\n[C] 参数敏感性（在 10 月验证月扫，11 月只做确认）")
    grid = []
    for hold in (8, 16):
        for dev in (1.0, 1.5):
            for expand in (1.2, 1.4):
                for cm in (2.0, 4.0):
                    for v in VARIANTS:
                        tr = run(data, v, hold=hold, dev=dev, expand=expand, cost_mult=cm)
                        if len(tr) == 0:
                            continue
                        tr["exit_t"] = pd.to_datetime(tr["exit_t"]); tr["entry_t"] = pd.to_datetime(tr["entry_t"])
                        R = tr["pnl"] / tr["risk"]
                        for tag, lo, hi in (("val", "2026-10-01", "2026-10-31"), ("test", "2026-11-01", "2026-11-30")):
                            t = tr[(tr["exit_t"] >= lo) & (tr["exit_t"] <= hi)]
                            if len(t):
                                grid.append(dict(hold=hold, dev=dev, expand=expand, cost_mult=cm, variant=v,
                                                 period=tag, n=len(t), avg_R=(t["pnl"] / t["risk"]).mean(),
                                                 sum_pnl=t["pnl"].sum()))
    G = pd.DataFrame(grid)
    G.to_csv(OUT / "ft15_grid.csv", index=False, encoding="utf-8-sig")
    say(G[G["period"] == "val"].groupby("variant")["avg_R"].describe().round(4).to_string())

    say("\n[D] 成本敏感性")
    rows = []
    for ct in (0.5, 2.0, 4.0):
        for v in VARIANTS:
            tr = run(data, v, cost_ticks=ct)
            if len(tr) == 0:
                continue
            rows.append(dict(cost_ticks=ct, variant=v, n=len(tr),
                             avg_R=float((tr["pnl"] / tr["risk"]).mean()), sum_pnl=float(tr["pnl"].sum()),
                             avg_bp=float(tr["ret_bp"].mean())))
    pd.DataFrame(rows).to_csv(OUT / "ft15_cost.csv", index=False, encoding="utf-8-sig")

    say("\n[E] 区块 bootstrap（按品种重抽，比较 avg_R）")
    rng = np.random.default_rng(3)

    def boot(a, b, n=2000):
        m = min(len(a), len(b))
        d = np.array([a[rng.integers(0, len(a), m)].mean() - b[rng.integers(0, len(b), m)].mean()
                      for _ in range(n)])
        return dict(mean=float(d.mean()), p05=float(np.percentile(d, 5)),
                    p95=float(np.percentile(d, 95)), pos=float((d > 0).mean() * 100))

    R = {v: all_tr[v]["R"].to_numpy() for v in VARIANTS}
    bd = dict(ft_vs_base=boot(R["ft"], R["base"]),
              ft_vs_naive=boot(R["ft"], R["naive"]),
              base_vs_naive=boot(R["base"], R["naive"]))
    (OUT / "ft15_boot.json").write_text(json.dumps(bd, ensure_ascii=False, indent=1), encoding="utf-8")
    say(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in bd.items()}, ensure_ascii=False))
    say(f"→ {OUT}")


if __name__ == "__main__":
    main()
