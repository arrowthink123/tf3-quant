"""海龟 CTA × TimesFM：用「预测点位斜率」开仓/加仓，「预测波动」定止损与手数。

品种：商品期货里按（因果）趋势信噪比每月选 Top-10（与 §11.182「趋势 Top10」同规则）
规则：
    突破：昨收 > 过去 20 日最高（做多）/ < 最低（做空）
    斜率过滤：要求预测未来 20 日的斜率同向（model 版本才用）
    止损：2 × 预测日波动 × 价格（classic 版用 2×ATR20）
    手数：每单位风险 0.5% × 1000 万 / 止损距离
    加仓：浮盈 ≥ 0.5 × 止损距离、斜率仍同向、且预测波动/当前波动 < 1.2 → 加 1 单位（最多 4）
    离场：止损 / 10 日反向通道 / 掉出 Top-10
    成本：单边 2bp
样本：2026-01-02 ~ 2026-11-18（模型训练截止 2025-12-31，全部样本外）

四个版本 + 两个交叉（归因用）：
    classic  纯海龟（ATR 止损、无模型）
    base     零样本斜率 + 零样本波动
    ft       微调斜率(px_d87) + 微调波动(rvD_d87)
    mix_vol  零样本斜率 + 微调波动   → 只换波动，看波动预测的增益
    mix_slope 微调斜率 + 零样本波动  → 只换斜率，看斜率预测的增益

用法 .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\turtle_tf.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "tf_leg_tab" if False else BASE / "tf_leg_lab" / "out"

import numpy as np
import pandas as pd

from v4.data import ohlc_long_clean

START, END = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-11-18")
EQ0 = 1e7
RISK = 0.005
MAX_UNITS = 4
STOP_K = 2.0
CH_EXIT = 10
COST_BP = 2.0
TOPN = 10
FIN = {"IF", "IM", "IH", "IC", "T", "TF", "TL", "TS"}
VARIANTS = ["classic", "naive", "base", "ft", "mix_vol", "mix_slope"]
CN = {"classic": "纯海龟（无模型）", "naive": "自身过去 20 日斜率 + 零样本波动",
      "base": "零样本（斜率+波动）", "ft": "微调（斜率+波动）",
      "mix_vol": "零样本斜率 + 微调波动", "mix_slope": "微调斜率 + 零样本波动"}


def say(*a):
    print(*a, flush=True)


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    eq = np.cumprod(1 + r.to_numpy())
    yrs = len(r) / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = r.std(ddof=1)
    mo = (1 + r).resample("ME").prod() - 1
    return dict(cagr=cagr * 100, vol=sd * np.sqrt(252) * 100, mdd=mdd * 100,
                calmar=(cagr / abs(mdd)) if mdd < 0 else np.nan,
                sharpe=(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                total=(eq[-1] - 1) * 100, worst_month=float(mo.min() * 100),
                win_days=(r > 0).mean() * 100, days=len(r))


def load():
    """主力连续日线（main_vendor：2005~2026，78 品种，OHLC 完整）。"""
    d = pd.read_parquet(BASE / "db/tables/main_vendor.parquet",
                        columns=["date", "prod", "open", "high", "low", "close", "volume"])
    d["date"] = pd.to_datetime(d["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    d = d.dropna(subset=["open", "high", "low", "close"]).sort_values(["prod", "date"])
    d = d[d["close"] > 0]
    wide = {k: d.pivot_table(index="date", columns="prod", values=v, aggfunc="last")
            for k, v in (("close", "close"), ("open", "open"), ("high", "high"), ("low", "low"))}
    C, O, H, L = wide["close"], wide["open"], wide["high"], wide["low"]
    spec = pd.read_parquet(BASE / "db/tables/products.parquet", columns=["prod", "mult"])
    spec["prod"] = spec["prod"].str.upper()
    mult = spec.drop_duplicates("prod").set_index("prod")["mult"]

    vol = pd.read_parquet(OUT / "fc_panel.parquet")
    px = pd.concat([pd.read_parquet(OUT / "px_panel.parquet"),
                    pd.read_parquet(OUT / "px_panel_ft.parquet")])
    return C, O, H, L, mult, vol, px


def signal_frames(vol: pd.DataFrame, px: pd.DataFrame, C: pd.DataFrame):
    """周频 → 日频（ffill）；返回 {名字: DataFrame}"""
    out = {}
    for tag, m in (("base", "base"), ("ft", "ft")):
        v = vol[vol["model"] == m].pivot_table(index="date", columns="prod", values="rv_hat20")
        n = vol[vol["model"] == m].pivot_table(index="date", columns="prod", values="rv_now")
        s = px[px["model"] == ("base" if tag == "base" else "ftpx")].pivot_table(
            index="date", columns="prod", values="slope20")
        out[tag] = dict(sig=(v / np.sqrt(252)), ratio=(v / n), slope=s)
    # 交叉 + 自身动量对照
    out["mix_vol"] = dict(sig=out["ft"]["sig"], ratio=out["ft"]["ratio"], slope=out["base"]["slope"])
    out["mix_slope"] = dict(sig=out["base"]["sig"], ratio=out["base"]["ratio"], slope=out["ft"]["slope"])
    past = (np.log(C) - np.log(C.shift(20))) / 20.0
    out["naive"] = dict(sig=out["base"]["sig"], ratio=out["base"]["ratio"], slope=past)
    idx = C.index
    for d in out.values():
        for k in d:
            d[k] = d[k].reindex(idx.union(d[k].index)).ffill().reindex(idx)
    return out


def top10(C: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """每月末按 126 日趋势信噪比选 Top10（因果）。"""
    prods = [p for p in C.columns if p not in FIN]
    lp = np.log(C[prods])
    vol126 = lp.diff().rolling(126).std() * np.sqrt(126)
    marks = pd.Series(dates).groupby(dates.to_period("M")).max().tolist()
    sel = {}
    for i, d in enumerate(marks[:-1]):
        nxt = marks[i + 1]
        hist = lp.loc[:d]
        if len(hist) < 130:
            continue
        snr = (hist.iloc[-1] - hist.iloc[-127]).abs() / vol126.loc[d].replace(0, np.nan)
        sel[(d, nxt)] = list(snr.dropna().sort_values(ascending=False).index[:TOPN])
    return sel


def in_top10(sel: dict, d: pd.Timestamp, p: str) -> bool:
    for (lo, hi), lst in sel.items():
        if lo < d <= hi:
            return p in lst
    return False


def run(C, O, H, L, mult, S, sel, variant: str, cost_bp: float = COST_BP):
    dates = C.index[(C.index >= START) & (C.index <= END)]
    pnl = pd.Series(0.0, index=dates)
    atr20 = (H - L).rolling(20).mean()
    trades = []
    prods = [p for p in C.columns if p not in FIN]

    for p in prods:
        c, o, h, l = C[p], O[p], H[p], L[p]
        hi20 = h.rolling(20).max().shift(1)
        lo20 = l.rolling(20).min().shift(1)
        hi10 = h.rolling(CH_EXIT).max().shift(1)
        lo10 = l.rolling(CH_EXIT).min().shift(1)
        if variant == "classic":
            stop_sig = 2.0 * atr20[p]
            slope = pd.Series(0.0, index=C.index)
            ratio = pd.Series(1.0, index=C.index)
        else:
            d = S[variant]
            sig = d["sig"][p] if p in d["sig"].columns else pd.Series(np.nan, index=C.index)
            stop_sig = STOP_K * sig * c
            slope = d["slope"][p] if p in d["slope"].columns else pd.Series(0.0, index=C.index)
            ratio = d["ratio"][p] if p in d["ratio"].columns else pd.Series(1.0, index=C.index)
        m = float(mult.get(p, np.nan))
        if not np.isfinite(m):
            continue

        def fee(q, px, m=m):
            return q * m * px * cost_bp / 1e4

        pos, units, uid = 0, [], 0
        for i in range(1, len(dates)):
            d, dp = dates[i], dates[i - 1]
            rj = abs(o.loc[d] / c.loc[dp] - 1) if np.isfinite(o.loc[d]) and np.isfinite(c.loc[dp]) else 0.0
            if rj >= 0.05 or not np.isfinite(c.loc[d]):
                continue
            if not in_top10(sel, d, p):
                if units:
                    px = c.loc[d]
                    for u in units:
                        f = fee(u["qty"], px) + fee(u["qty"], u["entry"])
                        v = (px - u["entry"]) * pos * u["qty"] * m - f
                        trades.append(dict(prod=p, side=pos, entry=u["entry"], exit=px, qty=u["qty"],
                                           pnl=v, reason="掉出Top10", unit=u["unit"], uid=u["uid"],
                                           entry_t=dp, exit_t=d))
                        pnl.loc[d] += v
                    units, pos = [], 0
                continue
            px = c.loc[d]
            if units:
                keep = []
                for u in units:
                    st = u["stop"]
                    if (pos > 0 and l.loc[d] <= st) or (pos < 0 and h.loc[d] >= st):
                        fill = min(o.loc[d], st) if pos > 0 else max(o.loc[d], st)
                        f = fee(u["qty"], fill) + fee(u["qty"], u["entry"])
                        v = (fill - u["entry"]) * pos * u["qty"] * m - f
                        trades.append(dict(prod=p, side=pos, entry=u["entry"], exit=fill, qty=u["qty"],
                                           pnl=v, reason="止损", unit=u["unit"], uid=u["uid"],
                                           entry_t=dp, exit_t=d))
                        pnl.loc[d] += v
                    else:
                        keep.append(u)
                        pnl.loc[d] += (px - c.loc[dp]) * pos * u["qty"] * m
                units = keep
                if not units:
                    pos = 0
                elif (pos > 0 and c.loc[dp] < lo10.loc[dp]) or (pos < 0 and c.loc[dp] > hi10.loc[dp]):
                    fill = o.loc[d]
                    for u in units:
                        f = fee(u["qty"], fill) + fee(u["qty"], u["entry"])
                        v = (fill - u["entry"]) * pos * u["qty"] * m - f
                        trades.append(dict(prod=p, side=pos, entry=u["entry"], exit=fill, qty=u["qty"],
                                           pnl=v, reason="通道退出", unit=u["unit"], uid=u["uid"],
                                           entry_t=dp, exit_t=d))
                        pnl.loc[d] += v
                    units, pos = [], 0
                elif len(units) < MAX_UNITS and np.isfinite(stop_sig.loc[dp]) and stop_sig.loc[dp] > 0:
                    u0 = units[0]
                    fav = (c.loc[dp] - u0["entry"]) * pos
                    ok_slope, ok_vol = True, True
                    if variant != "classic":
                        ok_slope = (not np.isfinite(slope.loc[dp])) or (slope.loc[dp] * pos > 0)
                        ok_vol = (not np.isfinite(ratio.loc[dp])) or (ratio.loc[dp] < 1.2)
                    if fav >= 0.5 * abs(u0["entry"] - u0["stop"]) and ok_slope and ok_vol:
                        stop = c.loc[dp] - pos * stop_sig.loc[dp]
                        q = RISK * EQ0 / (abs(stop_sig.loc[dp]) * m)
                        units.append(dict(entry=o.loc[d], stop=stop, qty=q, unit=len(units), uid=uid))
                        pnl.loc[d] -= fee(q, o.loc[d])
            if not units and np.isfinite(hi20.loc[dp]) and np.isfinite(lo20.loc[dp]) \
                    and np.isfinite(stop_sig.loc[dp]) and stop_sig.loc[dp] > 0:
                long_ok, short_ok = c.loc[dp] > hi20.loc[dp], c.loc[dp] < lo20.loc[dp]
                if long_ok or short_ok:
                    side = 1 if long_ok else -1
                    f_ok = True
                    if variant != "classic" and np.isfinite(slope.loc[dp]):
                        f_ok = slope.loc[dp] * side > 0
                    if f_ok:
                        entry = o.loc[d]
                        stop = entry - side * stop_sig.loc[dp]
                        q = RISK * EQ0 / (abs(stop_sig.loc[dp]) * m)
                        uid += 1
                        units = [dict(entry=entry, stop=stop, qty=q, unit=0, uid=uid)]
                        pos = side
                        pnl.loc[d] -= fee(q, entry)
    r = pnl / EQ0
    T = pd.DataFrame(trades)
    return r, T


def main():
    C, O, H, L, mult, vol, px = load()
    S = signal_frames(vol, px, C)
    sel = top10(C, C.index)
    say(f"[data] 品种 {len([p for p in C.columns if p not in FIN])}；Top10 期数 {len(sel)}")

    res, trades = {}, {}
    for v in VARIANTS:
        r, T = run(C, O, H, L, mult, S, sel, v)
        res[v] = r
        trades[v] = T
        say(f"[bt] {v}: {len(T)} 笔记录（含加仓）")
    R = pd.DataFrame(res)
    R.to_parquet(OUT / "turtle_tf_daily.parquet")
    for v in VARIANTS:
        trades[v].to_parquet(OUT / f"turtle_tf_trades_{v}.parquet")

    rows = []
    for v in VARIANTS:
        st = perf(R[v])
        T = trades[v]
        if len(T) == 0 or "reason" not in T.columns:
            rows.append(dict(variant=v, **st, n_entry=0, n_add=0, stops=0, win=np.nan, avg_hold=np.nan))
            continue
        op = T[T["unit"] == 0] if "unit" in T.columns else T
        rows.append(dict(variant=v, **st, n_entry=len(op),
                         n_add=int((T["unit"] > 0).sum()) if "unit" in T.columns else 0,
                         stops=int((T["reason"] == "止损").sum()),
                         win=(op["pnl"] > 0).mean() * 100 if len(op) else np.nan,
                         avg_hold=np.nan))
    S2 = pd.DataFrame(rows)
    S2.to_csv(OUT / "turtle_tf_stats.csv", index=False, encoding="utf-8-sig")
    say(S2.round(3).to_string(index=False))

    # 分月
    M = R.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
    M.to_csv(OUT / "turtle_tf_monthly.csv", encoding="utf-8-sig")
    # 分品种
    rows = []
    for v in VARIANTS:
        T = trades[v][trades[v]["unit"] == 0] if "unit" in trades[v].columns else trades[v]
        for p, g in T.groupby("prod"):
            rows.append(dict(variant=v, prod=p, n=len(g), pnl=g["pnl"].sum(),
                             win=(g["pnl"] > 0).mean() * 100))
    pd.DataFrame(rows).to_csv(OUT / "turtle_tf_byprod.csv", index=False, encoding="utf-8-sig")

    # bootstrap（按日分块）比较 ft vs base / classic
    rng = np.random.default_rng(5)

    def boot(a, b, n=2000, block=10):
        a = pd.Series(a).dropna(); b = pd.Series(b).reindex(a.index).dropna(); a = a.reindex(b.index)
        nb = int(np.ceil(len(a) / block)); d = []
        for _ in range(n):
            st = rng.integers(0, len(a) - block + 1, nb)
            ii = np.concatenate([np.arange(s, s + block) for s in st])[:len(a)]
            ca = perf(pd.Series(a.to_numpy()[ii], index=a.index[ii]))["calmar"]
            cb = perf(pd.Series(b.to_numpy()[ii], index=b.index[ii]))["calmar"]
            d.append(cb - ca)
        d = np.array(d)
        return dict(mean=float(d.mean()), p05=float(np.percentile(d, 5)),
                    p95=float(np.percentile(d, 95)), pos=float((d > 0).mean() * 100))

    bt = dict(ft_vs_base=boot(R["base"], R["ft"]),
              ft_vs_classic=boot(R["classic"], R["ft"]),
              vol_effect=boot(R["base"], R["mix_vol"]),
              slope_effect=boot(R["base"], R["mix_slope"]))
    (OUT / "turtle_tf_boot.json").write_text(json.dumps(bt, ensure_ascii=False, indent=1), encoding="utf-8")
    say(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in bt.items()}, ensure_ascii=False))

    # 成本敏感性（直接在回测里按不同单边成本重算）
    rows = []
    for bp in (0.0, 2.0, 5.0):
        for v in ("classic", "base", "ft"):
            rr, _ = run(C, O, H, L, mult, S, sel, v, cost_bp=bp)
            rows.append(dict(cost_bp=bp, variant=v, **{k: perf(rr)[k] for k in ("cagr", "mdd", "calmar")}))
    pd.DataFrame(rows).to_csv(OUT / "turtle_tf_cost.csv", index=False, encoding="utf-8-sig")

    # 结构敏感性：止损倍数 × Top-N
    global STOP_K, TOPN
    rows = []
    for sk in (1.5, 2.0, 2.5):
        for n in (5, 10, 15):
            STOP_K, TOPN = sk, n
            sel2 = top10(C, C.index)
            for v in ("classic", "base", "ft"):
                rr, _ = run(C, O, H, L, mult, S, sel2, v)
                rows.append(dict(stop_k=sk, topn=n, variant=v, **{k: perf(rr)[k] for k in ("cagr", "mdd", "calmar")}))
    STOP_K, TOPN = 2.0, 10
    pd.DataFrame(rows).to_csv(OUT / "turtle_tf_sens.csv", index=False, encoding="utf-8-sig")
    say(f"→ {OUT}")


if __name__ == "__main__":
    main()
