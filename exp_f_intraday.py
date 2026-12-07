"""实验 F：15 分钟级别能预测波动率吗？能的话双买/双卖该怎么下？

数据：D:\\duanxian\\data\\clean\\ag_main_1min.csv（沪银主力 1 分钟，2024-04-08 → 2025-04-07）
      -> 聚合 15 分钟 bar（按 trading_day + session 内序号分组，夜间跨日不会错位）

关键设计（第一版踩过的坑）：
  1. **匹配窗口**：当前 RV 与未来 RV 必须用同样根数（各 h 根）计算，否则「过去 10 根 vs 未来 4 根」
     会凭空产生一个水平差，看起来像"做空波动很赚钱"。
  2. **必须整窗有效**：跨休市/换日的窗口直接丢，不用 nanmean 硬凑（少根数会让 RV 系统性偏低）。

目标：未来 h 根 15min bar 的已实现波动率（年化 %）
基准：persistence(当前 RV_h) / EWMA(0.94) / 季节性乘数 / AR(1)
模型：TimesFM 单变量（输入为季节调整后的 RV_h，输出乘回季节乘数）/ + 价格类协变量
交易：pos = sign(预测 − 当前) → +1 做多波动(双买) / −1 做空波动(双卖)，
      payoff = pos × (未来 RV − 当前 RV)，单位「波动率点」；并给出「永远做空波动」的基准
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

SRC = r"D:\duanxian\data\clean\ag_main_1min.csv"
BAR = 15
CTX = 480
HORIZONS = [4, 16]
TEST_FRAC = 0.45


def say(m=""):
    print(m, flush=True)


# ------------------------------------------------------------------ 数据
def build_bars():
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d.sort_values("datetime").reset_index(drop=True)
    d["seq"] = d.groupby(["trading_day", "session"], observed=True).cumcount()
    d["bucket"] = d.seq // BAR
    b = (d.groupby(["trading_day", "session", "bucket"], observed=True)
           .agg(datetime=("datetime", "last"), close=("close", "last")).reset_index())
    b = b.sort_values("datetime").reset_index(drop=True)
    b["slot"] = b.groupby("trading_day", observed=True).cumcount()
    b["ret"] = np.log(b.close).diff()
    first = b.groupby(["trading_day", "session"], observed=True).cumcount() == 0
    b.loc[first, "ret"] = np.nan                     # 休市跳空不算收益
    b["abs_ret"] = b.ret.abs() * 100
    b["mom4"] = np.log(b.close / b.close.shift(4)) * 100
    return b


def seasonal_table(b, h):
    """按日内时段 slot 算「滚动 20 日相对波动乘数」（shift(1) 保证不含当天）。"""
    sq = b.ret ** 2
    rv = np.sqrt(sq.rolling(h, min_periods=h).mean())
    tmp = b.assign(rv=rv)
    piv = tmp.pivot_table(index="trading_day", columns="slot", values="rv")
    day = tmp.groupby("trading_day", observed=True)["rv"].mean()
    ratio = piv.div(day, axis=0)
    seas = ratio.rolling(20, min_periods=8).mean().shift(1).stack().rename("seas").reset_index()
    return seas


def windows(b, h, bpy):
    """当前 / 未来 h 根「有效」15min 收益的已实现波动率（跳过休市跳空，不硬凑窗口）。

    做法：把有效收益压缩成一个连续序列，用 searchsorted 定位"截至第 i 根 bar 已出现多少根
    有效收益"，再取最近 h 根 / 接下来 h 根。这样跨夜盘、跨休息都不会断窗。
    """
    pos = np.where(b.ret.notna().to_numpy())[0]          # 有效收益所在的 bar 位置
    sq = (b.ret.to_numpy() ** 2)[pos]                    # 对应的平方收益
    k = np.searchsorted(pos, np.arange(len(b)), side="right")   # 截至 bar i 的有效收益根数
    cs = np.r_[0.0, np.cumsum(sq)]
    now = np.full(len(b), np.nan)
    fwd = np.full(len(b), np.nan)
    ok_now = k >= h
    now[ok_now] = np.sqrt((cs[k[ok_now]] - cs[k[ok_now] - h]) / h)
    ok_fwd = (k + h) <= len(sq)
    fwd[ok_fwd] = np.sqrt((cs[k[ok_fwd] + h] - cs[k[ok_fwd]]) / h)
    b["rv_now"] = now * np.sqrt(bpy) * 100
    b["rv_fwd"] = fwd * np.sqrt(bpy) * 100
    b["rv_now_sa"] = b.rv_now / b.seas
    return b


# ------------------------------------------------------------------ 预测
def run_models(b, h, origins):
    cache = os.path.join(L.OUT, f"expF_fc_{h}.csv")
    if os.path.exists(cache):
        d = pd.read_csv(cache)
        say(f"    forecast loaded from cache ({len(d)})")
        return {c: d[c].to_numpy(float) for c in d.columns if c != "date"}
    Y = b.rv_now_sa.to_numpy(float)
    Yf = np.nan_to_num(Y, nan=float(np.nanmean(Y)))
    po = b[["abs_ret", "mom4"]].fillna(0.0).to_numpy(np.float32)
    out = {}
    for name, use_po in [("TimesFM uni", False), ("TimesFM + price cov", True)]:
        t0 = time.time()
        model = L.get_model()
        preds, _l, _hh = L.predict(model, L.build_ctx(Yf, origins, CTX),
                                   L.build_cov(po, origins, CTX) if use_po else None,
                                   None, h)
        out[name] = np.array([np.asarray(p, float)[:h].mean() * b.seas.iloc[i]
                              for p, i in zip(preds, origins)])
        say(f"    {name:<22} {time.time() - t0:5.0f}s")
    pd.DataFrame({"date": [b.datetime.iloc[i] for i in origins], **out}).to_csv(
        cache, index=False, encoding="utf-8")
    return out


def main():
    say("=" * 108)
    say("EXPERIMENT F — 15-min realized volatility forecast (ag / silver main), matched-window design")
    say("=" * 108)
    b = build_bars()
    n_days = b.trading_day.nunique()
    bpd = len(b) / n_days
    bpy = bpd * 244
    say(f"1min -> {BAR}min: {len(b)} bars, {n_days} days, {bpd:.1f} bars/day, {bpy:.0f} bars/year")
    say(f"span {b.datetime.iloc[0]} -> {b.datetime.iloc[-1]}")

    acc_rows, trade_rows, seas_out = [], [], None
    for h in HORIZONS:
        b = b.drop(columns=[c for c in b.columns if c.startswith("seas")], errors="ignore")
        b = b.merge(seasonal_table(b, h), on=["trading_day", "slot"], how="left")
        b["seas"] = b["seas"].fillna(1.0).clip(0.5, 2.0)
        b = windows(b, h, bpy)
        if seas_out is None:
            t = b.groupby("slot").agg(rv=("rv_now", "mean"), n=("rv_now", "size")).reset_index()
            t["rel"] = t.rv / t.rv.mean()
            seas_out = t
            say(f"intraday seasonality: max {t.rel.max():.2f}x (slot {int(t.loc[t.rel.idxmax(), 'slot'])})"
                f"  min {t.rel.min():.2f}x (slot {int(t.loc[t.rel.idxmin(), 'slot'])})")

        n = len(b)
        i0 = int(n * TEST_FRAC)
        origins = [i for i in range(max(i0, CTX + 60), n - h, h)]
        say(f"\nh={h}: origins {len(origins)}  {b.datetime.iloc[origins[0]]} -> "
            f"{b.datetime.iloc[origins[-1]]}  (RV_now mean {np.nanmean(b.rv_now.iloc[origins]):.1f}%, "
            f"RV_fwd mean {np.nanmean(b.rv_fwd.iloc[origins]):.1f}%)")

        mods = run_models(b, h, origins)
        now = b.rv_now.to_numpy(float)[origins]
        fwd = b.rv_fwd.to_numpy(float)[origins]
        ew = (np.sqrt((b.ret ** 2).ewm(alpha=0.06, adjust=False, min_periods=h).mean())
              * np.sqrt(bpy) * 100).to_numpy(float)[origins]
        ysa = b.rv_now_sa.to_numpy(float)
        ar1 = np.array([L.ar1_forecast(np.nan_to_num(ysa[i - CTX + 1:i + 1],
                                                     nan=float(np.nanmean(ysa[i - 60:i + 1]))), h).mean()
                        * b.seas.iloc[i] for i in origins])
        preds = {"persistence RV_h": now, "EWMA(0.94)": ew,
                 "seasonal RV×mult": now * b.seas.to_numpy(float)[origins], "AR(1)": ar1, **mods}

        drift = np.nanmean(fwd - now)
        for nm, p in preds.items():
            ok = np.isfinite(p) & np.isfinite(fwd) & np.isfinite(now)
            ae = p[ok] - fwd[ok]
            pos = np.where(ok, np.sign(p - now), 0.0)
            pay = np.where(ok, pos * (fwd - now), np.nan)
            pay = pay[np.isfinite(pay)]
            acc_rows.append(dict(h=h, variant=nm, n=int(ok.sum()),
                                 mae=float(np.abs(ae).mean()), bias=float(ae.mean()),
                                 corr=float(np.corrcoef(p[ok], fwd[ok])[0, 1]),
                                 hit_dir=float(np.mean(np.sign(p[ok] - now[ok]) ==
                                                       np.sign(fwd[ok] - now[ok])) * 100),
                                 _p=p, _ok=ok))
            # 交易层：与「同平均方向的常数仓」比较，剥离无条件漂移
            if len(pay):
                dirbar = float(np.mean(pos[ok]))
                trade_rows.append(dict(h=h, variant=nm, trades=len(pay),
                                       avg_dir=dirbar,
                                       pay=float(np.nanmean(pay)),
                                       pay_const=dirbar * drift,
                                       skill=float(np.nanmean(pay) - dirbar * drift),
                                       total=float(np.nansum(pay)),
                                       hit=float((pay > 0).mean() * 100),
                                       t=float(np.nanmean(pay) / (np.nanstd(pay) /
                                                                  np.sqrt(len(pay))))))
        # 无条件基准：永远做空波动
        trade_rows.append(dict(h=h, variant="[bench] always SHORT vol", trades=int(np.isfinite(fwd - now).sum()),
                               avg_dir=-1.0, pay=-drift, pay_const=-drift, skill=0.0,
                               total=float(-np.nansum(fwd - now)), hit=float(np.nanmean((fwd - now) < 0) * 100),
                               t=np.nan))

    R = pd.DataFrame(acc_rows)
    zs = []
    for h in HORIZONS:
        g = R[R.h == h]
        base = g[g.variant.str.startswith("persistence")].iloc[0]
        for _, r in g.iterrows():
            if r.variant.startswith("persistence"):
                zs.append(np.nan)
                continue
            d = (base["_p"] - r["_p"])
            d = d[np.isfinite(d) & base["_ok"]]
            se = d.std(ddof=1) / np.sqrt(len(d))
            zs.append(d.mean() / se if se > 0 else np.nan)
    R["z"] = zs
    S = R.drop(columns=[c for c in R.columns if c.startswith("_")])
    S.to_csv(os.path.join(L.OUT, "expF_intraday.csv"), index=False, encoding="utf-8")
    T = pd.DataFrame(trade_rows)
    T.to_csv(os.path.join(L.OUT, "expF_intraday_trade.csv"), index=False, encoding="utf-8")
    if seas_out is not None:
        seas_out.to_csv(os.path.join(L.OUT, "expF_intraday_seasonality.csv"),
                        index=False, encoding="utf-8")

    say("")
    say("=" * 108)
    say("F1 精度（样本外，匹配窗口）")
    say(f"{'h':<4}{'variant':<24}{'n':>6}{'MAE':>8}{'bias':>8}{'corr':>7}{'vs persist':>12}"
        f"{'z':>7}{'方向%':>7}")
    for h in HORIZONS:
        g = S[S.h == h]
        base = g[g.variant.str.startswith("persistence")].mae.iloc[0]
        for _, r in g.iterrows():
            say(f"{h:<4}{r['variant']:<24}{r.n:>6}{r.mae:>8.2f}{r.bias:>+8.2f}{r['corr']:>7.3f}"
                f"{(1 - r.mae / base) * 100:>11.0f}%{(r['z'] if np.isfinite(r['z']) else 0):>+7.2f}"
                f"{r.hit_dir:>7.0f}")
    say("")
    say("F2 交易层：预测 vs 当前 -> 双买(+1)/双卖(-1)，payoff 单位 = 波动率点")
    say(f"{'h':<4}{'variant':<24}{'trades':>7}{'avgDir':>8}{'每次':>8}{'常数仓部分':>11}"
        f"{'选时贡献':>9}{'累计':>9}{'胜率%':>7}")
    for h in HORIZONS:
        for _, r in T[T.h == h].iterrows():
            say(f"{h:<4}{r['variant']:<24}{int(r.trades):>7}{r.avg_dir:>+8.2f}{r.pay:>+8.2f}"
                f"{r.pay_const:>+11.2f}{r.skill:>+9.2f}{r.total:>+9.0f}{r.hit:>7.0f}")
    say("")
    say("saved -> outputs/expF_intraday.csv / expF_intraday_trade.csv / "
        "expF_intraday_seasonality.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
