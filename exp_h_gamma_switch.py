"""实验 H：Gamma 开关 —— 用「预测的波动率」决定"这一段要不要做多 gamma（买入并动态对冲）"。

经济学：持有 delta 对冲的平值跨式，一段时间的收益 ≈ vega × (该段实际 RV − 进场 IV)（波动率点）。
        所以「该不该持有」= 预测的该段 RV 是否明显高于进场 IV。

口径（关键，第一版踩过坑）：
  * 持有单位 = **一个交易日**（夜盘 21:00 → 次日 15:00，含盘中两个休息跳空），
    这样比较对象才是「当天全部方差 vs 当天进场 IV」，而不是"一个时段 vs 30 天 IV"（差在隔夜）。
  * RV 用当天所有 15 分钟收益（含跳空收益）计算并年化；IV 用商品期权链 ag 近月 ATM IV（日频）。
  * 对冲成本按每段固定扣（默认 0.5 波动率点），并给 0.5/1/1.5/2 四档敏感性。

数据：沪银 ag 主力 1 分钟 → 15 分钟（2024-04-08 ~ 2025-04-07，242 个交易日）
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

CTX = 120              # 120 个交易日上下文（样本只有 242 天）
HEDGE_COST = 0.5
COSTS = [0.5, 1.0, 1.5, 2.0]


def say(m=""):
    print(m, flush=True)


def load_days():
    d = pd.read_csv(r"D:\duanxian\data\clean\ag_main_1min.csv", encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d.sort_values("datetime").reset_index(drop=True)
    d["seq"] = d.groupby(["trading_day", "session"], observed=True).cumcount()
    d["bucket"] = d.seq // 15
    b = (d.groupby(["trading_day", "session", "bucket"], observed=True)
           .agg(datetime=("datetime", "last"), close=("close", "last")).reset_index())
    b = b.sort_values("datetime").reset_index(drop=True)
    b["ret"] = np.log(b.close).diff()               # 含休息/隔夜跳空（同一合约，真实方差）
    b["trading_day"] = pd.to_datetime(b.trading_day)
    n_per_day = b.groupby("trading_day").size().median()
    bpy = n_per_day * 244

    day = b.groupby("trading_day", observed=True).agg(
        n=("ret", "count"), mean_sq=("ret", lambda s: np.nanmean(s ** 2)),
        start=("datetime", "min"), end=("datetime", "max")).reset_index()
    day["rv"] = np.sqrt(day.mean_sq) * np.sqrt(bpy) * 100

    C = L.add_comm_features(pd.read_parquet(os.path.join(L.OUT, "commodity_chain.parquet")))
    iv = C[C["prod"] == "ag"][["date", "iv_pct"]].rename(columns={"date": "trading_day"})
    day = day.merge(iv, on="trading_day", how="left").dropna(subset=["rv", "iv_pct"])
    return day.reset_index(drop=True), bpy


def main():
    say("=" * 104)
    say("EXPERIMENT H — gamma switch (long delta-hedged straddle only when predicted RV > IV)")
    say("=" * 104)
    day, bpy = load_days()
    say(f"days {len(day)}  {day.trading_day.iloc[0].date()} -> {day.trading_day.iloc[-1].date()}"
        f"  ({bpy:.0f} bars/year)")
    gap = day.rv - day.iv_pct
    say(f"日 RV 均值 {day.rv.mean():.1f}%  |  ATM IV 均值 {day.iv_pct.mean():.1f}%  |  "
        f"RV>IV 的天数占比 {(gap > 0).mean() * 100:.0f}%  |  平均 RV-IV {gap.mean():+.2f} 波动率点")
    say(f"(做多 gamma 的无脑期望 = 每段 {gap.mean():+.2f} 点, 扣 {HEDGE_COST:.1f} 点对冲成本后 "
        f"{gap.mean() - HEDGE_COST:+.2f} 点)")

    i0 = CTX + 5
    origins = np.arange(i0, len(day) - 1)
    Y = day.rv.to_numpy(float)
    t0 = time.time()
    model = L.get_model()
    preds, _l, _hh = L.predict(model, L.build_ctx(Y, origins, CTX), None, None, 1)
    fc = np.array([np.asarray(p, float)[0] for p in preds])
    say(f"TimesFM forecast {time.time() - t0:.0f}s / {len(origins)} days")
    ivv = day.iv_pct.to_numpy(float)[origins]
    say(f"IV - 预测RV: 均值 {np.mean(ivv - fc):+.2f} 波动率点;  >0 占比 "
        f"{np.mean(ivv - fc > 0) * 100:.0f}%;  >4 占比 {np.mean(ivv - fc > 4) * 100:.0f}%")
    ewma = pd.Series(Y).ewm(alpha=0.06, adjust=False).mean().to_numpy()
    real = Y[origins + 1]
    iv = day.iv_pct.to_numpy(float)[origins]
    now = Y[origins]

    # ---- 1) 无条件对照
    pay_short = iv - real            # 卖 gamma：收 IV 付 RV
    pay_long = real - iv
    # ---- 2) 信号质量：模型算的 VRP 能不能预测"事后真实的 VRP"
    sig_m = iv - fc                  # 模型口径（IV - 预测RV）
    sig_n = iv - now                 # 传统口径（IV - 当前RV）
    sig_e = iv - ewma[origins]
    reali = iv - real                # 事后真实的 VRP
    def spear(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        ra = pd.Series(a[ok]).rank().to_numpy()
        rb = pd.Series(b[ok]).rank().to_numpy()
        return float(np.corrcoef(ra, rb)[0, 1])

    rho_m, rho_n, rho_e = spear(sig_m, reali), spear(sig_n, reali), spear(sig_e, reali)
    say("")
    say("H0 信号质量：'预测的 VRP' 能不能预测 '事后真实的 VRP'")
    say(f"  corr(模型: IV-预测RV , 真实 IV-RV) = {np.corrcoef(sig_m, reali)[0, 1]:+.3f}"
        f"   Spearman {rho_m:+.3f}")
    say(f"  corr(传统: IV-当前RV , 真实 IV-RV) = {np.corrcoef(sig_n, reali)[0, 1]:+.3f}"
        f"   Spearman {rho_n:+.3f}")
    say(f"  corr(EWMA: IV-EWMA   , 真实 IV-RV) = {np.corrcoef(sig_e, reali)[0, 1]:+.3f}"
        f"   Spearman {rho_e:+.3f}")

    def rank_pct(x, w=60):
        s = pd.Series(x)
        return s.rolling(w, min_periods=20).apply(
            lambda a: float((a[:-1] < a[-1]).mean()) if len(a) > 1 else np.nan, raw=True).to_numpy()

    rm, rn, re_ = rank_pct(sig_m), rank_pct(sig_n), rank_pct(sig_e)
    rules = {
        "① 一直做多 gamma": (np.ones(len(origins), bool), 1.0),
        "② 一直做空 gamma": (np.ones(len(origins), bool), -1.0),
        "③ 做多: 预测RV > IV": (fc > iv, 1.0),
        "④ 做多: 预测RV > 当前RV+2": (fc > now + 2.0, 1.0),
        "⑤ 做空: 模型VRP分位>50%": (rm > 0.5, -1.0),
        "⑥ 做空: 模型VRP分位>75%": (rm > 0.75, -1.0),
        "⑦ 做空: 传统VRP分位>50%": (rn > 0.5, -1.0),
        "⑧ 做空: EWMA-VRP分位>50%": (re_ > 0.5, -1.0),
    }
    rows = []
    per_year = 244.0
    for nm, (on, sgn) in rules.items():
        on = np.where(np.isfinite(rm if "模型" in nm else rn), on, False) if (
            "分位" in nm) else on
        pay = sgn * (real - iv) - HEDGE_COST
        pnl = np.where(on, pay, 0.0)
        held = pnl[on]
        rows.append(dict(rule=nm, held=int(on.sum()), of=len(on), share=on.mean() * 100,
                         per_held=float(held.mean()) if len(held) else np.nan,
                         total=float(pnl.sum()),
                         hit=float((held > 0).mean() * 100) if len(held) else np.nan,
                         sharpe=float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(per_year))
                         if pnl.std() > 0 else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(L.OUT, "expH_gamma_switch.csv"), index=False, encoding="utf-8")
    pd.DataFrame(dict(date=day.trading_day.iloc[origins + 1].to_numpy(), rv=real, iv=iv,
                      fc=fc, ewma=ewma[origins], rv_now=now, rank_model=rm,
                      rank_naive=rn)).to_csv(os.path.join(L.OUT, "expH_days.csv"),
                                             index=False, encoding="utf-8")

    say("")
    say("=" * 104)
    say(f"H 结果（P&L 单位 = 波动率点/段，已扣对冲成本 {HEDGE_COST:.1f}）")
    say(f"{'规则':<30}{'持有':>6}{'占比%':>7}{'每段':>8}{'累计':>9}{'胜率%':>7}{'Sharpe':>8}")
    for _, r in R.iterrows():
        say(f"{r.rule:<30}{r.held:>6}{r.share:>7.0f}{r.per_held:>+8.2f}{r.total:>+9.1f}"
            f"{r.hit:>7.0f}{(r.sharpe if np.isfinite(r.sharpe) else 0):>+8.2f}")
    say("")
    say("成本敏感性（每段对冲成本，波动率点）—— 表内为累计 P&L")
    say(f"{'规则':<30}" + "".join(f"{c:>9.1f}" for c in COSTS))
    for nm, (on, sgn) in rules.items():
        line = f"{nm:<30}"
        for c in COSTS:
            line += f"{np.where(on, sgn * (real - iv) - c, 0.0).sum():>9.1f}"
        say(line)
    say("")
    say("saved -> outputs/expH_gamma_switch.csv / expH_days.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
