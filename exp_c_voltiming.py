"""实验 C：把「波动率可预测」落成一条真的能跑的策略 —— 波动率择时 / 仓位管理。

规则：每 5 个交易日收盘决策一次
      position = clip(target_vol / 预测的未来 5 日均 RV , FLOOR, CAP)
三个版本：
  raw   不做归一化（直接按目标波动率配杠杆）——注意这会因为 Jensen 效应抬高平均暴露
  norm  用「扩展窗口均值」把平均暴露归一到 1 倍（因果，不看未来），与固定 1 倍仓严格可比
  derisk 只降不升（预测波动 > 1.5×目标才减仓，不加杠杆）——真实风控里最常见的形式
对照组：固定 1 倍仓 / persistence RV10 / EWMA(0.94) / IV30（仅 IF）/
        以及「固定仓位 = 择时法平均仓位」（把平均暴露钉死的关键对照）
成本：单边 0.3bp（IF 手续费量级）
资产：C1 = IF 股指期货；C2 = 商品等权多头篮子（au/MA/TA/SR）
诊断：预测偏差、预测对未来 RV 的相关、仓位与未来收益/未来波动的相关（解释为什么赚/亏）
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

CTX = 480
HOLD = 5
CAP = 2.0
FLOOR = 0.25
COST_BP = 0.3


# ------------------------------------------------------------------ 资产
def asset_if():
    import backtest_covariates as bt
    df = bt.load_panel()
    r = df["close"].pct_change()
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df["ewma"] = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean()) * np.sqrt(252) * 100
    df["ret1"] = r
    po = ["iv30_pct", "skew_pct", "log_hold", "hl_range", "log_vol", "abs_ret"]
    df = df.dropna(subset=["rv10", "abs_ret", "ewma"]).reset_index(drop=True)
    return dict(name="IF index futures", df=df, ret1=df.ret1.to_numpy(np.float64),
                PO=df[po].to_numpy(np.float32),
                iv=df["iv30_pct"], test_start="2022-10-01")


def asset_basket(prods=("au", "MA", "TA", "SR")):
    C = L.add_comm_features(L.load_commodity_chain())
    C = C[C["prod"].isin(list(prods))]
    wide = C.pivot_table(index="date", columns="prod", values="ret")
    wide = wide.dropna()
    feat = C.pivot_table(index="date", columns="prod", values=["iv_pct", "ts_slope", "log_oi"])
    feat = feat.reindex(wide.index).ffill()
    df = pd.DataFrame(index=wide.index)
    df["ret1"] = wide.mean(axis=1)
    df["close"] = (1 + df.ret1).cumprod() * 1000
    r = df.ret1
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["rv20"] = np.sqrt((r ** 2).rolling(20).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df["mom20"] = (df.close / df.close.shift(20) - 1) * 100
    df["ewma"] = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean()) * np.sqrt(252) * 100
    po = [c for c in ["rv20", "abs_ret", "mom20"]]
    df = df.join(feat[[("iv_pct", p) for p in prods]].mean(axis=1).rename("iv_pct"))
    df = df.join(feat[[("ts_slope", p) for p in prods]].mean(axis=1).rename("ts_slope"))
    df = df.join(feat[[("log_oi", p) for p in prods]].mean(axis=1).rename("log_oi"))
    cols = po + ["iv_pct", "ts_slope", "log_oi"]
    df[cols] = df[cols].ffill().fillna(0.0)
    df = df.dropna(subset=["rv10", "abs_ret", "ewma"]).reset_index().rename(columns={"index": "date"})
    return dict(name="commodity basket (" + "/".join(prods) + ")", df=df,
                ret1=df.ret1.to_numpy(np.float64), PO=df[cols].to_numpy(np.float32),
                iv=df["iv_pct"], test_start="2023-06-01")


# ------------------------------------------------------------------ 模拟
def simulate(pos, rebal, ret1, n, cost_bp=COST_BP):
    tr = np.zeros(n)
    for k, i in enumerate(rebal):
        tr[i + 1:i + 1 + HOLD] = pos[k]
    eq = np.ones(n)
    for d in range(rebal[0] + 1, n):
        c = abs(tr[d] - tr[d - 1]) * cost_bp * 1e-4
        eq[d] = eq[d - 1] * (1 - c) * (1 + tr[d] * ret1[d])
    return eq, tr


def stats(eq, tr, rebal, target):
    seg = eq[rebal[0]:]
    days = len(seg) - 1
    r = np.diff(seg) / seg[:-1]
    ann_ret = ((seg[-1] / seg[0]) ** (252.0 / days) - 1) * 100
    vol = r.std(ddof=1) * np.sqrt(252) * 100
    mdd = float(np.min(seg / np.maximum.accumulate(seg) - 1) * 100)
    tp = np.array([tr[i] for i in rebal])
    return dict(ann_ret=ann_ret, ann_vol=vol, sharpe=ann_ret / vol if vol > 0 else np.nan,
                mdd=mdd, calmar=ann_ret / abs(mdd) if mdd < -1e-9 else np.nan,
                pos=float(tp.mean()), turnover=float(np.mean(np.abs(np.diff(tp)))),
                vol_vs_target=vol / target)


def run_asset(a, hold=HOLD, cap=CAP, floor=FLOOR, verbose=True):
    df = a["df"]
    n = len(df)
    i_start = max(int(df.index[df.date >= pd.Timestamp(a["test_start"])][0]), CTX + 5)
    rebal = list(range(i_start, n - hold, hold))
    ret1 = a["ret1"]
    rv = df.rv10.to_numpy(np.float64)
    target = float(np.median(rv[:i_start]))
    if verbose:
        L.say("")
        L.say("=" * 100)
        L.say(f"[{a['name']}]  sample {df.date.iloc[0].date()} -> {df.date.iloc[-1].date()} "
              f"({n} bars) | test {df.date.iloc[rebal[0]].date()} -> {df.date.iloc[rebal[-1]].date()}"
              f" | {len(rebal)} rebalances | target vol {target:.1f}%")

    model = L.get_model()
    t0 = time.time()
    ctxs = L.build_ctx(rv, rebal, CTX)
    po = L.build_cov(a["PO"], rebal, CTX)
    preds, _lo, _hi = L.predict(model, ctxs, po, None, hold)
    fc = np.array([np.clip(np.asarray(p, float), 1.0, None)[:hold].mean() for p in preds])
    fwd = np.array([np.sqrt((ret1[i + 1:i + 1 + hold] ** 2).mean()) * np.sqrt(252) * 100
                    for i in rebal])
    if verbose:
        L.say(f"  TimesFM forecast {time.time() - t0:.0f}s | mean fc {fc.mean():.1f}% "
              f"| bias {np.mean(fc - fwd):+.2f} vol pt | corr(fc, RV now) "
              f"{np.corrcoef(fc, rv[rebal])[0, 1]:.3f} | corr(fc, FUTURE RV) "
              f"{np.corrcoef(fc, fwd)[0, 1]:.3f}")

    def norm(p):
        cm = np.cumsum(p) / np.arange(1, len(p) + 1)     # 扩展均值（因果）
        q = p / cm
        return np.clip(q, floor, cap)

    rules = {"fixed 1x": np.ones(len(rebal))}
    raw = {}
    srcs = {"TS vol target": fc, "persistence RV10": rv[rebal], "EWMA(0.94)": df.ewma.to_numpy()[rebal]}
    if a.get("iv") is not None:
        srcs["IV30"] = a["iv"].to_numpy()[rebal]
    for nm, s in srcs.items():
        raw[nm] = np.clip(target / s, floor, cap)
        rules["raw " + nm] = raw[nm]
        rules["norm " + nm] = norm(raw[nm])
    # 只降不升
    d = np.clip(target / fc, floor, 1.0)
    rules["derisk-only (TS)"] = d
    # 同平均暴露的固定仓对照
    ctrl = {}
    for nm, p in list(rules.items()):
        if nm == "fixed 1x":
            continue
        cn = f"ctrl: fixed {p.mean():.2f}x == {nm}"
        rules[cn] = np.full(len(rebal), p.mean())
        ctrl[nm] = cn

    rows, curves = [], {}
    for nm, p in rules.items():
        eq, tr = simulate(p, rebal, ret1, n)
        curves[nm] = eq
        m = stats(eq, tr, rebal, target)
        m["strategy"] = nm
        rows.append(m)
    S = pd.DataFrame(rows)[["strategy", "pos", "ann_ret", "ann_vol", "sharpe", "mdd",
                            "calmar", "turnover", "vol_vs_target"]]

    if verbose:
        L.say("")
        L.say(f"  {'strategy':<44}{'avgPos':>8}{'annRet':>9}{'annVol':>9}{'Sharpe':>8}"
              f"{'MDD':>8}{'Calmar':>8}{'vol/tgt':>9}")
        for _, r in S.iterrows():
            if r.strategy.startswith("ctrl"):
                continue
            L.say(f"  {r['strategy']:<44}{r['pos']:>8.2f}{r['ann_ret']:>+8.1f}%{r['ann_vol']:>8.1f}%"
                  f"{r['sharpe']:>+8.2f}{r['mdd']:>7.1f}%{r['calmar']:>8.2f}{r['vol_vs_target']:>8.2f}x")

        L.say("")
        L.say(f"  vs 固定仓（平均暴露相同）  {'Δ annRet':>10}{'Δ vol':>8}{'Δ Sharpe':>10}"
              f"{'Δ MDD':>9}{'t-stat':>8}")
        for nm, cn in ctrl.items():
            x = pd.Series(curves[nm]).pct_change().dropna()
            y = pd.Series(curves[cn]).pct_change().dropna()
            dd = (x - y).dropna()
            se = dd.std(ddof=1) / np.sqrt(len(dd))
            sb = S[S.strategy == nm].iloc[0]
            sc = S[S.strategy == cn].iloc[0]
            L.say(f"  {nm:<44}{sb.ann_ret - sc.ann_ret:>+9.1f}%{sb.ann_vol - sc.ann_vol:>+7.1f}%"
                  f"{sb.sharpe - sc.sharpe:>+10.2f}{sb.mdd - sc.mdd:>+8.1f}%"
                  f"{dd.mean() / se * np.sqrt(len(dd)):>+8.2f}")

        # 为什么赚/亏：仓位与未来收益、未来波动的相关
        fwd5 = np.array([df.close.iloc[min(i + hold, n - 1)] / df.close.iloc[i] - 1 for i in rebal])
        L.say("")
        L.say("  diagnostics (whisper: why it works or fails)")
        for nm in ["norm TS vol target", "norm persistence RV10", "derisk-only (TS)"]:
            p = rules[nm]
            L.say(f"    {nm:<28} corr(pos, next-5d return) {np.corrcoef(p, fwd5)[0, 1]:+.3f}"
                  f"   corr(pos, next-5d vol) {np.corrcoef(p, fwd)[0, 1]:+.3f}"
                  f"   mean pos {p.mean():.2f}")
    return S, curves, df, rebal, rules, fc, fwd


def main():
    L.say("=" * 100)
    L.say("EXPERIMENT C — volatility timing / position sizing")
    L.say("=" * 100)
    allS = []
    for a in (asset_if(), asset_basket()):
        S, curves, df, rebal, rules, fc, fwd = run_asset(a)
        tag = a["name"].split()[0][:8]
        S.insert(0, "asset", a["name"])
        allS.append(S)
        pd.DataFrame(dict(date=df.date.to_numpy(), **curves)).to_csv(
            os.path.join(L.OUT, f"expC_equity_{tag}.csv"), index=False, encoding="utf-8")
        pd.DataFrame(dict(asset=a["name"], date=df.date.iloc[rebal].to_numpy(),
                          ts_fc=fc, future_rv5=fwd, rv10=df.rv10.to_numpy()[rebal],
                          **{k: rules[k] for k in rules})).to_csv(
            os.path.join(L.OUT, f"expC_positions_{tag}.csv"),
            index=False, encoding="utf-8")
    pd.concat(allS).to_csv(os.path.join(L.OUT, "expC_strategies.csv"), index=False,
                           encoding="utf-8")
    L.say("")
    L.say("saved -> outputs/expC_strategies.csv / expC_equity_*.csv / expC_positions_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
