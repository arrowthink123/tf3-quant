"""实验 E：把「波动率预测」以 derisk-only（只降不升）的形式接进风控。

参考组合：IF 多头、商品等权多头、以及两者的 50/50 混合（当作"现有组合"的替身）。
规则：每周决策一次
    if fc > k * target:   pos = clip(target / fc, FLOOR, 1.0)     # 只减仓
    else:                 pos = 1.0                              # 不加杠杆
k ∈ {1.0, 1.25, 1.5, 2.0}；同时给出「对称版」和「固定 1x」对照，
以及把平均暴露归一到 1 倍的版本（否则降仓带来的收益下降会被误读成"风控有效"）。
输出：年化收益、波动、夏普、最大回撤、Calmar、触发频率、平均仓位、
     以及"用多少收益换多少回撤"的兑换率。
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

CTX = 480
HOLD = 5
FLOOR = 0.25
COST_BP = 0.3
TEST_START = "2022-10-01"
KS = [1.0, 1.25, 1.5, 2.0]


def _if_panel():
    import backtest_covariates as bt
    df = bt.load_panel()
    r = df["close"].pct_change()
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df["ret1"] = r
    po = ["iv30_pct", "skew_pct", "log_hold", "hl_range", "log_vol", "abs_ret"]
    return df, po


def _basket_panel(prods=("au", "MA", "TA", "SR")):
    C = L.add_comm_features(L.load_commodity_chain())
    C = C[C["prod"].isin(list(prods))]
    wide = C.pivot_table(index="date", columns="prod", values="ret").dropna()
    feat = C.pivot_table(index="date", columns="prod", values=["iv_pct", "ts_slope", "log_oi"])
    f = feat.reindex(wide.index).ffill()
    df = pd.DataFrame(index=wide.index)
    df["ret1"] = wide.mean(axis=1)
    df["close"] = (1 + df.ret1).cumprod() * 1000
    r = df.ret1
    df["rv10"] = np.sqrt((r ** 2).rolling(10).mean()) * np.sqrt(252) * 100
    df["rv20"] = np.sqrt((r ** 2).rolling(20).mean()) * np.sqrt(252) * 100
    df["abs_ret"] = r.abs() * 100
    df["mom20"] = (df.close / df.close.shift(20) - 1) * 100
    df["iv_pct"] = f[[("iv_pct", p) for p in prods]].mean(axis=1)
    df["ts_slope"] = f[[("ts_slope", p) for p in prods]].mean(axis=1)
    df["log_oi"] = f[[("log_oi", p) for p in prods]].mean(axis=1)
    po = ["rv20", "abs_ret", "mom20", "iv_pct", "ts_slope", "log_oi"]
    df = df.dropna(subset=["rv10", "abs_ret"]).reset_index()
    return df, po


def _blend(df_if, po_if, df_b, po_b):
    a = df_if.set_index("date")[["ret1", "rv10"] + po_if].add_suffix("_if")
    b = df_b.set_index("date")[["ret1", "rv10"] + po_b].add_suffix("_bk")
    j = a.join(b, how="inner")
    df = pd.DataFrame(index=j.index)
    df["ret1"] = 0.5 * j.ret1_if + 0.5 * j.ret1_bk
    df["rv10"] = 0.5 * j.rv10_if + 0.5 * j.rv10_bk
    df["close"] = (1 + df.ret1).cumprod() * 1000
    cols = [c + "_if" for c in po_if] + [c + "_bk" for c in po_b]
    df = df.join(j[cols])
    return df.reset_index(), cols


def simulate(pos, rebal, ret1, n, cost_bp=COST_BP):
    tr = np.zeros(n)
    for k, i in enumerate(rebal):
        tr[i + 1:i + 1 + HOLD] = pos[k]
    eq = np.ones(n)
    for d in range(rebal[0] + 1, n):
        eq[d] = eq[d - 1] * (1 - abs(tr[d] - tr[d - 1]) * cost_bp * 1e-4) * (1 + tr[d] * ret1[d])
    return eq, tr


def stats(eq, tr, rebal):
    seg = eq[rebal[0]:]
    days = len(seg) - 1
    r = np.diff(seg) / seg[:-1]
    ann = ((seg[-1] / seg[0]) ** (252.0 / days) - 1) * 100
    vol = r.std(ddof=1) * np.sqrt(252) * 100
    mdd = float(np.min(seg / np.maximum.accumulate(seg) - 1) * 100)
    tp = np.array([tr[i] for i in rebal])
    return dict(ann_ret=ann, ann_vol=vol, sharpe=ann / vol if vol else np.nan,
                mdd=mdd, calmar=ann / abs(mdd) if mdd < -1e-9 else np.nan,
                pos=float(tp.mean()), turnover=float(np.mean(np.abs(np.diff(tp)))))


def run(name, df, po_cols, test_start=TEST_START):
    df = df.dropna(subset=["rv10", "ret1"] + list(po_cols)).reset_index(drop=True)
    n = len(df)
    i0 = max(int(df.index[df.date >= pd.Timestamp(test_start)][0]), CTX + 5)
    rebal = list(range(i0, n - HOLD, HOLD))
    rv = df.rv10.to_numpy(float)
    target = float(np.nanmedian(rv[:i0]))
    cpath = os.path.join(L.OUT, "expE_fc_" + name.replace(" ", "_").replace("/", "") + ".csv")
    t0 = time.time()
    if os.path.exists(cpath):
        fc = pd.read_csv(cpath)["fc"].to_numpy(float)
    else:
        model = L.get_model()
        preds, _l, _h = L.predict(model, L.build_ctx(rv, rebal, CTX),
                                  L.build_cov(df[po_cols].to_numpy(np.float32), rebal, CTX),
                                  None, HOLD)
        fc = np.array([np.clip(np.asarray(p, float), 1.0, None)[:HOLD].mean() for p in preds])
        pd.DataFrame(dict(date=[df.date.iloc[i] for i in rebal], fc=fc)).to_csv(
            cpath, index=False, encoding="utf-8")
    ret1 = df.ret1.fillna(0.0).to_numpy(float)
    L.say(f"\n[{name}] {len(rebal)} rebalances "
          f"{df.date.iloc[rebal[0]].date()} -> {df.date.iloc[rebal[-1]].date()} | "
          f"target vol {target:.1f}% | forecast {time.time() - t0:.0f}s | "
          f"corr(fc, RV now) {np.corrcoef(fc, rv[rebal])[0, 1]:.2f}")

    rules = {"no overlay (fixed 1x)": np.ones(len(rebal))}
    trig = {}
    for k in KS:
        over = fc > k * target
        pos = np.where(over, np.clip(target / fc, FLOOR, 1.0), 1.0)
        rules[f"derisk k={k:.2f}"] = pos
        trig[k] = float(over.mean())
    rules["symmetric (target-vol)"] = np.clip(target / fc, FLOOR, 1.0)
    # 暴露归一版（把平均仓位拉回 1 倍，便于与固定仓严格对比）
    for nm, p in list(rules.items()):
        if nm.startswith("derisk"):
            cm = np.cumsum(p) / np.arange(1, len(p) + 1)
            rules[nm + " (normalised)"] = np.clip(p / cm, FLOOR, 2.0)
    rows, curves = [], {}
    for nm, p in rules.items():
        eq, tr = simulate(p, rebal, ret1, n)
        curves[nm] = eq
        m = stats(eq, tr, rebal)
        m["strategy"] = nm
        rows.append(m)
    S = pd.DataFrame(rows)
    base = S[S.strategy == "no overlay (fixed 1x)"].iloc[0]
    S["d_ret"] = S.ann_ret - base.ann_ret
    S["d_mdd"] = S.mdd - base.mdd                       # >0 = 回撤更小（更好）
    S["mdd_saved_per_ret"] = np.where(S.d_ret < -1e-9, S.d_mdd / -S.d_ret, np.nan)
    S.insert(0, "asset", name)
    S.attrs["trigger"] = trig
    L.say(f"  {'strategy':<40}{'annRet':>8}{'vol':>7}{'Sharpe':>8}{'MDD':>8}"
          f"{'Calmar':>8}{'avgPos':>8}{'trig%':>7}")
    for _, r in S.iterrows():
        t = ""
        for k, v in trig.items():
            if f"k={k:.2f}" in r.strategy:
                t = f"{v * 100:.0f}"
        L.say(f"  {r['strategy']:<40}{r.ann_ret:>+7.1f}%{r.ann_vol:>6.1f}%{r.sharpe:>+8.2f}"
              f"{r.mdd:>7.1f}%{r.calmar:>8.2f}{r.pos:>8.2f}{t:>7}")
    return S, curves, df, rebal, fc, rv


def main():
    L.say("=" * 100)
    L.say("EXPERIMENT E — derisk-only volatility overlay (risk control, not alpha)")
    L.say("=" * 100)
    df_if, po_if = _if_panel()
    df_bk, po_bk = _basket_panel()
    df_bl, po_bl = _blend(df_if, po_if, df_bk, po_bk)

    allS, allE = [], {}
    for nm, df, po in [("IF long", df_if, po_if),
                       ("commodity basket", df_bk, po_bk),
                       ("50/50 blend", df_bl, po_bl)]:
        S, curves, d2, rebal, fc, rv = run(nm, df, po)
        allS.append(S)
        for k, v in curves.items():
            allE[f"{nm} | {k}"] = v
    S = pd.concat(allS, ignore_index=True)
    S.to_csv(os.path.join(L.OUT, "expE_overlay.csv"), index=False, encoding="utf-8")
    L.say("")
    L.say("=" * 100)
    L.say("兑换率：每放弃 1 个百分点的年化收益，能换回多少回撤改善（越大越值）")
    for asset in S.asset.unique():
        g = S[(S.asset == asset) & S.strategy.str.startswith("derisk")]
        L.say(f"  {asset:<20}" + "  ".join(
            f"{r.strategy.replace('derisk ', '')}: {r.mdd_saved_per_ret:+.2f}"
            for _, r in g.iterrows()))
    L.say("")
    L.say("saved -> outputs/expE_overlay.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
