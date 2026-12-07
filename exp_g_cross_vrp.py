"""实验 G：横截面 VRP 组合 —— 卖"贵"的波动率，买"便宜"的波动率。

数据：outputs/commodity_chain.parquet（22 个商品品种的期权链聚合 + 比率调整连续价）
思路：每个调仓日，把品种按「IV − 预期 RV」排序，卖前 1/3、买后 1/3，两侧 vega 各 1 单位（vega 中性）。
      赚的是 IV 与随后实际 RV 的差（方差互换口径的 P&L，单位「波动率点」）。
三种排序信号：
  a) vrp_trail = IV − 过去 20 日已实现波动（传统做法，不用模型）
  b) vrp_model = IV − TimesFM 预测的未来 h 日已实现波动（本项目的做法）
  c) 对照：按 IV 绝对水平排序、按过去 RV 排序
基准：把所有品种一起「无脑卖」（纯 VRP 收割，不做横截面）
成本：按每单位 vega 往返 c 个波动率点计，做 0.25 / 0.5 / 1.0 三档敏感性
"""
import os
import time

import numpy as np
import pandas as pd

import tf3lib as L

CTX = 480
MIN_BARS = 600
MIN_OI = 1000
COSTS = [0.0, 0.25, 0.5, 1.0]
PO = ["abs_ret", "mom20", "iv_pct", "ts_slope"]


def say(m=""):
    print(m, flush=True)


# ------------------------------------------------------------------ 数据
def load():
    C = L.add_comm_features(pd.read_parquet(os.path.join(L.OUT, "commodity_chain.parquet")))
    C = C.sort_values(["prod", "date"]).reset_index(drop=True)
    keep = []
    for prod, g in C.groupby("prod", observed=True):
        if len(g) < MIN_BARS or g.iv_atm.notna().mean() < 0.9 or g.oi_sum.median() < MIN_OI:
            continue
        keep.append(prod)
    C = C[C["prod"].isin(keep)].copy()
    say(f"universe: {len(keep)} products -> {sorted(keep)}")

    out = []
    for prod, g in C.groupby("prod", observed=True):
        g = g.sort_values("date").reset_index(drop=True)
        for h in (5, 20):
            sq = (g.ret.fillna(0.0) ** 2).to_numpy()
            fwd = np.full(len(g), np.nan)
            for i in range(len(g) - h):
                fwd[i] = np.sqrt(sq[i + 1:i + 1 + h].mean()) * np.sqrt(252) * 100
            g[f"rv_fwd{h}"] = fwd
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ 模型预测
def forecast_rv(C, h, rebal_dates):
    cache = os.path.join(L.OUT, f"expG_fc_{h}.csv")
    if os.path.exists(cache):
        say(f"  forecast loaded from cache ({cache})")
        return pd.read_csv(cache, parse_dates=["date"])
    rows = []
    for prod, g in C.groupby("prod", observed=True):
        g = g.sort_values("date").reset_index(drop=True)
        Y = g.rv20.to_numpy(float)
        POa = g[PO].fillna(0.0).to_numpy(np.float32)
        idx = g.index[g.date.isin(rebal_dates)].to_list()
        origins = [i for i in idx if i - CTX + 1 >= 0 and np.isfinite(Y[i])]
        if len(origins) < 5:
            continue
        model = L.get_model()
        t0 = time.time()
        preds, _l, _hh = L.predict(model, L.build_ctx(Y, origins, CTX),
                                   L.build_cov(POa, origins, CTX), None, h)
        fc = np.array([np.asarray(p, float)[:h].mean() for p in preds])
        rows.append(pd.DataFrame(dict(prod=prod, date=g.date.iloc[origins].to_numpy(), fc=fc)))
        say(f"  fc {prod:<3} origins {len(origins):3d}  {time.time() - t0:5.0f}s")
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out):
        out.to_csv(cache, index=False, encoding="utf-8")
    return out


# ------------------------------------------------------------------ 回测
def backtest(P, h, signal, cost, k_frac=1 / 3.0):
    """P: 每个调仓日一行（已合并各品种），返回逐期 P&L（波动率点）。"""
    rv = f"rv_fwd{h}"
    recs = []
    for dt, g in P.groupby("date"):
        g = g.dropna(subset=[signal, rv, "iv_pct"])
        if len(g) < 6:
            continue
        k = max(1, int(round(len(g) * k_frac)))
        g = g.sort_values(signal, ascending=False)
        short, long = g.iloc[:k], g.iloc[-k:]
        pnl_short = (short.iv_pct - short[rv]).mean()      # 卖：收 IV 付 RV
        pnl_long = (long[rv] - long.iv_pct).mean()         # 买：付 IV 收 RV
        turn = 2.0                                          # 两侧各 1 单位 vega 的往返
        recs.append(dict(date=dt, n=len(g), k=k,
                         gross=(pnl_short + pnl_long) / 2.0,
                         spread_iv=(short.iv_pct.mean() - long.iv_pct.mean()),
                         spread_rv=(short[rv].mean() - long[rv].mean()),
                         pnl_short_all=(g.iv_pct - g[rv]).mean()))
        recs[-1]["net"] = recs[-1]["gross"] - cost * turn / 2.0
    R = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)
    return R


def backtest_weighted(P, h, signal, cost, temp=1.0):
    """全部做空，但按信号强弱给权重（多头腿取消）：w_i ∝ rank_i。"""
    rv = f"rv_fwd{h}"
    recs = []
    for dt, g in P.groupby("date"):
        g = g.dropna(subset=[signal, rv, "iv_pct"])
        if len(g) < 6:
            continue
        r = g[signal].rank().to_numpy()
        w = np.exp(temp * (r - r.mean()) / max(r.std(), 1e-9))
        w = w / w.sum()
        pnl = float(np.sum(w * (g.iv_pct.to_numpy() - g[rv].to_numpy())))
        turn = float(np.mean(np.abs(np.diff(np.r_[0, w]))) * 2)   # 粗略换手
        recs.append(dict(date=dt, n=len(g), k=len(g), gross=pnl,
                         net=pnl - cost * turn, spread_iv=0.0, spread_rv=0.0,
                         pnl_short_all=pnl))
    return pd.DataFrame(recs).sort_values("date").reset_index(drop=True)


def stats(R, h, col="net"):
    if not len(R):
        return {}
    per_year = 250.0 / h
    x = R[col].to_numpy()
    cum = np.cumsum(x)
    mdd = float(np.min(cum - np.maximum.accumulate(cum)))
    return dict(periods=len(R), mean=x.mean(), total=x.sum(),
                ann=x.mean() * per_year,
                sharpe=x.mean() / x.std(ddof=1) * np.sqrt(per_year) if x.std() > 0 else np.nan,
                hit=float((x > 0).mean() * 100), mdd_volpts=mdd,
                hit_sharpe_ratio=np.nan)


def main():
    say("=" * 108)
    say("EXPERIMENT G — cross-sectional VRP portfolio on 商品期权 (sell rich vol / buy cheap vol)")
    say("=" * 108)
    C = load()
    all_dates = np.sort(C.date.unique())

    rows_sum, curves = [], {}
    for h in (5, 20):
        rebal_dates = set(all_dates[CTX + h::h])
        say(f"\nh={h}: rebalance dates {len(rebal_dates)}")
        fc = forecast_rv(C, h, rebal_dates)
        P = C.merge(fc, on=["prod", "date"], how="left") if len(fc) else C.assign(fc=np.nan)
        P = P[P.date.isin(rebal_dates)].copy()
        P["vrp_trail"] = P.iv_pct - P.rv20
        P["vrp_model"] = P.iv_pct - P.fc
        cnt = P.dropna(subset=["fc"]).groupby("date")["prod"].count()
        common = set(cnt[cnt >= 6].index)      # 至少 6 个品种有模型预测的日期才算可比
        Pc = P[P.date.isin(common)]
        say(f"    共同样本：{len(common)} 个调仓日（模型口径可用）；全样本 {P.date.nunique()} 个")
        for sig, name in [("vrp_trail", "① 卖 IV-过去RV（传统）"),
                          ("vrp_model", "② 卖 IV-模型预测RV（本项目）"),
                          ("iv_pct", "③ 对照：按 IV 水平"),
                          ("rv20", "④ 对照：按过去 RV")]:
            for c in COSTS:
                R = backtest(Pc, h, sig, c)
                rows_sum.append(dict(h=h, sample="共同样本", signal=name, cost=c,
                                     **stats(R, h, "net")))
                if c == 0.0:
                    curves[f"h{h} {name}"] = R.set_index("date").net.cumsum()
        for sig, name in [("vrp_trail", "① 卖 IV-过去RV（传统）"),
                          ("iv_pct", "③ 对照：按 IV 水平")]:
            R = backtest(P, h, sig, 0.5)
            rows_sum.append(dict(h=h, sample="全样本", signal=name, cost=0.5,
                                 **stats(R, h, "net")))
        for sig, name in [("vrp_trail", "⑥ 加权全卖（按 IV-RV 强弱配权）"),
                          ("iv_pct", "⑦ 加权全卖（按 IV 高低配权）")]:
            for c in (0.0, 0.5):
                R = backtest_weighted(Pc, h, sig, c)
                rows_sum.append(dict(h=h, sample="共同样本", signal=name, cost=c,
                                     **stats(R, h, "net")))
                if c == 0.0:
                    curves[f"h{h} {name}"] = R.set_index("date").net.cumsum()
        # 无脑全卖基准（不做横截面）
        Rb = backtest(Pc, h, "iv_pct", 0.0)
        rows_sum.append(dict(h=h, sample="共同样本", signal="⑤ 基准：无脑全卖（不做横截面）",
                             cost=0.0, **stats(Rb, h, "pnl_short_all")))
        if len(fc):
            mg = P.dropna(subset=["vrp_model"]).groupby("prod").agg(
                iv=("iv_pct", "mean"), rv20=("rv20", "mean"), fc=("fc", "mean"))
            mg["iv_minus_rv"] = mg.iv - mg.rv20
            mg["iv_minus_fc"] = mg.iv - mg.fc
            say("    品种层面（均值，波动率点）：")
            for prod, r in mg.iterrows():
                say(f"      {prod:<3} IV {r.iv:5.1f}  过去RV {r.rv20:5.1f}  模型预测RV {r.fc:5.1f}"
                    f"  -> VRP(过去) {r.iv_minus_rv:+5.1f}   VRP(模型) {r.iv_minus_fc:+5.1f}")

    S = pd.DataFrame(rows_sum)
    S.to_csv(os.path.join(L.OUT, "expG_summary.csv"), index=False, encoding="utf-8")
    if curves:
        pd.DataFrame(curves).to_csv(os.path.join(L.OUT, "expG_curves.csv"), encoding="utf-8")

    say("")
    say("=" * 108)
    say("G 结果：每期 P&L 单位 = 波动率点（每单位 vega），Sharpe 已按年化")
    say(f"{'h':<4}{'sample':<8}{'signal':<34}{'cost':>6}{'期数':>6}{'每期':>8}{'年化':>8}"
        f"{'Sharpe':>8}{'胜率%':>7}{'最大回撤':>9}")
    for _, r in S.iterrows():
        say(f"{int(r.h):<4}{r["sample"]:<8}{r.signal:<34}{r.cost:>6.2f}{int(r.periods):>6}{r['mean']:>+8.2f}"
            f"{r.ann:>+8.1f}{(r.sharpe if np.isfinite(r.sharpe) else 0):>+8.2f}"
            f"{r.hit:>7.0f}{r.mdd_volpts:>+9.1f}")
    say("")
    say(f"saved -> outputs/expG_summary.csv / expG_curves.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
