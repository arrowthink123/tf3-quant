"""整合策略回测：TimesFM 波动率预测 -> 选品种 + 选策略 -> 动态配权 -> 风控。

    python backtest.py            # 读 out/fc.parquet，输出 out/bt.pkl + 控制台指标

组合逻辑（每周调仓，全部因果）：
  1. 品种打分  score_p = z(IV - RV_hat) + 0.3 * z(品种近 63 日 Sharpe)
  2. 选前 K 个品种（默认 10，且要求 IV/RV 可用）
  3. 品种内选策略：短波动类按 +z(VRP_hat) 加分、长波动类按 -z(VRP_hat)，
     叠加近 126 日 Sharpe；取前 n_s 个（默认 4），1/σ 配权
  4. 品种间 1/σ 配权，按 score 轻微倾斜，单品种上限 30%
  5. 目标波动 8%（可用 --vol 改），杠杆上限 3x
  6. derisk-only：加权预测 RV / 当前 RV > 1.6 降 40%，> 2.0 降 65%
  7. 回撤控制：回撤 > 8% 降 40%，> 12% 降 60%（回撤恢复到 4% 内解除）
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

import data

ANN = 252
EQUITY = 10_000_000.0

SHORT_VOL = {"S1", "S2", "S3", "S4", "S11", "S12", "S14", "S15", "S18",
             "S21", "S23", "S24", "I1", "I4"}
LONG_VOL = {"S5", "S9", "S10", "S17", "S19", "S20", "I2"}
CALENDAR = {"S7", "S8", "S22"}
DIRECTION = {"S6", "S13", "S16", "I3"}


def code(c: str) -> str:
    return c.split("|")[1]


def archetype(c: str) -> str:
    s = code(c)
    if s in SHORT_VOL:
        return "short_vol"
    if s in LONG_VOL:
        return "long_vol"
    if s in CALENDAR:
        return "calendar"
    if s in DIRECTION:
        return "direction"
    return "other"


def vol_sign(c: str) -> int:
    a = archetype(c)
    return 1 if a == "short_vol" else (-1 if a == "long_vol" else 0)


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0.0


def metric(pnl: pd.Series, budget: float = EQUITY) -> dict:
    x = pnl.dropna()
    if len(x) < 30:
        return dict(ann=np.nan, vol=np.nan, sharpe=np.nan, maxdd=np.nan,
                    calmar=np.nan, win=np.nan, n=len(x))
    eq = x.cumsum()
    dd = float((eq - eq.cummax()).min())
    r = x / budget
    sd = r.std()
    span = max(len(x) / ANN, 1e-9)
    return dict(ann=float(x.sum() / span / budget), vol=float(sd * np.sqrt(ANN)),
                sharpe=float(r.mean() / sd * np.sqrt(ANN)) if sd else np.nan,
                maxdd=float(dd / budget),
                calmar=float((x.sum() / span) / abs(dd)) if dd < 0 else np.nan,
                win=float((x > 0).mean()), n=len(x))


# ---------------------------------------------------------------- 组合权重
def build_weights(R: pd.DataFrame, P: pd.DataFrame, state: pd.DataFrame,
                  fc: pd.DataFrame, K: int = 10, n_s: int = 4,
                  look_sleeve: int = 126, look_prod: int = 63,
                  use_fc: bool = True, w_v: float = 1.0, w_s: float = 0.3,
                  w_sv: float = 1.0, w_ss: float = 0.5,
                  w_act: float = 0.2, step: int = 5) -> pd.DataFrame:
    dates = list(P.index)
    rebal = [d for d in dates if d >= pd.Timestamp("2022-01-03")][::step]
    # 预测/状态按日 as-of
    st = state.set_index(["date", "prod"])
    fcw = fc.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = state.pivot_table(index="date", columns="prod", values="iv").sort_index()
    rvw = state.pivot_table(index="date", columns="prod", values="rv20").sort_index()
    prod_of = {c: c.split("|")[0] for c in R.columns}
    prod_series = {p: [c for c in R.columns if prod_of[c] == p] for p in set(prod_of.values())}

    W = pd.DataFrame(0.0, index=rebal, columns=R.columns)
    for d in rebal:
        f = fcw.loc[:d].iloc[-1] if len(fcw.loc[:d]) else None
        iv = ivw.loc[:d].iloc[-1] if len(ivw.loc[:d]) else None
        rv = rvw.loc[:d].iloc[-1] if len(rvw.loc[:d]) else None
        if f is None or iv is None:
            continue
        vrp = (iv - f).dropna()
        vrp = vrp[np.isfinite(vrp)]
        if len(vrp) < 3:
            continue
        hist = R.loc[:d].tail(look_sleeve)
        # 品种近 63 日平均收益的 Sharpe
        psh = {}
        for p, cols in prod_series.items():
            h = hist[cols].mean(axis=1)
            sd = h.std()
            psh[p] = float(h.mean() / sd * np.sqrt(ANN)) if sd else np.nan
        psh = pd.Series(psh)
        if use_fc:
            score = w_v * zscore(vrp) + w_s * zscore(psh.reindex(vrp.index)).fillna(0)
        else:
            score = w_s * zscore(psh.reindex(vrp.index)).fillna(0)
        avail = set(prod_series)
        sel = [p for p in score.sort_values(ascending=False).index if p in avail][:K]
        if not sel:
            continue

        # 品种内选策略
        cand, ws, ps = [], [], []
        for p in sel:
            cols = prod_series[p]
            h = hist[cols]
            sd = h.std()
            sh = (h.mean() / sd.replace(0, np.nan) * np.sqrt(ANN)).fillna(0)
            act = (h != 0).sum()
            ok = (sd > 0) & (act >= 3)
            sign_term = (vol_sign_series(cols) * float(score[p]) * w_sv
                         if use_fc else vol_sign_series(cols).abs() * 0)
            sc = (sign_term + w_ss * zscore(sh).fillna(0)
                  + w_act * zscore(act.astype(float)).fillna(0))
            sc = sc[ok & (sc > 0)].sort_values(ascending=False).head(n_s)
            if sc.empty:
                # 退而求其次：用最活跃的策略
                sc = act[ok].sort_values(ascending=False).head(1).astype(float)
            if sc.empty:
                continue
            sub = [c for c in cols if c in sc.index]
            sig = h[sub].std().replace(0, np.nan)
            w = (1 / sig).fillna(0)
            w = w / w.sum()
            cand += list(sub)
            ws += list(w.values)
            ps += [p] * len(sub)
            pvol = h.mean(axis=1).tail(look_prod).std()
            psh[p] = pvol if np.isfinite(pvol) and pvol > 0 else np.nan

        if not cand:
            continue
        wdf = pd.DataFrame({"col": cand, "w": ws, "prod": ps})
        # 品种间 1/σ + score 倾斜
        pw = {}
        for p, g in wdf.groupby("prod"):
            volp = psh.get(p, np.nan)
            pw[p] = (1 / volp if volp and np.isfinite(volp) else 1.0) * (1 + 0.3 * float(score[p]))
        tot = sum(pw.values())
        for p, g in wdf.groupby("prod"):
            share = pw[p] / tot if tot else 0
            share = min(share, 0.30)
            wdf.loc[g.index, "w"] = g["w"] * share
        # 重新归一（截断后）
        ssum = wdf["w"].sum()
        if ssum <= 0:
            continue
        wdf["w"] /= ssum
        W.loc[d, wdf["col"]] = wdf["w"].values
    return W


def vol_sign_series(cols):
    return pd.Series({c: vol_sign(c) for c in cols})


# ---------------------------------------------------------------- 回测
def run(pnl: pd.DataFrame, R: pd.DataFrame, W: pd.DataFrame, budget=EQUITY,
        target_vol=0.08, derisk=True, dd_control=True,
        derisk_k1=1.15, derisk_k2=1.30, dd1=0.08, dd2=0.12,
        ivw=None, fcw=None, rvp=None) -> pd.DataFrame:
    """逐日结算。权重在 t 日收盘决定、t+1 日生效（避免同日偷价）。"""
    dates = list(R.index)
    Wd = W.reindex(dates).ffill().fillna(0.0)
    Wprev = Wd.shift(1).fillna(0.0)
    rebal = [d for d in W.index if d in R.index]

    scale = pd.Series(1.0, index=dates)
    for i, d in enumerate(rebal):
        w = Wd.loc[d]
        if w.abs().sum() <= 0:
            continue
        nxt = rebal[i + 1] if i + 1 < len(rebal) else dates[-1]
        hist = R.loc[:d].tail(126)
        ex = (hist * w).sum(axis=1)
        vol = ex.std() * np.sqrt(ANN)
        s = float(np.clip(target_vol / vol, 0.2, 3.0)) if vol > 0 else 1.0
        if derisk and rvp is not None:
            pwt = w[w > 0].groupby(lambda c: c.split("|")[0]).sum()
            if pwt.sum() > 0:
                pr = rvp.loc[:d].iloc[-1].reindex(pwt.index)
                q = float((pr.fillna(1.0) * pwt).sum() / pwt.sum())
                if q > derisk_k2:
                    s *= 0.35
                elif q > derisk_k1:
                    s *= 0.6
        mask = (pd.Series(dates) > d) & (pd.Series(dates) <= nxt)
        scale.loc[np.array(dates)[mask.to_numpy()]] = s

    rows = []
    equity = 0.0
    peak = 0.0
    for t in dates:
        s = float(scale.loc[t])
        dd = equity / peak - 1 if peak > 0 else 0.0
        if dd_control:
            if dd < -dd2:
                s *= 0.4
            elif dd < -dd1:
                s *= 0.6
        v = budget * s * float((Wprev.loc[t] * R.loc[t]).sum())
        equity += v
        peak = max(peak, equity)
        rows.append(dict(date=t, pnl=v, scale=s,
                         dd=equity / peak - 1 if peak > 0 else 0.0))
    return pd.DataFrame(rows).set_index("date").sort_index()


def ew_weights(R: pd.DataFrame) -> pd.DataFrame:
    d = R.index
    w = pd.DataFrame(1.0 / R.shape[1], index=d, columns=R.columns)
    return w


def erc_weights(R: pd.DataFrame, win=126, step=5) -> pd.DataFrame:
    """滚动 1/σ（等风险贡献近似）。"""
    dates = list(R.index)
    W = pd.DataFrame(0.0, index=dates, columns=R.columns)
    for i in range(126, len(dates), step):
        d = dates[i]
        sd = R.iloc[i - win:i].std()
        ok = sd > 0
        if ok.sum() < 5:
            continue
        w = (1 / sd[ok])
        w = w / w.sum()
        end = dates[min(i + step, len(dates) - 1)]
        W.loc[d:end, w.index] = w.values
    return W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--ns", type=int, default=4)
    ap.add_argument("--vol", type=float, default=0.08)
    args = ap.parse_args()

    P, caps, R, _ = data.load_pnl()
    st = data.load_state()
    fc = pd.read_parquet(data.OUT / "fc.parquet")
    fc["date"] = pd.to_datetime(fc["date"])

    fcw = fc.pivot_table(index="date", columns="prod", values="rv_hat").sort_index()
    ivw = st.pivot_table(index="date", columns="prod", values="iv").sort_index()

    grid = dict(K=args.K, n_s=args.ns, use_fc=True, w_v=0.5, w_s=1.0,
                w_sv=0.0, w_ss=0.5, w_act=0.2)
    W = build_weights(R, P, st, fc, **grid)
    grid_n = dict(grid, use_fc=False)
    Wn = build_weights(R, P, st, fc, **grid_n)
    rvp = (fcw / fcw.rolling(52, min_periods=20).median()).clip(0.2, 3.0)
    model = run(P, R, W, target_vol=args.vol, derisk=False, dd_control=False,
                ivw=ivw, fcw=fcw, rvp=rvp)
    trailonly = run(P, R, Wn, target_vol=args.vol, derisk=False, dd_control=False,
                    ivw=ivw, fcw=fcw, rvp=rvp)
    model_d = run(P, R, W, target_vol=args.vol, derisk=True, dd_control=False,
                  ivw=ivw, fcw=fcw, rvp=rvp)
    model_dd = run(P, R, W, target_vol=args.vol, derisk=True, dd_control=True,
                   ivw=ivw, fcw=fcw, rvp=rvp)

    Wew = ew_weights(R)
    ew = run(P, R, Wew, target_vol=args.vol, derisk=False, dd_control=False,
             ivw=ivw, fcw=fcw, rvp=rvp)
    We = erc_weights(R)
    erc = run(P, R, We, target_vol=args.vol, derisk=False, dd_control=False,
              ivw=ivw, fcw=fcw, rvp=rvp)

    out = dict(P=P, R=R, caps=caps, W=W, Wn=Wn, model=model, trailonly=trailonly, model_d=model_d,
               model_dd=model_dd, ew=ew, erc=erc, fc=fc, state=st,
               params=dict(K=args.K, ns=args.ns, vol=args.vol))
    pickle.dump(out, open(data.OUT / "bt.pkl", "wb"))

    tab = pd.DataFrame({
        "EW": metric(ew["pnl"]), "ERC": metric(erc["pnl"]),
        "TrailingOnly": metric(trailonly["pnl"]),
        "Model": metric(model["pnl"]), "Model+derisk": metric(model_d["pnl"]),
        "Model+derisk+DD": metric(model_dd["pnl"]),
    }).T
    print(tab.round(4).to_string())
    print(f"\n-> {data.OUT/'bt.pkl'}")


if __name__ == "__main__":
    main()
