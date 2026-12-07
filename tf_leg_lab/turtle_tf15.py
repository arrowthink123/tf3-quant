"""海龟 CTA × TimesFM：把「这次微调（rv15x）」的波动预测接进海龟，与
「零样本」「上次微调（rvD_d87）」同窗口对比（2026-12-07）。

复用 tf_leg_lab/turtle_tf.py 的回测引擎，只新增一个波动源：
    mix_vol15  零样本斜率 + rv15x(s2) 波动
    共同窗口  2026-06-26~2026-11-18（rv15x 面板有覆盖的 21 个周频日）

rv15x 预测的是「每根 15 分钟 bar 的波动」，要换成海龟用的「日波动」：
    对每个品种，用 (日 RV20 / rv15_now) 的中位数做换算系数 k，rv_daily = rv15 × k。
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np
import pandas as pd

import tf_leg_lab.turtle_tf as T

OUT = T.OUT
WIN0, WIN1 = pd.Timestamp("2026-09-19"), pd.Timestamp("2026-11-18")
P15 = OUT / "rv15_s" / "fc_panel15.csv"


def say(*a):
    print(*a, flush=True)


def add_panel15(S, C):
    d = pd.read_csv(P15, parse_dates=["date"])
    d["prod"] = d["prod"].astype(str).str.upper()
    lp = np.log(C.where(C > 0)).diff()
    rvD = lp.rolling(20).std()
    ks = {}
    for p, g in d.groupby("prod"):
        if p not in rvD.columns:
            continue
        m = rvD[p].reindex(pd.DatetimeIndex(g["date"].values)).to_numpy()
        r = m / g["rv15_now"].to_numpy()
        r = r[np.isfinite(r) & (r > 0)]
        if len(r) >= 5:
            ks[p] = float(np.median(r))
    d["k"] = d["prod"].map(ks)
    d = d.dropna(subset=["k"])
    d["rv_hat"] = d["rv15_hat"] * d["k"] * np.sqrt(252)     # 年化，与 fc_panel 的 rv_hat20 同口径
    d["rv_now"] = d["rv15_now"] * d["k"] * np.sqrt(252)
    v = d.pivot_table(index="date", columns="prod", values="rv_hat")
    n = d.pivot_table(index="date", columns="prod", values="rv_now")
    S["mix_vol15"] = dict(sig=v / np.sqrt(252), ratio=v / n, slope=S["base"]["slope"])
    idx = C.index
    for k in ("sig", "ratio", "slope"):
        S["mix_vol15"][k] = S["mix_vol15"][k].reindex(idx.union(S["mix_vol15"][k].index)).ffill().reindex(idx)
    say(f"[p15] 覆盖 {d['date'].nunique()} 个周频日 / {d['prod'].nunique()} 品种 / 校准 {len(ks)} 个品种")
    return S


def stats(r: pd.Series) -> dict:
    return T.perf(r.dropna())


def main() -> None:
    C, O, H, L, mult, vol, px = T.load()
    S = T.signal_frames(vol, px, C)
    S = add_panel15(S, C)
    # 公平对比：所有版本限制到「rv15x 有覆盖的品种 + 共同窗口」
    d = pd.read_csv(P15, parse_dates=["date"])
    PRODS = sorted(set(d["prod"].astype(str).str.upper()) & set(C.columns))
    keep = PRODS + [c for c in C.columns if c in T.FIN]
    C, O, H, L = C[keep], O[keep], H[keep], L[keep]
    for k in S:
        for f in S[k]:
            S[k][f] = S[k][f][[c for c in S[k][f].columns if c in keep]]
            S[k][f] = S[k][f].reindex(C.index).ffill()
            S[k][f] = S[k][f].loc[WIN0:]
    T.START, T.END = WIN0, WIN1
    sel = T.top10(C, C.index[C.index <= WIN1])
    # 尺度体检

    lb = S["base"]["sig"].loc[WIN0:WIN1].stack()
    l1 = S["mix_vol15"]["sig"].loc[WIN0:WIN1].stack()
    j = pd.concat([lb.rename("base"), l1.rename("p15")], axis=1).dropna()
    say(f"[scale] 可比样本 {len(j)}；base 中位 {j['base'].median():.4f}；rv15x 中位 {j['p15'].median():.4f}；"
        f"相关 {j['base'].corr(j['p15']):.3f}")
    VS = ["classic", "base", "ft", "mix_vol", "mix_vol15"]
    CN = dict(T.CN, mix_vol15="零样本斜率 + 本次微调波动(rv15x)")

    res, trades = {}, {}
    for v in VS:
        r, Tr = T.run(C, O, H, L, mult, S, sel, v)
        res[v], trades[v] = r, Tr
        say(f"[bt] {v}: {len(Tr)} 笔记录")
    R = pd.DataFrame(res)
    R.to_parquet(OUT / "turtle_tf15_daily.parquet")

    rows = []
    for scope, lo, hi in (("full", T.START, T.END), ("common", WIN0, WIN1)):
        for v in VS:
            r = R[v].loc[lo:hi].dropna()
            st = stats(r)
            Tr = trades[v]
            Tr2 = Tr[(Tr["date"] >= lo) & (Tr["date"] <= hi)] if "date" in Tr.columns else Tr
            rows.append(dict(scope=scope, variant=v, name=CN[v], n_days=len(r), **st,
                             n_trade=len(Tr2),
                             n_stop=int((Tr2["reason"] == "stop").sum()) if "reason" in Tr2.columns else 0))
    S_ = pd.DataFrame(rows)
    S_.to_csv(OUT / "turtle_tf15_stats.csv", index=False, encoding="utf-8-sig")

    # 交易层统计 + 波动归一（短窗口下 Calmar 不稳，看同波动下的形状）
    tr_rows, nz_rows = [], []
    for v in VS:
        Tr = trades[v]
        if "pnl" not in Tr.columns or not len(Tr):
            continue
        rr = (Tr["pnl"] / T.EQ0 / T.RISK).dropna() if False else None
        win = float((Tr["pnl"] > 0).mean()) * 100
        st = stats(R[v].loc[WIN0:WIN1].dropna())
        nz = st["vol"] / 10.0
        e = (1 + R[v].loc[WIN0:WIN1].fillna(0)).cumprod()
        nz_dd = float((e / e.cummax() - 1).min()) * 100 * nz
        tr_rows.append(dict(variant=v, name=CN[v], n_trade=len(Tr), win=win,
                            avg_pnl=float(Tr["pnl"].mean()),
                            med_pnl=float(Tr["pnl"].median()),
                            sum_pnl=float(Tr["pnl"].sum())))
        nz_rows.append(dict(variant=v, name=CN[v], vol=st["vol"], cagr=st["cagr"],
                            mdd_norm=nz_dd, calmar_norm=st["cagr"] / abs(nz_dd) if nz_dd else np.nan))
    pd.DataFrame(tr_rows).to_csv(OUT / "turtle_tf15_trades_stats.csv", index=False, encoding="utf-8-sig")
    N = pd.DataFrame(nz_rows)
    N.to_csv(OUT / "turtle_tf15_norm.csv", index=False, encoding="utf-8-sig")
    say(N.round(2).to_string(index=False))
    say(pd.DataFrame(tr_rows).round(0).to_string(index=False))
    say(S_[S_["scope"] == "common"][["variant", "name", "cagr", "mdd", "calmar", "n_trade", "n_stop"]]
        .round(2).to_string(index=False))
    print()
    say(S_[S_["scope"] == "full"][["variant", "name", "cagr", "mdd", "calmar", "n_trade", "n_stop"]]
        .round(2).to_string(index=False))

    # 净值曲线（共同窗口）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for v in VS:
        e = (1 + R[v].loc[WIN0:WIN1].fillna(0)).cumprod()
        ax[0].plot(e.index, e.to_numpy(), lw=1.5 if v != "classic" else 1.0, label=CN[v])
    ax[0].set_title(f"共同窗口 {WIN0.date()}~{WIN1.date()} 净值", fontsize=10)
    ax[0].legend(fontsize=6.5); ax[0].grid(alpha=0.3)
    for a in ax:
        a.tick_params(labelsize=7, labelrotation=25)
    e = (1 + R["classic"].loc[T.START:T.END].fillna(0)).cumprod()
    ax[1].plot(e.index, e.to_numpy(), lw=1.0, color="#888", label="纯海龟")
    for v in ("base", "ft", "mix_vol15"):
        e = (1 + R[v].loc[T.START:T.END].fillna(0)).cumprod()
        ax[1].plot(e.index, e.to_numpy(), lw=1.4, label=CN[v])
    ax[1].set_title("全窗口 2026-01~11（rv15x 只覆盖后段）", fontsize=10)
    ax[1].legend(fontsize=6.5); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rv15_s" / "turtle_tf15_equity.png", dpi=160)
    fig.savefig(BASE / "turtle_tf15_equity.png", dpi=160)
    say(f"-> {OUT/'turtle_tf15_stats.csv'}")


if __name__ == "__main__":
    main()
