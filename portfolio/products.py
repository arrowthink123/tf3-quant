"""生成产品/策略/交易明细数据（供报告使用）。"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from . import data as D

OUT = D.OUT / "products"
OUT.mkdir(parents=True, exist_ok=True)
SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}
ARCH = {}
for c in SHORT:
    ARCH[c] = "卖方波动"
for c in ["S5", "S10", "S17", "I2"]:
    ARCH[c] = "买方波动/对冲"
for c in ["S6", "S13", "S14", "S16", "S24", "I3"]:
    ARCH[c] = "方向/垂直价差"
for c in ["S7", "S8", "S22"]:
    ARCH[c] = "日历/对角"
for c in ["S9", "S19", "S20"]:
    ARCH[c] = "比率/凸性"
ARCH["S23"] = "领口"
for c in ["I1", "I4"]:
    ARCH[c] = "日内卖方"


def capped_sv_weights(W: pd.DataFrame) -> pd.Series:
    cols = [c for c in W.columns if c.split("|")[1].split(" ")[0] in SHORT]
    w = W.iloc[-1][cols].astype(float)
    if w.sum() <= 0:
        return pd.Series(0.0, index=cols)
    w = w / w.sum()
    prod = w.groupby(lambda c: c.split("|")[0]).sum()
    p = prod / prod.sum()
    for _ in range(8):
        over = p[p > 0.20]
        if over.empty:
            break
        excess = (over - 0.20).sum()
        p[over.index] = 0.20
        rest = p[p < 0.20]
        p[rest.index] = rest + excess * rest / rest.sum()
    scale = (p / prod.replace(0, np.nan)).fillna(0.0)
    return (w * scale.reindex([c.split("|")[0] for c in w.index]).to_numpy()).clip(lower=0)


def main() -> None:
    d = pickle.load(open(D.QQD / "multi18_results.pkl", "rb"))
    f = pickle.load(open(D.ROOT / "integrated" / "out" / "final_system.pkl", "rb"))
    t = d["trades"].copy()
    t["code"] = t["sleeve"].astype(str).str.split(" ").str[0]
    t["hold"] = (pd.to_datetime(t["exit"]) - pd.to_datetime(t["entry"])).dt.days
    W = f["W"]
    wl = W.iloc[-1]
    codes = sorted(t["code"].unique())
    names = t.groupby("code")["sleeve"].first().to_dict()

    # 全矩阵
    rows = []
    for p in sorted(t["product"].unique()):
        for c in codes:
            key = f"{p}|{c}"
            g = t[(t["product"] == p) & (t["code"] == c)]
            rows.append(dict(prod=p, code=c, name=names.get(c, c), arch=ARCH.get(c, ""),
                             weight_latest=float(wl.get(key, 0.0)),
                             weight_avg=float(W[key].mean()) if key in W else 0.0,
                             trades=len(g), pnl_unit=float(g["pnl"].sum()) if len(g) else 0.0,
                             win=float((g["pnl"] > 0).mean()) if len(g) else np.nan,
                             hold_avg=float(g["hold"].mean()) if len(g) else np.nan))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "product_strategy_matrix.csv", index=False, encoding="utf-8-sig")

    # 当前卖方权重（20% 上限）
    svw = capped_sv_weights(W)
    sv_prod = svw.groupby(lambda c: c.split("|")[0]).sum()
    # 品种汇总
    rows = []
    for p in sorted(t["product"].unique()):
        g = t[t["product"] == p]
        cur = svw[[c for c in svw.index if c.startswith(p + "|")]]
        top = cur.sort_values(ascending=False)
        top = top[top > 0].head(4)
        labs = [f"{names.get(c.split('|')[1], c.split('|')[1])} ({v*100:.1f}%)"
                for c, v in top.items()]
        raw = wl[[c for c in wl.index if c.startswith(p + "|")]].sort_values(ascending=False)
        raw = raw[raw > 0].head(3)
        labs_raw = [f"{names.get(c.split('|')[1], c.split('|')[1])} ({v*100:.1f}%)"
                    for c, v in raw.items()]
        rows.append(dict(prod=p, hist_trades=len(g), hist_pnl_wan=float(g["pnl"].sum() / 1e4),
                         win=float((g["pnl"] > 0).mean()), hold_avg=float(g["hold"].mean()),
                         weight_raw=float(wl.groupby(lambda c: c.split("|")[0]).sum().get(p, 0.0)),
                         weight_sv=float(sv_prod.get(p, 0.0)),
                         n_sleeves=int((cur > 0).sum()),
                         current="；".join(labs) if labs else "当前无卖方配置",
                         current_raw="；".join(labs_raw) if labs_raw else "当前无配置"))
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "product_summary.csv", index=False, encoding="utf-8-sig")

    # 策略清单
    rows = []
    for c in codes:
        g = t[t["code"] == c]
        rows.append(dict(code=c, name=names.get(c, c), arch=ARCH.get(c, ""), trades=len(g),
                         pnl_unit_wan=float(g["pnl"].sum() / 1e4),
                         win=float((g["pnl"] > 0).mean()),
                         hold_avg=float(g["hold"].mean()),
                         weight_latest=float(wl[[x for x in wl.index if x.split("|")[1].split(" ")[0] == c]].sum())))
    S = pd.DataFrame(rows).sort_values("weight_latest", ascending=False)
    S.to_csv(OUT / "strategy_list.csv", index=False, encoding="utf-8-sig")

    # 交易明细：期权卖方（W 配权执行账本）
    o = pd.read_csv(D.ROOT / "execution" / "out" / "paper_c1" / "orders.csv")
    keep = ["tid", "product", "sleeve", "key", "signal_date", "fill_date", "planned_exit",
            "status", "units", "weight", "est_margin", "entry_cost", "pnl"]
    o = o[[c for c in keep if c in o.columns]]
    o.to_csv(OUT / "trades_option_sell.csv", index=False, encoding="utf-8-sig")
    # 套利
    a = pd.read_csv(D.ROOT / "arb" / "out" / "trades_cr_2020.csv")
    a.to_csv(OUT / "trades_arb.csv", index=False, encoding="utf-8-sig")

    # 期货当前/月度目标
    card = json.loads((D.OUT / "strategy_card_20261030.json").read_text(encoding="utf-8"))
    fut = pd.DataFrame(card["futures_top25"])
    fut.to_csv(OUT / "futures_current.csv", index=False, encoding="utf-8-sig")
    ff = pd.read_parquet(D.QQD / "fut_factors_core.parquet")
    hist = ff.groupby("prod")["date"].nunique()
    keep = set(hist[hist >= 450].index)
    ff = ff.dropna(subset=["mom60", "vol20"])
    ff = ff[(ff["oi"] >= 50_000) & (ff["vol"] >= 20_000) & ff["prod"].isin(keep)]
    ff["ym"] = ff["date"].dt.to_period("M")
    snaps = ff.sort_values("date").groupby("ym").tail(1).copy()
    snaps["score"] = snaps["mom60"].abs()
    rows = []
    for ym, g in snaps.groupby("ym"):
        g = g.nlargest(25, "score").copy()
        g["dir"] = np.where(g["mom60"] > 0, "long", "short")
        raw = (1 / g["vol20"]) / (1 / g["vol20"]).sum()
        g["weight"] = raw * np.sign(g["mom60"])
        for r in g.itertuples(index=False):
            rows.append(dict(date=str(ym), prod=r.prod, dir=r.dir, weight=r.weight,
                             mom60=r.mom60, vol20=r.vol20))
    pd.DataFrame(rows).query("date >= '2024-10'").to_csv(OUT / "futures_monthly.csv",
                                                         index=False, encoding="utf-8-sig")

    # 当前套利目标（前 2 包）
    d0 = pd.Timestamp("2026-10-30")
    act = a[(pd.to_datetime(a["entry"]) <= d0) & (pd.to_datetime(a["expiry"]) >= d0)].copy()
    act["dte"] = (pd.to_datetime(act["expiry"]) - d0).dt.days
    near = act[act["dte"] <= 90]
    act = (near if len(near) >= 2 else act).sort_values("net", ascending=False).head(2)
    act.to_csv(OUT / "arb_current_target.csv", index=False, encoding="utf-8-sig")

    print(P.round(4).to_string(index=False))
    print(S.head(12).round(4).to_string(index=False))
    print("trades", len(o), len(a), "futures", len(fut), "arb target", len(act))


if __name__ == "__main__":
    main()
