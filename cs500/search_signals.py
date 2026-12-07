"""信号/组合搜索：用 TimesFM 的预测数据，怎么选股最能跑赢指数（2026-12-06）。

信号（都用「不晚于当日」的预测，全部无未来信息）
    slope5       p5 − last（预测点位斜率，用户原来的口径）
    score5       slope5 / (σ20·√5)（风险调整）
    slope10/20   p10/p20 − last（更长视界）
    blend5_20    0.5·z(slope5) + 0.5·z(slope20)（截面 z）
    resid5       slope5 对 σ20 做截面回归后的残差（剔除「低波动」这一层）
    dslope5      slope5 − 20 日前的 slope5（预测本身的动量）
    mix_rev5     0.5·z(slope5) + 0.5·z(−过去5日收益)（模型 + 短期反转）
    lowvol_tilt  z(slope5) − 0.5·z(σ20)（显式压低波动）
    rank_prod    rank(slope5) × rank(−σ20)（双因子交叉）

组合维度
    top 10/20/35/50% ｜ 权重 mcap/equal/score ｜ 缓冲带 0/0.8 ｜ 调仓 M/T（触发 −0.5%）

产出
    cs500/out/search_stage1.csv / search_stage2.csv / search.json
用法
    python -X utf8 -m cs500.search_signals
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cs500.engine import simulate_scores, excess_stats  # noqa: E402

CS = BASE / "cs1000" / "out"
O5 = BASE / "cs500" / "out"
IDX = {"cq1000": "sh000852", "cq500": "sh000905", "cq300": "sh000300"}
UNI = {"cq1000": CS / "rebal.parquet",
       "cq500": O5 / "rebal500_proxy.parquet",
       "cq300": O5 / "rebal300_proxy.parquet"}


def say(*a):
    print(*a, flush=True)


def zs(s: pd.Series) -> pd.Series:
    r = s.rank()
    return (r - r.mean()) / (r.std(ddof=0) or 1.0)


def build_signals(P: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    P["slope5"] = P["p5"] - P["last"]
    P["score5"] = P["slope5"] / (P["sigma"] * np.sqrt(5)).replace(0, np.nan)
    P["slope10"] = P["p10"] - P["last"]
    P["slope20"] = P["p20"] - P["last"]
    g = P.groupby("date")
    for c in ("slope5", "slope20", "sigma"):
        P[f"z_{c}"] = g[c].transform(zs)
    P["blend5_20"] = 0.5 * P["z_slope5"] + 0.5 * P["z_slope20"]
    # resid5：slope5 对 sigma 的截面残差
    P["resid5"] = P["z_slope5"] - P.groupby("date").apply(
        lambda t: np.polyfit(t["z_sigma"], t["z_slope5"], 1)[0] * t["z_sigma"]).reset_index(level=0, drop=True)
    # 预测自身的动量
    P = P.sort_values(["code", "date"])
    P["dslope5"] = P.groupby("code")["slope5"].diff(20)
    # 与过去 5 日反转结合
    lr = np.log(px.where(px > 0))
    r5 = (lr - lr.shift(5)).stack()
    r5.index.names = ["date", "code"]
    P = P.merge(r5.rename("ret5").reset_index(), on=["date", "code"], how="left")
    P["z_ret5"] = P.groupby("date")["ret5"].transform(lambda s: zs(-s))
    P["mix_rev5"] = 0.5 * P["z_slope5"] + 0.5 * P["z_ret5"]
    P["lowvol_tilt"] = P["z_slope5"] - 0.5 * P["z_sigma"]
    P["rank_prod"] = P.groupby("date")["slope5"].rank(pct=True) * \
        P.groupby("date")["sigma"].rank(pct=True, ascending=False)
    return P.dropna(subset=["slope5"])


SIGNALS = ["slope5", "score5", "slope10", "slope20", "blend5_20", "resid5",
           "dslope5", "mix_rev5", "lowvol_tilt", "rank_prod"]


def load(univ: str, model="ftasl2"):
    d = O5 if univ == "cq500" else (O5 if univ == "cq300" else CS)
    P = pd.read_parquet(d / f"as_preds_{model}_{univ}.parquet")
    P["date"] = pd.to_datetime(P["date"])
    P["code"] = P["code"].astype(str)
    px = pd.read_parquet(CS / "close_hfq_long.parquet").ffill()
    px.index = pd.to_datetime(px.index)
    idx = pd.read_parquet(BASE / "db/raw/index_daily.parquet")
    idxs = idx[idx.symbol == IDX[univ]].set_index("date")["close"].sort_index()
    U = pd.read_parquet(UNI[univ])
    U["date"] = pd.to_datetime(U["date"])
    U["code"] = U["code"].astype(str)
    return P, px, idxs, U


def evaluate(P, px, idxs, U, sig, **kw):
    S = P[["date", "code"]].copy()
    S["signal"] = P[sig]
    S = S.dropna(subset=["signal"])
    B = simulate_scores(S, px, idxs, U, **kw)
    s = excess_stats(B)
    return B, s


def main() -> None:
    out = {}
    rows1, rows2 = [], []
    for univ in ("cq1000", "cq500"):
        P, px, idxs, U = load(univ)
        P = build_signals(P, px)
        say(f"[{univ}] 预测 {len(P):,} 行 / {P['date'].nunique()} 天 / 信号 {len(SIGNALS)}")
        # 阶段 1：固定组合（M / top35 / mcap / buffer 0.8）
        res1 = {}
        for sig in SIGNALS:
            B, s = evaluate(P, px, idxs, U, sig, mode="M", top=0.35, wmode="mcap", buffer=0.8)
            res1[sig] = s
            rows1.append(dict(univ=univ, signal=sig, diff_bp=round(s["mean_bp"], 2),
                              ann=round(s["ann"], 2), ir=round(s["ir"], 3), t=round(s["t"], 2),
                              long=round(s["long"]["cagr"], 2), mdd=round(s["long"]["mdd"], 2),
                              reb=s["rebalances"]))
            say(f"   {sig:12s} 日均 {s['mean_bp']:+6.2f}bp 年化 {s['ann']:+6.2f}% IR {s['ir']:+5.2f} "
                f"多头 {s['long']['cagr']:6.2f}% MDD {s['long']['mdd']:6.2f}%")
        # 阶段 2：取 IR 前 2 的信号，扫组合维度
        best2 = sorted(res1, key=lambda k: res1[k]["ir"], reverse=True)[:2]
        say(f"  → 阶段 2 用 {best2}")
        for sig in best2:
            for top in (0.10, 0.20, 0.35, 0.50):
                for wmode in ("mcap", "equal", "score"):
                    for buffer in (0.0, 0.8):
                        for mode in ("M", "T"):
                            B, s = evaluate(P, px, idxs, U, sig, mode=mode, top=top,
                                            wmode=wmode, buffer=buffer)
                            rows2.append(dict(univ=univ, signal=sig, rebal=mode, top=top, wmode=wmode,
                                              buffer=buffer, diff_bp=round(s["mean_bp"], 2),
                                              ann=round(s["ann"], 2), ir=round(s["ir"], 3),
                                              t=round(s["t"], 2), long=round(s["long"]["cagr"], 2),
                                              mdd=round(s["long"]["mdd"], 2), reb=s["rebalances"]))
    A1 = pd.DataFrame(rows1).sort_values(["univ", "ir"], ascending=[True, False])
    A2 = pd.DataFrame(rows2).sort_values(["univ", "ir"], ascending=[True, False])
    A1.to_csv(O5 / "search_stage1.csv", index=False, encoding="utf-8-sig")
    A2.to_csv(O5 / "search_stage2.csv", index=False, encoding="utf-8-sig")
    say("\n=== 阶段 2 前 10（中证1000）===")
    say(A2[A2.univ == "cq1000"].head(10).to_string(index=False))
    say("\n=== 阶段 2 前 10（中证500）===")
    say(A2[A2.univ == "cq500"].head(10).to_string(index=False))
    (O5 / "search.json").write_text(json.dumps(
        dict(stage1=A1.to_dict("records"), stage2=A2.to_dict("records")), ensure_ascii=False, indent=1), "utf-8")
    say(f"-> {O5/'search.json'}")


if __name__ == "__main__":
    main()
