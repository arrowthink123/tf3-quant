"""趋势腿：不依赖 qiquan 因子文件，直接从 db/tables/main_close 自算信号。

规则（与 qiquan `run_futures.py` 的「41 品种 top25 / mom60」一致）
    * 池：`fut_factors_core.parquet` 的品种清单（只取清单，不取数据；缓存到 out/core_products.json）
    * 过滤：oi ≥ 20000、成交 ≥ 2000、vol20 > 0、日期 ≥ 2021-01-04
    * 信号：mom60 = 过去 60 日收益之和；截面 z-score
    * 权重：score / vol20（逆波动），按 |w| 归一；top25 按全样本 OI 中位数
    * 回测：每 21 日调仓、2% 免交易带、8% 波动目标、单边 5bp 成本
    * 口径：收盘价（main_close）；同时输出结算价版本（main_adj）做对照

用法
    python -m portfolio.fut_self                # 输出 out/fut_close_v2.parquet + 对照指标
    python -m portfolio.fut_self --price settle # 结算价版本
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db" / "tables"
OUT = ROOT / "portfolio" / "out"
QQ = Path(r"D:\qiquan\全部进度_20261031") / "04_数据" / "data"
CORE_JSON = OUT / "core_products.json"

EQUITY = 10_000_000.0
KW = dict(w_carry=0.0, w_mom=1.0, mom_col="mom60", top_n=25)
BK = dict(rebal=21, band=0.02, vol_target=0.08, cost_bp=5.0, max_lev=4.0)
MIN_OI, MIN_VOL = 20000.0, 2000.0
START = "2021-09-28"   # 与已发布趋势腿同一调仓相位（2021-09-28 起）


def core_products() -> list[str]:
    if CORE_JSON.exists():
        return json.loads(CORE_JSON.read_text(encoding="utf-8"))
    f = pd.read_parquet(QQ / "fut_factors_core.parquet", columns=["prod"])
    prods = sorted(f["prod"].astype(str).unique().tolist())
    CORE_JSON.write_text(json.dumps(prods, ensure_ascii=False, indent=1), encoding="utf-8")
    return prods


def _cs_z(df: pd.DataFrame, col: str, min_n: int = 6) -> pd.Series:
    g = df.groupby("date")[col]
    n = g.transform("size"); mu = g.transform("mean"); sd = g.transform("std")
    return ((df[col] - mu) / sd.replace(0, np.nan)).where(n >= min_n)


def build_frame(price: str = "close") -> pd.DataFrame:
    """复刻 qiquan 因子口径：near/far = OI 前二（oi≥2万），ret=log(near_t/near_{t-1})。

    信号用近月（未复权的 log 收益，含换月跳空，与 qiquan 一致）；
    P&L 可选 close（main_close，复权）或 settle（main_adj，复权）。
    """
    fd = pd.read_parquet(DB / "futures_daily.parquet",
                         columns=["date", "prod", "contract", "yyyymm",
                                  "settle", "close", "volume", "oi"])
    fd["date"] = pd.to_datetime(fd["date"])
    fd["prod"] = fd["prod"].astype(str)
    fd = fd[(fd["oi"] >= MIN_OI) & fd["settle"].notna() & (fd["settle"] > 0)]
    fd = fd.sort_values(["prod", "date", "oi"], ascending=[True, True, False])
    fd["rk"] = fd.groupby(["prod", "date"])["oi"].rank(ascending=False, method="first")
    two = fd[fd["rk"] <= 2]
    near = two[two["rk"] == 1].set_index(["date", "prod"])
    far = two[two["rk"] == 2].set_index(["date", "prod"])[["yyyymm", "settle", "oi"]]
    f = near[["yyyymm", "settle", "volume", "oi"]].rename(
        columns={"yyyymm": "m_near", "settle": "near", "volume": "vol", "oi": "oi"})
    f = f.join(far.rename(columns={"yyyymm": "m_far", "settle": "far", "oi": "oi_far"}), how="inner")
    f = f.reset_index()

    def mord(m):
        m = m.astype("int64")
        return (m // 100) * 12 + (m % 100)

    f["gap"] = mord(f["m_far"]) - mord(f["m_near"])
    f = f[(f["gap"] > 0) & (f["gap"] <= 6)].sort_values(["prod", "date"])
    f["ret_near"] = f.groupby("prod")["near"].transform(lambda x: np.log(x / x.shift()))
    f["vol20"] = f.groupby("prod")["ret_near"].transform(
        lambda x: x.rolling(20, min_periods=12).std())
    f["mom60"] = f.groupby("prod")["ret_near"].transform(
        lambda x: np.log(x.add(1).rolling(60, min_periods=48).apply(np.prod, raw=True)))
    f["mom120"] = f.groupby("prod")["ret_near"].transform(
        lambda x: np.log(x.add(1).rolling(120, min_periods=96).apply(np.prod, raw=True)))

    table = "main_close" if price == "close" else "main_adj"
    m = pd.read_parquet(DB / f"{table}.parquet", columns=["date", "prod", "ret"])
    m["date"] = pd.to_datetime(m["date"]); m["prod"] = m["prod"].astype(str)
    f = f.merge(m.rename(columns={"ret": "ret_px"}), on=["date", "prod"], how="left")
    f["ret"] = f["ret_near"] if price == "near" else f["ret_px"]

    f = f[f["date"] >= pd.Timestamp(START)]
    f = f[f["prod"].isin(core_products())]
    f = f[(f["oi"] >= MIN_OI) & (f["vol"] >= MIN_VOL) & (f["vol20"] > 0)]
    f = f.dropna(subset=["mom60", "vol20", "ret"])
    return f.sort_values(["date", "prod"]).reset_index(drop=True)


def build_weights(f: pd.DataFrame) -> pd.DataFrame:
    d = f.copy()
    liq = (d.groupby("prod")["oi"].median().sort_values(ascending=False)
             .head(KW["top_n"]).index)
    d = d[d["prod"].isin(liq)]
    d["zm"] = _cs_z(d, KW["mom_col"]).fillna(0.0)
    d["score"] = d["zm"]
    d = d.dropna(subset=["score"])
    d["raw"] = d["score"] / d["vol20"].clip(lower=1e-4)
    s = d.groupby("date")["raw"].transform(lambda x: x.abs().sum())
    d["w"] = (d["raw"] / s.replace(0, np.nan)).fillna(0.0)
    return d


def backtest(d: pd.DataFrame) -> pd.DataFrame:
    dates = np.sort(d["date"].unique())
    pw = d.pivot_table(index="date", columns="prod", values="w", aggfunc="last").fillna(0.0)
    pr = (d.pivot_table(index="date", columns="prod", values="ret", aggfunc="last")
            .reindex(pw.index).shift(-1))
    W, Rp = pw.to_numpy(), pr.fillna(0.0).to_numpy()
    n, k = W.shape
    hold = np.zeros(k); unit = np.zeros(n); turn = np.zeros(n)
    for i in range(n):
        if i % BK["rebal"] == 0:
            new = W[i].copy()
            diff = np.abs(new - hold)
            keep = (diff < BK["band"]) & (hold != 0)
            new[keep] = hold[keep]
            turn[i] = np.abs(new - hold).sum()
            hold = new
        unit[i] = float(hold @ Rp[i])
    s = pd.Series(unit, index=pw.index)
    sig = s.rolling(60, min_periods=20).std() * np.sqrt(252)
    lev = (BK["vol_target"] / sig.replace(0, np.nan)).clip(upper=BK["max_lev"]).fillna(0.0)
    cost = turn * (BK["cost_bp"] / 1e4) * lev.to_numpy()
    net = s.to_numpy() * lev.to_numpy() - cost
    out = pd.DataFrame({"unit": s, "lev": lev, "turn": turn, "cost": cost, "ret": net},
                       index=pw.index)
    out["pnl_yuan"] = out["ret"] * EQUITY
    return out


def stat(r: pd.Series) -> dict:
    r = r.dropna(); nav = (1 + r).cumprod(); yrs = len(r) / 252
    cagr = float(nav.iloc[-1] ** (1 / yrs) - 1)
    vol = float(r.std() * np.sqrt(252)); dd = float((nav / nav.cummax() - 1).min())
    return {"cagr": round(cagr * 100, 2), "vol": round(vol * 100, 2),
            "mdd": round(dd * 100, 2), "calmar": round(cagr / abs(dd), 2),
            "autocorr": round(float(r.autocorr(1)), 3), "days": len(r)}


def run(price: str = "close") -> pd.DataFrame:
    f = build_frame(price)
    d = build_weights(f)
    return backtest(d)


def run_phases(price: str = "close", rebal: int | None = None) -> pd.DataFrame:
    """同一策略、21 个调仓相位各跑一遍（每个相位 1/21 资金）→ 消除相位运气。"""
    rebal = rebal or BK["rebal"]
    f = build_frame(price)
    d = build_weights(f)
    pw = d.pivot_table(index="date", columns="prod", values="w", aggfunc="last").fillna(0.0)
    pr = (d.pivot_table(index="date", columns="prod", values="ret", aggfunc="last")
            .reindex(pw.index).shift(-1))
    W, Rp = pw.to_numpy(), pr.fillna(0.0).to_numpy()
    n, k = W.shape
    cols = {}
    for phase in range(rebal):
        hold = np.zeros(k); unit = np.zeros(n); turn = np.zeros(n)
        for i in range(n):
            if (i - phase) % rebal == 0:
                new = W[i].copy()
                diff = np.abs(new - hold)
                keep = (diff < BK["band"]) & (hold != 0)
                new[keep] = hold[keep]
                turn[i] = np.abs(new - hold).sum()
                hold = new
            unit[i] = float(hold @ Rp[i])
        s_ = pd.Series(unit, index=pw.index)
        sig = s_.rolling(60, min_periods=20).std() * np.sqrt(252)
        lev = (BK["vol_target"] / sig.replace(0, np.nan)).clip(upper=BK["max_lev"]).fillna(0.0)
        cols[f"p{phase:02d}"] = s_.to_numpy() * lev.to_numpy() - turn * (BK["cost_bp"] / 1e4) * lev.to_numpy()
    out = pd.DataFrame(cols, index=pw.index)
    out["ens"] = out.mean(axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", default="close", choices=["close", "settle", "near"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    p_close = run("close")
    p_settle = run("settle")
    old = pd.read_parquet(OUT / "fut_close.parquet")
    sub = slice("2022-08-31", "2026-10-30")
    a, b = p_close["ret"].loc[sub].dropna(), old["ret"].loc[sub].dropna()
    idx = a.index.intersection(b.index)
    res = {"close": stat(p_close["ret"].loc[sub]),
           "settle": stat(p_settle["ret"].loc[sub]),
           "old_close": stat(old["ret"].loc[sub]),
           "corr_with_old_close": round(float(a.loc[idx].corr(b.loc[idx])), 4),
           "corr_with_published_fut": round(float(
               p_close["ret"].loc[sub].corr(
                   pd.read_parquet(OUT / "legs4.parquet")["fut"].loc[sub])), 4),
           "last_date": str(p_close.index.max().date())}
    print(json.dumps(res, ensure_ascii=False, indent=1))

    out = pd.DataFrame({"ret": p_close["ret"], "ret_settle": p_settle["ret"],
                        "lev": p_close["lev"], "turn": p_close["turn"]})
    out.index.name = "date"
    out.to_parquet(OUT / "fut_close_v2.parquet")
    (OUT / "fut_close_v2.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {OUT / 'fut_close_v2.parquet'}  {out.index.min().date()} ~ {out.index.max().date()}")


if __name__ == "__main__":
    main()
