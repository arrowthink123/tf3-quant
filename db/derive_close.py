"""派生表（新增口径）：收盘价主力连续 —— 与 main_adj 完全同换月日程，只换价格口径。

为什么要有这张表（见 报告归档_20261120_改进落地 第 1 节）：
    main_adj 用 `settle`（结算价 ≈ 当日 VWAP）链式复权，会人为制造正自相关
    （实测 lag1 +0.14 ~ +0.19，而收盘价只有 0.00），
    任何"因子 / 趋势 / 动量"类研究用 main_adj.ret 都会被系统性高估。

口径（与 main_adj 对齐，便于逐日对照）
    * 换月日程、主力合约：直接复用 main_adj.main_contract（不再自己挑一遍）
    * 持有日：        ret_t = close_t / close_{t-1} - 1
    * 换月日：        ret_t = close_new_t / close_new_{t-1} - 1（用新合约自己前一日收盘，消除换月跳空）
    * close 缺失：    退回该日 settle，并置 close_fallback = 1（便于统计影响）
    * adj_close = 1000 × cumprod(1+ret)，与 main_adj 同一"起点 1000"惯例

输出
    db/tables/main_close.parquet       date/prod/main_contract/price/ret/adj_close/oi/status/pick/exchange/settle/close_fallback
    db/tables/main_close_qa.csv        逐品种体检：两口径自相关/波动/年化，谁被污染了一眼看穿

用法
    python -m db.derive_close          （或 cd db && python derive_close.py）
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from dbconfig import TABLES, say
except ImportError:                                    # 从 db/ 目录直接跑
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dbconfig import TABLES, say

t0 = time.time()


def _save(df: pd.DataFrame, name: str) -> None:
    p = TABLES / f"{name}.parquet"
    df.to_parquet(p, index=False)
    say(f"  -> {p.name:<26} {len(df):>9,} 行  {p.stat().st_size / 1e6:7.1f} MB")


def build_main_close() -> pd.DataFrame:
    say("[1] 收盘价主力连续 ...")
    M = pd.read_parquet(TABLES / "main_adj.parquet")
    F = pd.read_parquet(TABLES / "futures_daily.parquet",
                        columns=["date", "contract", "close", "settle"])

    # (date, contract) -> close / settle
    wide_c = F.pivot_table(index="date", columns="contract", values="close", aggfunc="last")
    wide_s = F.pivot_table(index="date", columns="contract", values="settle", aggfunc="last")

    out = []
    for prod, g in M.groupby("prod", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates = g["date"].to_numpy()
        contracts = g["main_contract"].fillna("").to_numpy()
        idx = pd.DatetimeIndex(dates)
        cvals = np.full(len(g), np.nan)
        svals = np.full(len(g), np.nan)
        for i, ct in enumerate(contracts):
            if ct and ct in wide_c.columns:
                cvals[i] = wide_c.at[idx[i], ct] if idx[i] in wide_c.index else np.nan
                svals[i] = wide_s.at[idx[i], ct] if idx[i] in wide_s.index else np.nan
        good = np.isfinite(cvals) & (cvals > 0)                 # close=0 是"没有成交"的脏值，必须当缺失
        cvals = np.where(good, cvals, np.nan)
        if not np.isfinite(cvals).any():                       # 退回复权结算价的整体（vendor 品种）
            d = g[["date", "prod", "main_contract", "price", "ret", "adj_close", "oi",
                   "status", "pick", "exchange"]].copy()
            d["settle"] = d["price"]
            d["close_fallback"] = 1
            out.append(d)
            continue

        fb = np.where(~np.isfinite(cvals), 1, 0)
        sgood = np.isfinite(svals) & (svals > 0)
        px = np.where(np.isfinite(cvals), cvals, np.where(sgood, svals, np.nan))  # 缺失用结算价顶上
        ret = np.zeros(len(g))
        for i in range(1, len(g)):
            if not np.isfinite(px[i]) or not np.isfinite(px[i - 1]) or px[i] <= 0 or px[i - 1] <= 0:
                ret[i] = 0.0
                continue
            if contracts[i] == contracts[i - 1]:
                base = px[i - 1]
            else:                                              # 换月：用新合约自己前一日收盘
                j = wide_c.index.get_indexer([idx[i - 1]])[0]
                ct = contracts[i]
                base = wide_c.at[idx[i - 1], ct] if (j >= 0 and ct in wide_c.columns) else np.nan
                if not (np.isfinite(base) and base > 0):
                    base = px[i - 1]                           # 兜底：旧合约前收（会有小跳空）
            ret[i] = px[i] / base - 1.0 if base > 0 else 0.0
        ret = np.clip(np.nan_to_num(ret, nan=0.0), -0.25, 0.25)

        out.append(pd.DataFrame(dict(
            date=dates, prod=prod, main_contract=contracts,
            price=px, ret=ret, adj_close=1000.0 * np.cumprod(1.0 + ret),
            oi=g["oi"].to_numpy(), status=g["status"].to_numpy(),
            pick=g["pick"].to_numpy(), exchange=g["exchange"].to_numpy(),
            settle=svals, close_fallback=fb)))

    D = pd.concat(out, ignore_index=True)
    return D


def qa(D: pd.DataFrame) -> pd.DataFrame:
    """逐品种体检：结算价口径 vs 收盘价口径"""
    say("[2] 体检：两种口径的自相关 / 波动 ...")
    M = pd.read_parquet(TABLES / "main_adj.parquet")
    rows = []
    for prod, g in D.groupby("prod", sort=False):
        g = g.sort_values("date")
        ms = M[M["prod"] == prod].sort_values("date")
        rc = g["ret"]
        rs = ms["ret"]
        if len(rc) < 250:
            continue
        rows.append(dict(
            prod=prod,
            days=len(rc),
            ac_close=round(float(rc.autocorr(1)), 4),
            ac_settle=round(float(rs.autocorr(1)), 4),
            vol_close=round(float(rc.std() * np.sqrt(252) * 100), 2),
            vol_settle=round(float(rs.std() * np.sqrt(252) * 100), 2),
            ann_close=round(float(rc.mean() * 252 * 100), 2),
            ann_settle=round(float(rs.mean() * 252 * 100), 2),
            fallback_pct=round(float(g["close_fallback"].mean() * 100), 2),
            caliber="close" if g["close_fallback"].mean() < 0.5 else "settle_only",
        ))
    Q = pd.DataFrame(rows).sort_values("ac_settle", ascending=False)
    p = TABLES / "main_close_qa.csv"
    Q.to_csv(p, index=False, encoding="utf-8-sig")
    say(f"  -> {p.name}")
    say(f"  全样本均值：lag1 自相关 收盘 {Q.ac_close.mean():+.4f} vs 结算 {Q.ac_settle.mean():+.4f}")
    say(f"  被污染最重(|ac| 最大)的 8 个品种：")
    for _, r in Q.reindex(Q.ac_settle.abs().sort_values(ascending=False).index).head(8).iterrows():
        say(f"    {r['prod']:<4} 结算 {r.ac_settle:+.3f} / 收盘 {r.ac_close:+.3f}   "
            f"年化 {r.ann_settle:6.2f}% → {r.ann_close:6.2f}%")
    return Q


def main() -> None:
    D = build_main_close()
    _save(D, "main_close")
    qa(D)
    say(f"完成，用时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
