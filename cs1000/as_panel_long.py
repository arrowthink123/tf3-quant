"""A 股「全宇宙」长表：5,193 只 × 2000-2026（给 TimesFM 大力微调用）。

和 `cs1000/as_panel.py` 的区别
    旧：2,449 只（中证1000 时点成分并集）× 2020-2026
    新：**全部 5,193 只**（含 331 只已退市）× **2000-2026**

口径与旧表**完全一致**（这样两次微调可以直接对比，不用怀疑是特征变了）
    y           = log(后复权收盘价)
    rv20        = 20 日对数收益标准差
    absret      = |当日对数收益|
    log_amount  = log1p(成交额)，成交额 = 成交量(股) × 原始收盘价
    turnover    = 成交量 / 流通股本
    切分        = train ≤2023-12-31 ｜ val 2024-01-01~06-30 ｜ test 2024-07-01~

用法
    python -X utf8 -m cs1000.as_panel_long
产出
    cs1000/out/as_panel_long.parquet
    cs1000/out/as_meta_long.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "cs1000" / "out"
PXL = OUT / "px_long"
MIN_ROWS = 260          # 少于一年数据的股票不进表（避免碎片序列污染窗口）


def say(*a):
    print(*a, flush=True)


def main() -> None:
    close = pd.read_parquet(OUT / "close_hfq_long.parquet")
    say(f"[data] 后复权宽表 {close.shape}  {close.index.min().date()}~{close.index.max().date()}")
    codes = [c for c in close.columns if (PXL / f"{c}.parquet").exists()]
    say(f"[data] 原始价文件 {len(codes)} 只（宽表里 {close.shape[1]} 只）")

    rows, miss = [], []
    for k, c in enumerate(codes, 1):
        f = PXL / f"{c}.parquet"
        if not f.exists():
            miss.append(c)
            continue
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates("date").set_index("date").reindex(close.index)
        if "outstanding_share" not in d.columns:
            d["outstanding_share"] = np.nan          # 少数退市/极老股票缺股本 → 换手率缺失
        if "close_raw" not in d.columns:
            d["close_raw"] = np.nan                  # → 成交额缺失
        d = d[~d.index.duplicated(keep="first")]
        px = close[c]
        lp = np.log(px.where(px > 0)).ffill()
        ret = lp.diff()
        amt = (d["volume"] * d["close_raw"])
        turn = (d["volume"] / d["outstanding_share"]).replace([np.inf, -np.inf], np.nan).clip(0, 1)
        df = pd.DataFrame({
            "date": close.index, "code": c,
            "y": lp.to_numpy(),
            "rv20": ret.rolling(20, min_periods=15).std().to_numpy(),
            "absret": ret.abs().to_numpy(),
            "log_amount": np.log1p(amt.replace(0, np.nan)).to_numpy(),
            "turnover": turn.to_numpy(),
        })
        df = df.dropna(subset=["y", "rv20", "absret", "log_amount", "turnover"])
        if len(df) >= MIN_ROWS:
            rows.append(df)
        if k % 500 == 0:
            say(f"  {k}/{len(codes)} 已并入 {len(rows)} 只")

    P = pd.concat(rows, ignore_index=True)
    say(f"[panel] 原始行 {len(P):,}")
    # 极端值处理（与旧表同一套分位数口径）
    for k in ("rv20", "absret"):
        P[k] = P[k].clip(upper=P[k].quantile(0.999))
    P["log_amount"] = P["log_amount"].clip(P["log_amount"].quantile(0.001),
                                           P["log_amount"].quantile(0.999))
    P["turnover"] = P["turnover"].clip(upper=P["turnover"].quantile(0.999))
    P = P.sort_values(["code", "date"]).reset_index(drop=True)

    p = OUT / "as_panel_long.parquet"
    P.to_parquet(p, index=False)

    trn = P[P["date"] <= pd.Timestamp("2023-12-31")]
    val = P[(P["date"] >= pd.Timestamp("2024-01-01")) & (P["date"] <= pd.Timestamp("2024-06-30"))]
    tst = P[P["date"] >= pd.Timestamp("2024-07-01")]
    lens = trn.groupby("code").size()

    def w(n, ctx=256, h=32, s=4):
        return max(0, (n - ctx - h + 1 + s - 1) // s) if n >= ctx + h else 0

    meta = dict(
        rows=int(len(P)), codes=int(P["code"].nunique()),
        date_range=[str(P["date"].min().date()), str(P["date"].max().date())],
        train_rows=int(len(trn)), train_codes=int(trn["code"].nunique()),
        train_windows_stride4=int(sum(w(x) for x in lens)),
        val_rows=int(len(val)), test_rows=int(len(tst)),
        med_days_per_stock=int(lens.median()),
        size_mb=round(p.stat().st_size / 1e6, 1),
        covs=["rv20", "absret", "log_amount", "turnover"],
        note="全宇宙（含退市）；口径与 as_panel.parquet 完全一致，可比",
    )
    (OUT / "as_meta_long.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    say(json.dumps(meta, ensure_ascii=False, indent=1))
    if miss:
        say(f"[warn] 缺原始价文件 {len(miss)} 只（已跳过）")
    say(f"-> {p}")


if __name__ == "__main__":
    main()
