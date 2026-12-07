"""中证1000 全成分 × TimesFM：Stage 0 数据准备。

产出（给云端训练 + 本地回测共用）
    cs1000/out/as_panel.parquet   长表：date, code, y=log(后复权价), rv20, absret, log_amount, turnover
    cs1000/out/as_meta.json       规模/覆盖/训练窗数

口径
    * 价格：close_hfq（后复权），2020-01-02 ~ 2026-11-18
    * 股票池：rebal.parquet 里出现过的全部代码（2449 只）+ 中证1000 时点成分标记
    * 协变量（都只用 t 及以前）：
          rv20       = 20 日对数收益标准差
          absret     = |当日对数收益|
          log_amount = log1p(成交额)；成交额 = 成交量(股) × 原始收盘价
          turnover   = 成交量 / 流通股本
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
START, END = "2020-01-01", "2026-11-18"


def say(*a):
    print(*a, flush=True)


def main():
    close = pd.read_parquet(OUT / "close_hfq.parquet").loc[START:END]
    vol = pd.read_parquet(OUT / "volume.parquet").loc[START:END]
    rebal = pd.read_parquet(OUT / "rebal.parquet")
    codes = sorted(rebal["code"].unique())
    codes = [c for c in codes if c in close.columns]
    say(f"[data] 日线 {close.shape}；时点成分覆盖代码 {len(codes)}")

    raw = {}
    for c in codes:
        f = OUT / "px" / f"{c}.parquet"
        if f.exists():
            d = pd.read_parquet(f, columns=["date", "close_raw", "volume", "outstanding_share"])
            d["date"] = pd.to_datetime(d["date"])
            raw[c] = d.set_index("date")
    say(f"[data] 原始价文件 {len(raw)} 只")

    rows = []
    for c in codes:
        px = close[c]
        lp = np.log(px.where(px > 0)).ffill()
        ret = lp.diff()
        r = raw.get(c)
        if r is not None:
            amt = (r["volume"].reindex(close.index) * r["close_raw"].reindex(close.index))
            turn = (r["volume"] / r["outstanding_share"]).reindex(close.index)
        else:
            amt = pd.Series(np.nan, index=close.index)
            turn = pd.Series(np.nan, index=close.index)
        df = pd.DataFrame({
            "date": close.index, "code": c,
            "y": lp.to_numpy(),
            "rv20": ret.rolling(20, min_periods=15).std().to_numpy(),
            "absret": ret.abs().to_numpy(),
            "log_amount": np.log1p(amt.replace(0, np.nan)).to_numpy(),
            "turnover": turn.replace([np.inf, -np.inf], np.nan).clip(0, 1).to_numpy(),
        })
        rows.append(df)
    P = pd.concat(rows, ignore_index=True)
    P = P.dropna(subset=["y", "rv20", "absret", "log_amount", "turnover"])
    # 极端值处理（避免个别错误数据主导训练）
    for k in ("rv20", "absret"):
        hi = P[k].quantile(0.999)
        P[k] = P[k].clip(upper=hi)
    P["log_amount"] = P["log_amount"].clip(P["log_amount"].quantile(0.001), P["log_amount"].quantile(0.999))
    P["turnover"] = P["turnover"].clip(upper=P["turnover"].quantile(0.999))
    P = P.sort_values(["code", "date"]).reset_index(drop=True)
    P.to_parquet(OUT / "as_panel.parquet")
    tr = P[(P["date"] <= "2023-12-31")]
    meta = dict(rows=int(len(P)), codes=int(P["code"].nunique()),
                date_range=[str(P["date"].min().date()), str(P["date"].max().date())],
                train_rows=int(len(tr)), train_codes=int(tr["code"].nunique()),
                train_windows_est=int(len(tr) / 4),
                size_mb=round((OUT / "as_panel.parquet").stat().st_size / 1e6, 1))
    (OUT / "as_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(json.dumps(meta, ensure_ascii=False))
    say(f"→ {OUT/'as_panel.parquet'}")


if __name__ == "__main__":
    main()
