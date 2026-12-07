"""趋势腿（fut）的**收盘价口径**版本 —— 与 main_adj/结算价版本同一条策略、同一套信号。

为什么要有这个文件
    趋势腿原来用结算价收益回测（年化 10.4% / Calmar 1.02），
    换成收盘价后是 7.4% / 0.67（见 报告归档_20261120_改进落地 第 1 节）。
    这里把"正确口径"的趋势腿做成正式产物，供 combine / shadow / 看板直接引用。

口径
    * 信号：完全沿用 qiquan 的 fut_factors.parquet（mom60 等，用结算价算信号没问题）
    * 盈亏：db/api.main_close() 的收盘价收益（同一换月日程）
    * 策略参数：与 run_futures.py 的 "41 品种 top25" 一致
      top_n=25 / w_mom=1 / mom60 / 月调仓 / 免交易带 2% / 波动率目标 8% / 成本 5bp

输出
    portfolio/out/fut_close.parquet   date / ret / unit / lev / cost / net
    portfolio/out/fut_close.json      指标 + 与结算价版本的对照

用法
    python -m portfolio.fut_close
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QQ = Path(r"D:\qiquan\全部进度_20261031")
OUT = ROOT / "portfolio" / "out"
OUT.mkdir(parents=True, exist_ok=True)

EQUITY = 10_000_000.0
KW = dict(w_carry=0.0, w_mom=1.0, mom_col="mom60", top_n=25)
BK = dict(rebal=21, band=0.02, vol_target=0.08)


def _engine():
    sys.path.insert(0, str(QQ / "03_代码" / "scripts"))
    import run_futures as rf          # noqa: PLC0415
    rf.ROOT = QQ / "04_数据"           # 他们的数据实际放在 04_数据/data
    return rf


def _close_ret() -> pd.DataFrame:
    """收盘价日收益（长表 date/prod/ret_close）"""
    sys.path.insert(0, str(ROOT / "db"))
    import api                        # noqa: PLC0415
    d = api.main_close()[["date", "prod", "ret", "close_fallback"]]
    return d.rename(columns={"ret": "ret_close"})


def build() -> tuple[pd.Series, pd.Series, dict]:
    rf = _engine()
    f = rf.load(core_only=True)
    f = f.merge(_close_ret(), on=["date", "prod"], how="left")
    miss = f["ret_close"].isna().mean()
    print(f"因子表 {f.shape}  收盘价收益命中 {100*(1-miss):.1f}%")

    def run(col: str):
        g = f.copy()
        g["ret"] = g[col]
        d = rf.build_weights(g, **KW)
        bt = rf.backtest(d, **BK)
        return bt["pnl_yuan"] / EQUITY, bt

    p_close, bt_c = run("ret_close")
    p_pub, bt_s = run("ret")

    sub = slice("2022-08-31", "2026-10-30")
    def m(r: pd.Series) -> dict:
        r = r.loc[sub].dropna()
        eq = (1 + r).cumprod(); yrs = len(r) / 252
        cagr = eq.iloc[-1] ** (1 / yrs) - 1
        vol = r.std() * np.sqrt(252); dd = (eq / eq.cummax() - 1).min()
        return {"cagr": round(cagr * 100, 2), "vol": round(vol * 100, 2),
                "sharpe": round(cagr / vol, 2), "mdd": round(dd * 100, 2),
                "calmar": round(cagr / abs(dd), 2), "autocorr": round(float(r.autocorr(1)), 3),
                "days": len(r)}

    res = {"close": m(p_close), "settle": m(p_pub),
           "corr_with_published_fut": round(float(p_pub.loc[sub].corr(
               pd.read_parquet(OUT / "legs4.parquet")["fut"].loc[sub])), 4)}
    return p_close, p_pub, res


def main() -> None:
    p_close, p_pub, res = build()
    out = pd.DataFrame({"ret": p_close, "ret_settle": p_pub})
    out.index.name = "date"
    out.to_parquet(OUT / "fut_close.parquet")
    (OUT / "fut_close.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"-> {(OUT / 'fut_close.parquet')}")


if __name__ == "__main__":
    main()
