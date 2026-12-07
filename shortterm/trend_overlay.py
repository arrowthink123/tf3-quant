"""① 在**现有趋势腿的原始权重**上加 Ross 风控：结构位止损 + 1R 移动止损

做法（不重造信号，只改出场）
----------------------------
直接复用 `D:\\qiquan\\全部进度_20261031\\03_代码\\scripts\\run_futures.py`：
  build_weights(f, w_carry=0, w_mom=1, mom_col='mom60', top_n=25)  → 逐日目标权重
  backtest 的滚动 60 日波动率目标 / 免交易带 2% / 21 日调仓 —— 全部保留。

只加一条：**持仓期间的价格止损**（Ross Hook 的风控结构）
  struct    结构位止损：10 日摆动低点 − 0.5×ATR14（多）/ 摆动高点 + 0.5×ATR（空）
  struct1r  再加「赚到 1R → 止损推到最高收盘 − 1R」的移动止损
  chand     对照：Chandelier 3×ATR
止损打掉后该品种权重归零，**直到下一次调仓**才允许重新进场（避免当天来回打）。

价格口径：换月复权的日线 OHLC（`main_adj` 的 adj_close/price 因子乘到 `main_vendor` OHLC），
否则换月假跳空会让止损乱打（前作 v5 的教训）。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.trend_overlay
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QQ = Path(r"D:\qiquan\全部进度_20261031")
TABLES = ROOT / "db" / "tables"
EQUITY = 10_000_000.0

KW = dict(w_carry=0.0, w_mom=1.0, mom_col="mom60", top_n=25)
BK = dict(rebal=21, band=0.02, vol_target=0.08, cost_bp=5.0, max_lev=2.0)


def engine():
    sys.path.insert(0, str(QQ / "03_代码" / "scripts"))
    import run_futures as rf  # noqa: PLC0415
    rf.ROOT = QQ / "04_数据"
    return rf


def adj_ohlc() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """换月复权 OHLC → (open, high, low, close) 宽表（index=date, columns=prod）"""
    mv = pd.read_parquet(TABLES / "main_vendor.parquet")
    adj = pd.read_parquet(TABLES / "main_close.parquet", columns=["date", "prod", "price", "adj_close"])
    for df in (mv, adj):
        df["date"] = pd.to_datetime(df["date"])
        df["prod"] = df["prod"].str.upper()
    j = mv.merge(adj, on=["date", "prod"], how="inner")
    j["f"] = j["adj_close"] / j["price"]
    j = j[np.isfinite(j["f"]) & (j["f"] > 0) & (j["close"] > 0) & (j["volume"] > 0)]
    for c in ("open", "high", "low", "close"):
        j[f"a{c}"] = j[c] * j["f"]
    r = j.sort_values(["prod", "date"]).groupby("prod")["aclose"].pct_change()
    j = j[~(r.abs().reindex(j.index) > 0.30)]
    out = {}
    for c in ("open", "high", "low", "close"):
        out[c] = j.pivot_table(index="date", columns="prod", values=f"a{c}").ffill(limit=5)
    return out["open"], out["high"], out["low"], out["close"]


def atr(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()]).groupby(level=0).max()
    return tr.rolling(n, min_periods=n).mean()


def overlay(d: pd.DataFrame, mode: str = "none", stop_atr: float = 0.5,
            trail_r: float = 1.0, chand_atr: float = 3.0,
            swing_n: int = 10) -> pd.DataFrame:
    """在引擎权重上加止损，返回与 rf.backtest 同口径的逐日表。"""
    O, H, L, C = adj_ohlc()
    piv_w = d.pivot_table(index="date", columns="prod", values="w", aggfunc="last").fillna(0.0)
    idx = piv_w.index
    cols = list(piv_w.columns)
    H = H.reindex(idx).ffill(limit=5).reindex(columns=cols)
    L = L.reindex(idx).ffill(limit=5).reindex(columns=cols)
    C = C.reindex(idx).ffill(limit=5).reindex(columns=cols)
    A = atr(H, L, C, 14).reindex(idx)
    SL = L.rolling(swing_n).min().reindex(idx)
    SH = H.rolling(swing_n).max().reindex(idx)
    # 收益用引擎自己的 ret（与已发布趋势腿同源），价格只用来看止损位
    piv_r = d.pivot_table(index="date", columns="prod", values="ret", aggfunc="last")
    piv_r = piv_r.reindex(idx).reindex(columns=cols).fillna(0.0).shift(-1).fillna(0.0)
    Rp = piv_r.to_numpy()

    Wt = piv_w.to_numpy()
    Cn, Hn, Ln, An = C.to_numpy(), H.to_numpy(), L.to_numpy(), A.to_numpy()
    SLn, SHn = SL.to_numpy(), SH.to_numpy()

    n, k = Wt.shape
    hold = np.zeros(k)
    stopped = np.zeros(k, bool)     # 本调仓周期内已止损
    entry = np.full(k, np.nan)
    stop = np.full(k, np.nan)
    hi = np.full(k, np.nan)
    lo = np.full(k, np.nan)
    unit = np.zeros(n)
    turn = np.zeros(n)
    nstops = np.zeros(n)
    rebal, band = BK["rebal"], BK["band"]

    for i in range(n):
        # 1) 今日收益（旧持仓 × t→t+1 收益，与引擎 shift(-1) 口径一致）
        unit[i] = float(hold @ Rp[i])
        # 2) 止损判定（收盘价触发；触发后仓位归零，从明天起不再吃收益）
        if mode != "none":
            for j in np.flatnonzero(hold != 0):
                d0 = np.sign(hold[j])
                if not np.isfinite(Cn[i, j]):
                    continue
                hi[j] = max(hi[j], Cn[i, j]) if np.isfinite(hi[j]) else Cn[i, j]
                lo[j] = min(lo[j], Cn[i, j]) if np.isfinite(lo[j]) else Cn[i, j]
                if mode in ("struct", "struct1r"):
                    if mode == "struct1r" and np.isfinite(An[i, j]):
                        R = abs(entry[j] - stop[j])
                        if R > 0:
                            gain = (hi[j] - entry[j]) / R if d0 > 0 else (entry[j] - lo[j]) / R
                            if gain >= trail_r:
                                cand = hi[j] - trail_r * R if d0 > 0 else lo[j] + trail_r * R
                                stop[j] = max(stop[j], cand) if d0 > 0 else min(stop[j], cand)
                elif mode == "chand" and np.isfinite(An[i, j]):
                    cand = hi[j] - chand_atr * An[i, j] if d0 > 0 else lo[j] + chand_atr * An[i, j]
                    stop[j] = max(stop[j], cand) if d0 > 0 else min(stop[j], cand)
                if np.isfinite(stop[j]):
                    hit = (Cn[i, j] <= stop[j]) if d0 > 0 else (Cn[i, j] >= stop[j])
                    if hit:
                        hold[j] = 0.0
                        stopped[j] = True
                        nstops[i] += 1
        # 3) 调仓
        if i % rebal == 0:
            new = Wt[i].copy()
            if band > 0:
                keep = (np.abs(new - hold) < band) & (hold != 0)
                new[keep] = hold[keep]
            if mode != "none":
                new[stopped] = 0.0        # 本周期止损过的品种不再进
            turn[i] = float(np.abs(new - hold).sum())
            # 新开/反向的仓位 → 记录入场价和初始止损
            for j in np.flatnonzero(new != 0):
                if np.sign(new[j]) != np.sign(hold[j]) or not np.isfinite(entry[j]):
                    px = Cn[i, j]
                    if not np.isfinite(px) or px <= 0:
                        continue
                    d1 = np.sign(new[j])
                    a0 = An[i, j] if np.isfinite(An[i, j]) else 0.0
                    s = np.nan
                    if mode in ("struct", "struct1r", "chand"):
                        if mode == "chand":
                            s = px - d1 * chand_atr * a0
                        elif d1 > 0 and np.isfinite(SLn[i, j]):
                            s = SLn[i, j] - stop_atr * a0
                        elif d1 < 0 and np.isfinite(SHn[i, j]):
                            s = SHn[i, j] + stop_atr * a0
                    if not np.isfinite(s) or (d1 > 0 and s >= px) or (d1 < 0 and s <= px):
                        s = px - d1 * 0.03 * px      # 兜底 3%
                    entry[j], stop[j], hi[j], lo[j] = px, s, px, px
            hold = new.copy()
            stopped[:] = False
    s = pd.Series(unit, index=idx)
    sig = s.rolling(60, min_periods=20).std() * np.sqrt(252)
    lev = (BK["vol_target"] / sig.replace(0, np.nan)).clip(upper=BK["max_lev"]).fillna(0.0)
    cost = pd.Series(turn, index=idx) * (BK["cost_bp"] / 1e4) * lev
    net = s * lev - cost
    return pd.DataFrame({"unit": s, "lev": lev, "gross": s * lev, "cost": cost,
                         "net": net, "n_stop": pd.Series(nstops, index=idx),
                         "turn": pd.Series(turn, index=idx)})


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return {"年化%": round(cagr * 100, 2), "波动%": round(vol * 100, 2),
            "Sharpe": round(cagr / vol, 2) if vol else np.nan,
            "最大回撤%": round(dd * 100, 2),
            "Calmar": round(cagr / abs(dd), 2) if dd < 0 else np.nan,
            "日胜率": round(float((r > 0).mean()), 3)}


def main() -> None:
    pd.set_option("display.width", 220)
    rf = engine()
    f = rf.load(core_only=True)
    d = rf.build_weights(f, **KW)

    # 基线校验：与现有腿（fut_close.json）对得上才算复现成功
    base = overlay(d, mode="none")
    sub = slice("2022-08-31", "2026-10-30")
    m0 = metrics(base["net"].loc[sub])
    print("基线（无止损，复权收盘口径）：", m0)
    print("现有腿 fut_close.json：cagr 7.4 / vol 8.44 / mdd -10.68 / calmar 0.69（2022-08-31~2026-10-30）\n")

    rows = []
    for mode in ("none", "struct", "struct1r", "chand"):
        bt = overlay(d, mode=mode)
        for seg, sl in {"全期": slice("2021-09-28", "2026-10-30"),
                        "前半": slice("2021-09-28", "2024-03-31"),
                        "后半": slice("2024-04-01", "2026-10-30")}.items():
            m = metrics(bt["net"].loc[sl])
            m.update({"口径": mode, "区间": seg,
                      "止损/年": round(bt["n_stop"].loc[sl].sum() / max(len(bt.loc[sl]) / 252, 1e-9), 1),
                      "换手/年": round(bt["turn"].loc[sl].sum() / max(len(bt.loc[sl]) / 252, 1e-9), 2)})
            rows.append(m)
    r = pd.DataFrame(rows)
    cols = ["口径", "区间", "年化%", "波动%", "Sharpe", "最大回撤%", "Calmar", "止损/年", "换手/年"]
    print(r[cols].to_string(index=False))

    print()
    print("=== 参数敏感性（全期，Calmar）===")
    rows = []
    for sa in (0.0, 0.5, 1.0, 1.5):
        for tr in (0.5, 1.0, 1.5, 2.0, 3.0):
            bt = overlay(d, mode="struct1r", stop_atr=sa, trail_r=tr)
            m = metrics(bt["net"].loc["2021-09-28":"2026-10-30"])
            m.update({"stop_atr": sa, "trail_r": tr,
                      "止损/年": round(bt["n_stop"].loc["2021-09-28":].sum() / 5.0, 1)})
            rows.append(m)
    sc = pd.DataFrame(rows)
    print(sc[["stop_atr", "trail_r", "年化%", "最大回撤%", "Calmar", "止损/年"]]
          .sort_values("Calmar", ascending=False).to_string(index=False))
    print(f"Calmar: 中位 {sc['Calmar'].median():.2f}  最好 {sc['Calmar'].max():.2f}  "
          f"最差 {sc['Calmar'].min():.2f}  （基线 0.78）")

    out = ROOT / "报告归档_20261124c_突破失败反转"
    out.mkdir(exist_ok=True)
    sc.to_csv(out / "趋势腿_止损参数敏感性.csv", index=False, encoding="utf-8-sig")
    r.to_csv(out / "趋势腿_止损叠加.csv", index=False, encoding="utf-8-sig")
    for mode in ("none", "struct1r"):
        overlay(d, mode=mode).to_csv(out / f"趋势腿_每日_{mode}.csv", encoding="utf-8-sig")
    print(f"\n落盘：{out}")


if __name__ == "__main__":
    main()
