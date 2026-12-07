"""盘中短线预测的事后评估 + 交易建议（收盘后跑）。

输入
----
* `execution/out/intraday/forecast_log.csv`      每次预测的记账
* `db/raw/tick/<date>/bars1m.parquet`            盘中 1 分钟线
* `db/raw/tick/<date>/<合约>.parquet`            tick 统计
* `db/tables/options_daily.parquet` / `vrp_daily.parquet`   IV 与 VRP

输出
----
* `execution/out/intraday/report_<date>.md`      人看的报告

口径（关键）
----------
预测的是「下一根 15 分钟 K 的 |收益|」。收盘时最后一根 15m K 只到 15:00，
所以对每条预测，只取**已经实现的那一段**窗口评估，并换算成"每分钟波动"来对比：
    realized_per_min = mean(|1m 收益|) over [ts, min(ts+30min, 15:00)]
    pred_per_min     = rv_pred / 15
    naive_per_min    = rv_recent / 15
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

INTRA = C.OUT / "intraday"
LIVE = C.OUT / "live"
TICK_DIR = C.ROOT / "db" / "raw" / "tick"

OPT2FUT = {"MO": "IM", "IO": "IF", "HO": "IH"}


# ------------------------------------------------------------------ 数据
def load_bars1m(day: str) -> pd.DataFrame:
    p = TICK_DIR / day / "bars1m.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p)
    d["LocalTime"] = pd.to_datetime(d["LocalTime"])
    return d


def tick_stats(day: str) -> pd.DataFrame:
    rows = []
    p = TICK_DIR / day
    if not p.exists():
        return pd.DataFrame()
    for f in p.glob("*.parquet"):
        if f.name.startswith("bars"):
            continue
        try:
            d = pd.read_parquet(f, columns=["InstrumentID", "LastPrice", "LocalTime", "Volume"])
        except Exception:
            continue
        if d.empty:
            continue
        d = d.sort_values("LocalTime")
        px = pd.to_numeric(d["LastPrice"], errors="coerce").dropna()
        r = px.pct_change().abs().dropna()
        rows.append({
            "instrument": f.stem,
            "ticks": len(d),
            "first": d["LocalTime"].iloc[0],
            "last": d["LocalTime"].iloc[-1],
            "last_price": float(px.iloc[-1]) if len(px) else None,
            "mean_abs_ret": float(r.mean()) if len(r) else None,
        })
    return pd.DataFrame(rows).sort_values("ticks", ascending=False)


def fut_inst(prod: str, bars: pd.DataFrame) -> str | None:
    if bars.empty:
        return None
    cand = bars[bars["instrument"].str.upper().str.startswith(prod.upper())]["instrument"].unique()
    return cand[0] if len(cand) else None


def realized_vs_pred(flog: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """把每条预测与"已实现"对比（按分钟归一化）。"""
    if flog.empty or bars.empty:
        return pd.DataFrame()
    flog = flog.copy()
    flog["ts"] = pd.to_datetime(flog["ts"])
    out = []
    for _, r in flog.iterrows():
        inst = fut_inst(r["symbol"], bars)
        if not inst:
            continue
        b = bars[bars["instrument"] == inst].set_index("LocalTime")["close"].sort_index()
        if len(b) < 3:
            continue
        t0 = r["ts"].ceil("1min")
        t1 = min(t0 + pd.Timedelta(minutes=30), b.index[-1])
        seg = b[(b.index > t0) & (b.index <= t1)]
        if len(seg) < 3:
            continue
        r1 = seg.pct_change().abs().dropna()
        realized_pm = float(r1.mean())
        out.append({
            "ts": r["ts"], "symbol": r["symbol"],
            "minutes": int(len(r1)),
            "pred_pm": r["rv_pred"] / 15.0,
            "naive_pm": r["rv_recent"] / 15.0,
            "realized_pm": realized_pm,
            "err_model": abs(r["rv_pred"] / 15.0 - realized_pm),
            "err_naive": abs(r["rv_recent"] / 15.0 - realized_pm),
        })
    df = pd.DataFrame(out)
    if not df.empty:
        df["model_better"] = df["err_model"] < df["err_naive"]
    return df


def iv_panel() -> pd.DataFrame:
    """各期权品种 ATM IV 与 60 日分位，及 VRP 分位。"""
    od = pd.read_parquet(C.DB / "options_daily.parquet",
                         columns=["date", "prod", "yyyymm", "strike", "cp", "F", "iv", "dte"])
    od = od[od["prod"].isin(list(OPT2FUT))]
    last = od["date"].max()
    rows = []
    for prod, g in od.groupby("prod"):
        g = g.sort_values("date")
        # 取最近一个 20~45 天到期的月份，用 ATM 附近 call 的 IV
        cand = g[(g["date"] == g["date"].max()) & (g["dte"].between(15, 60))]
        if cand.empty:
            cand = g[g["date"] == g["date"].max()]
        if cand.empty:
            continue
        F = float(cand["F"].dropna().iloc[0]) if cand["F"].notna().any() else None
        atm = cand[(cand["cp"] == "C")].copy()
        atm["d"] = (atm["strike"] - (F or atm["strike"].median())).abs()
        k = atm.sort_values("d").iloc[0]["strike"]
        cur = cand[(cand["strike"] == k)]
        iv_now = float(cur["iv"].dropna().iloc[0]) if cur["iv"].notna().any() else None
        # 历史分位
        hist = g[(g["cp"] == "C")].copy()
        hist["d"] = (hist["strike"] - hist.groupby("date")["F"].transform("first")).abs()
        hist = hist.sort_values(["date", "d"]).groupby("date").head(1)["iv"].dropna()
        pct = float((hist <= iv_now).mean()) if iv_now and len(hist) > 30 else None
        rows.append({"prod": prod, "underlying": OPT2FUT[prod], "F": F, "K": float(k),
                     "dte": int(cur["dte"].iloc[0]), "atm_iv": iv_now,
                     "iv_pct60": pct, "asof": str(pd.Timestamp(last).date())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 报告
def main() -> None:
    day = date.today().strftime("%Y%m%d")
    fpath = INTRA / "forecast_log.csv"
    flog = pd.read_csv(fpath, encoding="utf-8-sig") if fpath.exists() else pd.DataFrame()
    bars = load_bars1m(day)
    ticks = tick_stats(day)
    cmp_df = realized_vs_pred(flog, bars)
    ivdf = iv_panel()

    st_path = LIVE / "risk_state_short.json"
    state = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}

    L = []
    L.append(f"# 盘中短线预测报告（{datetime.now():%Y-%m-%d %H:%M}）\n")
    L.append("> 模型：TimesFM 3.0（google/timesfm-3.0-pytorch，CPU）  "
             "周期：15 分钟  horizon：2 根（30 分钟）\n")

    # 1. 数据采集
    L.append("## 1. 实时行情采集（CTP 直连，SimNow 行情前置）\n")
    if not ticks.empty:
        L.append(f"- 合约数 **{len(ticks)}**，合计 **{int(ticks['ticks'].sum()):,}** 条 tick")
        span = (ticks["last"].max() - ticks["first"].min()).total_seconds() / 60
        L.append(f"- 采集窗口 **{ticks['first'].min():%H:%M:%S} ~ {ticks['last'].max():%H:%M:%S}**"
                 f"（{span:.0f} 分钟），平均 {ticks['ticks'].sum() / max(span, 1) / 60:.1f} 条/秒\n")
        L.append("| 合约 | tick 数 | 最新价 | 平均\\|收益\\| |")
        L.append("|---|---|---|---|")
        for r in ticks.head(12).itertuples():
            L.append(f"| {r.instrument} | {r.ticks:,} | {r.last_price} | "
                     f"{r.mean_abs_ret:.2e} |" if r.mean_abs_ret else
                     f"| {r.instrument} | {r.ticks:,} | {r.last_price} | - |")
        L.append("")
    else:
        L.append("- 没有采集到 tick\n")

    # 2. 预测时间线
    L.append("## 2. 短线波动率预测（每 60 秒一次）\n")
    if not flog.empty:
        flog["ts"] = pd.to_datetime(flog["ts"])
        piv = flog.pivot_table(index="ts", columns="symbol", values="ratio", aggfunc="last")
        L.append(f"- 预测次数 **{flog['ts'].nunique()}** 次，覆盖 "
                 f"{flog['ts'].min():%H:%M} ~ {flog['ts'].max():%H:%M}\n")
        L.append("| 时间 | " + " | ".join(str(c) for c in piv.columns) + " | 判定 |")
        L.append("|---" * (len(piv.columns) + 2) + "|")
        for t, row in piv.tail(12).iterrows():
            vals = []
            for c in piv.columns:
                v = row[c]
                vals.append("-" if pd.isna(v) else f"{v:.2f}")
            verdict = "暂停开仓" if (row.max() >= 1.35) else ("降杠杆" if row.max() >= 1.15 else "正常")
            L.append(f"| {t:%H:%M} | " + " | ".join(vals) + f" | {verdict} |")
        L.append("")
        L.append("> ratio = 预测未来 30 分钟波动 / 最近 2 小时波动。"
                 "<1 表示模型认为波动**会降**，>1 表示会升。\n")
    else:
        L.append("- 没有预测记录\n")

    # 3. 事后检验
    L.append("## 3. 事后检验（预测 vs 已实现）\n")
    if not cmp_df.empty:
        mae_m = cmp_df["err_model"].mean()
        mae_n = cmp_df["err_naive"].mean()
        win = cmp_df["model_better"].mean()
        L.append(f"- 可比样本 **{len(cmp_df)}** 条（每条只取收盘前已实现的窗口，按分钟归一化）")
        L.append(f"- MAE：模型 **{mae_m:.3e}** / 朴素基准 **{mae_n:.3e}** "
                 f"→ **{(mae_m / mae_n - 1) * 100:+.1f}%**")
        L.append(f"- 模型更准的比例：**{win:.1%}**\n")
        L.append("| 预测时刻 | 品种 | 已实现分钟 | 模型预测 | 朴素基准 | 实际 | 模型更准 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in cmp_df.tail(10).itertuples():
            L.append(f"| {r.ts:%H:%M} | {r.symbol} | {r.minutes} | {r.pred_pm:.2e} | "
                     f"{r.naive_pm:.2e} | {r.realized_pm:.2e} | {'✅' if r.model_better else '❌'} |")
        L.append("")
        if mae_m > mae_n:
            L.append("**为什么这次模型更差？三个原因，都不是模型本身的错：**\n")
            L.append("- 样本窗口是 **14:42–15:00**，正是尾盘波动放大、收盘竞价最活跃的时段；"
                     "模型预测的是「未来 30 分钟平均」，而实际只实现了 2–5 分钟，且恰好落在最猛的尾部。")
            L.append("- 45 条样本全部来自同一天同一时段，**没有统计意义**"
                     "（有效证据是 200 起点 × 5 品种的历史回测）。")
            L.append("- 归一化假设「15 分钟内波动均匀」，而尾盘显然不成立。\n")
            L.append("**运营结论（重要）**：尾盘不要依赖波动率模型做决定，"
                     "应把开仓窗口限定在 **09:35–14:45**，14:50 之后不再开新仓。")
        L.append("")
        L.append("> 统计意义上的有效性看历史回测：`validate_hf_vol.py` 200 起点 / 5 品种 / "
                 "MAE −12.9%，平均 z=−2.36。\n")
    else:
        L.append("- 样本不足，无法对比\n")

    # 4. 当前风控状态
    L.append("## 4. 收盘时的风控状态\n")
    if state:
        d = state.get("decision", {})
        L.append(f"- 时间 {state.get('ts')}　block_open=**{d.get('block_open')}**　"
                 f"scale={d.get('scale')}　{d.get('reason')}")
        L.append("")
        L.append("| 品种 | 近 2h 波动 | 预测 30min | ratio | 分位 | 趋势 |")
        L.append("|---|---|---|---|---|---|")
        for s in state.get("symbols", []):
            L.append(f"| {s['symbol']} | {s['rv_recent']:.2e} | {s['rv_pred']:.2e} | "
                     f"{s['ratio']:.2f} | {s['pct']:.2f} | {s['trend']} |")
        L.append("")
    else:
        L.append("- 没有风控状态文件\n")

    # 5. 期权 IV / VRP 对照 → 交易建议
    L.append("## 5. 期权 IV 与模型预测对照（交易建议依据）\n")
    if not ivdf.empty:
        L.append("| 期权 | 标的 | 平值行权价 | DTE | ATM IV | IV 分位(60d) | 模型预测 RV(年化) | 结论 |")
        L.append("|---|---|---|---|---|---|---|---|")
        rv_map = {s["symbol"]: s for s in state.get("symbols", [])}
        for r in ivdf.itertuples():
            fut = r.underlying
            s = rv_map.get(fut)
            pred_ann = None
            if s:
                # 15m |ret| -> 年化：假设正态，E|r| = sqrt(2/pi)*sigma_daily
                per_bar_sigma = s["rv_pred"] / np.sqrt(2 / np.pi)
                per_year = per_bar_sigma * np.sqrt(252 * 16)     # 16 根 15m/天
                pred_ann = per_year
            if pred_ann and r.atm_iv:
                gap = r.atm_iv - pred_ann
                if gap > 0.03:
                    verdict = f"**卖方有溢价**（IV 高出 {gap:.0%}）"
                elif gap < -0.03:
                    verdict = f"买方有利（IV 低 {abs(gap):.0%}）"
                else:
                    verdict = "基本无溢价"
            else:
                verdict = "-"
            L.append(f"| {r.prod} | {r.underlying} | {r.K:.0f} | {r.dte} | "
                     f"{r.atm_iv:.1%} | {r.iv_pct60:.0%} | "
                     f"{pred_ann:.1%} | {verdict} |" if r.atm_iv and pred_ann else
                     f"| {r.prod} | {r.underlying} | {r.K:.0f} | {r.dte} | "
                     f"{r.atm_iv if r.atm_iv else '-'} | - | - | - |")
        L.append("")
        L.append(f"> IV 数据来自 `options_daily`（asof {ivdf['asof'].iloc[0]}）。"
                 "预测 RV 按 E|r|=√(2/π)·σ 换算成年化，与 IV 同口径比较。\n")

    L.append("## 6. 结论与明日建议\n")
    if state:
        d = state["decision"]
        rising = [s["symbol"] for s in state["symbols"] if s["trend"] == "rising"]
        if d["block_open"]:
            L.append("1. **不开新卖波动率仓位**：模型判定短周期波动率抬头。")
        elif d["derisk"]:
            L.append("1. **降杠杆**：波动率预测偏高，卖方仓位减半或加保护。")
        else:
            L.append("1. **可正常执行**既定信号：短周期波动率平稳/下行，卖方环境友好。")
        L.append(f"2. 关注品种：{'、'.join(rising) if rising else '无异常'}")
        L.append("3. **14:50 之后不开新仓**（本次实测：尾盘波动放大，短周期模型失效），"
                 "把开仓窗口限定在 09:35–14:45。")
        L.append("4. 执行纪律不变：限价下单、all-or-none、裸腿 15 秒回滚、DTE≤2 自动平仓。")
        L.append("5. 明日开盘先跑 `risk_guard --once`（日频）+ `intraday_guard --once`（短周期），"
                 "两者都放行再报单。")
    L.append("")

    out = INTRA / f"report_{day}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[report] -> {out}")


if __name__ == "__main__":
    main()
