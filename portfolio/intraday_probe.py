"""日内 t+0 探针：用现有 15 分钟数据，测三条最朴素的日内规则（2026-12-05）。

为什么用 15 分钟而不是 1 分钟
    `db/tables/minute_1m.parquet`（22 万根）和 `web_minute_1m.parquet`（13 万根）只覆盖 2026-11 的几天，
    不够做任何统计；15 分钟有 **2026-01~2026-11 的 19 万根 / 78 个产品**，够做「有没有边际」的判断。

三条规则（都只做日内，收盘前强平，不留隔夜）
    R1 开盘区间突破（ORB）：09:00-09:30 的高低点为区间，之后首次突破方向进场，
       止损=区间另一端，14:45 平；只做多/只做空/双向各测一次
    R2 上午动量：09:00~11:30 的收益方向，持有到 14:45
    R3 下午反转：09:00~13:30 的收益方向**反向**，持有到 14:45

成本与口径
    单边 1 tick 滑点 + 1bp 手续费（按成交额），双边合计约 2~3bp；每个产品-日只做 1 笔
产出
    portfolio/out/intraday_probe.json / .csv
用法
    python -X utf8 -m portfolio.intraday_probe
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = BASE / "portfolio" / "out"
ANN = 252
COST = 0.0003          # 双边合计 3bp（1bp 手续费 + 2bp 滑点）


def say(*a):
    print(*a, flush=True)


def load_bars() -> pd.DataFrame:
    frames = []
    for f, key in (("db/tables/web_minute_15m.parquet", "symbol"),
                   ("db/tables/futures_15m.parquet", "contract")):
        p = BASE / f
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        d = d.rename(columns={key: "sym"})[["datetime", "sym", "open", "high", "low", "close", "volume"]]
        d["src"] = Path(f).stem
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["date"] = d["datetime"].dt.normalize()
    d["hm"] = d["datetime"].dt.hour * 60 + d["datetime"].dt.minute
    # 主力合约代理：每个 (sym,date) 取当日成交量最大的合约
    vol = d.groupby(["sym", "date"])["volume"].sum().rename("v")
    d = d.merge(vol, on=["sym", "date"], how="left")
    return d


def pick_main(d: pd.DataFrame) -> pd.DataFrame:
    """把合约映射到「品种」（Y2701 -> Y），每个 (品种,日) 取当日成交量最大的**合约的全部 bar**。"""
    d = d.copy()
    d["prod"] = d["sym"].str.extract(r"^([A-Za-z]+)")[0].str.upper()
    vc = d.groupby(["prod", "date", "sym"])["volume"].sum().rename("vsum").reset_index()
    best = vc.sort_values("vsum").groupby(["prod", "date"]).tail(1)
    out = d.merge(best[["prod", "date", "sym"]], on=["prod", "date", "sym"], how="inner")
    return out.set_index(["prod", "date"]).sort_index()


def rule_orbs(m: pd.DataFrame, day_only=True) -> pd.DataFrame:
    bars = m.reset_index()
    rows = []
    for (prod, date), g in bars.groupby(["prod", "date"]):
        g = g[(g["hm"] >= 9 * 60) & (g["hm"] <= 15 * 60)].sort_values("hm")
        if len(g) < 8:
            continue
        first = g[g["hm"] <= 9 * 60 + 30]
        if len(first) < 1:
            continue
        hi, lo = float(first["high"].max()), float(first["low"].min())
        later = g[g["hm"] > 9 * 60 + 30]
        if len(later) < 4 or hi <= lo:
            continue
        entry, side, t_in = np.nan, 0, None
        for _, b in later.iterrows():
            if b["high"] > hi:
                entry, side, t_in = hi, +1, b
                break
            if b["low"] < lo:
                entry, side, t_in = lo, -1, b
                break
        if side == 0:
            rows.append(dict(prod=prod, date=date, side=0, ret=0.0, triggered=0))
            continue
        stop = lo if side > 0 else hi
        exit_px = float(g.iloc[-1]["close"])
        tie = int(t_in["hm"])
        for _, b in later[later["hm"] >= tie].iterrows():
            if (side > 0 and b["low"] <= stop) or (side < 0 and b["high"] >= stop):
                exit_px = stop
                break
        ret = side * (exit_px / entry - 1) - COST
        rows.append(dict(prod=prod, date=date, side=side, ret=ret, triggered=1))
    return pd.DataFrame(rows)


def rule_momentum(m: pd.DataFrame, cut=11 * 60 + 30, fade=False) -> pd.DataFrame:
    bars = m.reset_index()
    rows = []
    for (prod, date), g in bars.groupby(["prod", "date"]):
        g = g[(g["hm"] >= 9 * 60) & (g["hm"] <= 15 * 60)].sort_values("hm")
        if len(g) < 8:
            continue
        p0 = float(g.iloc[0]["open"])
        mid = g[g["hm"] <= cut]
        if len(mid) < 2:
            continue
        p1 = float(mid.iloc[-1]["close"])
        p2 = float(g.iloc[-1]["close"])
        if p0 <= 0 or p1 <= 0:
            continue
        side = np.sign(p1 / p0 - 1)
        if fade:
            side = -side
        rows.append(dict(prod=prod, date=date, side=side, ret=side * (p2 / p1 - 1) - COST,
                         triggered=int(side != 0)))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, nm: str) -> dict:
    t = df[df["triggered"] == 1]
    if len(t) < 30:
        return dict(name=nm, n=len(t), note="样本不足")
    r = t["ret"]
    # 按日聚合（等权所有触发品种）→ 日频净值
    daily = t.groupby("date")["ret"].mean()
    eq = (1 + daily).cumprod()
    yrs = len(daily) / ANN
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    mdd = float((eq / eq.cummax() - 1).min())
    return dict(name=nm, n=int(len(t)), days=int(daily.size),
                win=round(float((r > 0).mean() * 100), 1),
                avg_bp=round(float(r.mean()) * 1e4, 2),
                t=round(float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))), 2),
                daily_sharpe=round(float(daily.mean() / daily.std(ddof=1) * np.sqrt(ANN)), 2),
                cagr=round(cagr * 100, 2) if np.isfinite(cagr) else None,
                mdd=round(mdd * 100, 2),
                calmar=round(cagr * 100 / abs(mdd * 100), 2) if mdd < 0 and np.isfinite(cagr) else None)


def main() -> None:
    d = load_bars()
    say(f"[data] 15m 原始 {len(d):,} 根 / 品种 {d['sym'].str.extract(r'^([A-Za-z]+)')[0].nunique()}")
    m = pick_main(d)
    say(f"[data] 主力代理 {len(m):,} 个 (品种×日)，覆盖 {m.reset_index()['date'].nunique()} 天")

    res = {}
    orb = rule_orbs(m)
    res["R1 开盘区间突破（双向）"] = summarize(orb, "R1 ORB 双向")
    orb_long = orb.copy(); orb_long.loc[orb_long.side < 0, ["ret", "triggered"]] = [0.0, 0]
    res["R1b ORB 只做多"] = summarize(orb_long, "R1b ORB 只做多")
    orb_short = orb.copy(); orb_short.loc[orb_short.side > 0, ["ret", "triggered"]] = [0.0, 0]
    res["R1c ORB 只做空"] = summarize(orb_short, "R1c ORB 只做空")
    res["R2 上午动量（09:00→11:30 → 收盘）"] = summarize(rule_momentum(m), "R2 上午动量")
    res["R3 下午反转（09:00→13:30 反向 → 收盘）"] = summarize(rule_momentum(m, cut=13 * 60 + 30, fade=True), "R3 下午反转")

    # 分品种看 ORB
    orb_t = orb[orb["triggered"] == 1]
    byp = (orb_t.groupby("prod")["ret"].agg(["count", "mean"]).assign(
        mean_bp=lambda x: x["mean"] * 1e4).sort_values("mean_bp", ascending=False))
    byp.to_csv(OUT / "intraday_byprod.csv", encoding="utf-8-sig")

    for k, v in res.items():
        say(f"  {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "name"))
    pd.DataFrame(res).T.to_csv(OUT / "intraday_probe.csv", encoding="utf-8-sig")
    (OUT / "intraday_probe.json").write_text(
        json.dumps(dict(results=res, top_products=byp.head(10).reset_index().to_dict("records")),
                   ensure_ascii=False, indent=1), "utf-8")
    say("\nORB 分品种（前 8 / 后 5，单位 bp）：")
    say(byp.head(8).round(2).to_string())
    say(byp.tail(5).round(2).to_string())
    say(f"-> {OUT/'intraday_probe.json'}")


if __name__ == "__main__":
    main()
