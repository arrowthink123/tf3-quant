"""cs 腿（中证1000 选股 + IM 对冲）的**前向跟踪台账**。

为什么要有它
    组合里 cs 占 10~15% 权重，但它是唯一"只在自己回测里验证过、没有独立样本外"的腿。
    本模块把每一期真实落地的信号、权重、对冲手数、已实现盈亏记成一本台账，
    12 期之后就能用"独立事件"回答：模型到底有没有 alpha（期望 IC≈+0.017，增益≈+1pp/年）。

用法
    python -m cs1000.track init --date 2026-11-18 --capital 1650000
    python -m cs1000.track update                    :: 用最新价格刷新 open 期
    python -m cs1000.track report                    :: 出表格（md）
    python -m cs1000.track init --date 2026-10-30 --backfill   :: 历史期补录

产物
    cs1000/out/track/ledger.csv        台账（一期一行）
    cs1000/out/track/<period>_pos.csv  该期持仓明细（代码/权重/股数）
    cs1000/out/track/report.md         人看的报告

口径
    多头：官方权重 w（选中集合内归一），等权买入后**不再调仓**（权重随涨跌漂移）
    空头：IM 主力，名义 = 多头名义 × β；β 用入场前 80 个交易日估计
    成本：12bp × 换手（建仓一次、平仓一次）
    IM 价格：默认用收盘价口径（db/tables/main_close.parquet），--im-caliber settle 可切回
    收益：全部按"占本金"计（本金默认 = --capital，仅用于出金额，不影响收益率）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
TR = OUT / "track"
TR.mkdir(parents=True, exist_ok=True)
DB = Path(__file__).resolve().parents[1] / "db" / "tables"
LEDGER = TR / "ledger.csv"
HORIZON = 20          # 持有 20 个交易日（与回测一致）
COST_BP = 12.0        # 单次换手成本（bp）


# ------------------------------------------------------------------ 数据
def _data(im_caliber: str = "close") -> dict:
    sys.path.insert(0, str(BASE.parent))
    from cs1000.backtest_official import load, load_official_weight  # noqa: PLC0415
    d = load()
    if im_caliber == "close":
        p = DB / "main_close.parquet"
        if p.exists():
            im = pd.read_parquet(p)
            d["im"] = im[im["prod"] == "IM"].set_index("date")["price"].sort_index()
            d["im_caliber"] = "close"
    return d


def _scores(date: str) -> pd.DataFrame:
    for sub in ("scores_off", "scores"):
        p = OUT / sub / f"{date}.parquet"
        if p.exists():
            return pd.read_parquet(p).set_index("code")
    raise FileNotFoundError(f"找不到 {date} 的打分（{OUT/'scores_off'} 或 scores）")


def _available_score_dates() -> list[str]:
    ds = set()
    for sub in ("scores_off", "scores"):
        p = OUT / sub
        if p.exists():
            ds |= {f.stem for f in p.glob("*.parquet")}
    return sorted(ds)


# ------------------------------------------------------------------ 建期
def build_position(date: str, top: float, d: dict) -> tuple[pd.Series, dict]:
    w_all = d["woff"]
    sc = _scores(date)
    sc = sc[sc.index.isin(w_all.index)]
    k = max(10, int(round(len(sc) * top)))
    sel = sc.nlargest(k, "score").index
    w = w_all.reindex(sel).dropna()
    w = w / w.sum()

    px = d["px"]
    entry = px.index[px.index > pd.Timestamp(date)]
    if len(entry) == 0:
        raise ValueError(f"{date} 之后还没有行情，无法建仓（等收盘后再登记）")
    e = entry[0]

    # β：入场前 80 日，用"选中组合的等权收益"对 IM 收益回归
    hist = px.loc[:e, w.index].tail(81).pct_change().dropna()
    im = d["im"]
    r_im = im.loc[:e].pct_change().reindex(hist.index).dropna()
    beta = 1.0
    if len(r_im) > 40:
        X = np.column_stack([np.ones(len(r_im)), r_im.to_numpy()])
        y = hist.loc[r_im.index].mul(w, axis=1).sum(axis=1).to_numpy()
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        beta = float(b[1]) if np.isfinite(b[1]) else 1.0
    return w, {"entry_date": str(e.date()), "beta": round(beta, 4), "n_stocks": int(len(w)),
               "score_date": date}


def do_init(date: str, top: float, capital: float, im_caliber: str, backfill: bool) -> None:
    d = _data(im_caliber)
    w, info = build_position(date, top, d)
    px = d["px"]
    e = pd.Timestamp(info["entry_date"])
    price = px.loc[e, w.index]
    h = hashlib.md5(pd.util.hash_pandas_object(w).values.tobytes()).hexdigest()[:10]

    # 持仓明细（金额 / 手数，A股 100 股一手）
    notional = capital * len(w) * 0 + capital          # 多头名义 = 本金（1x）
    shares = (w * notional / price).round(-2).astype("int64")
    pos = pd.DataFrame({"code": w.index, "w": w.values, "price": price.values,
                        "amount": (w * notional).values, "shares": shares.values})
    tag = f"{date}"
    pos.to_csv(TR / f"{tag}_pos.csv", index=False, encoding="utf-8-sig")

    im_px = float(d["im"].loc[:e].iloc[-1])
    lots = int(round(notional * info["beta"] / (im_px * 200)))
    row = {"period": len(pd.read_csv(LEDGER)) + 1 if LEDGER.exists() else 1,
           "score_date": date, "entry_date": info["entry_date"], "exit_date": "",
           "horizon_days": HORIZON, "n_stocks": info["n_stocks"], "top": top,
           "beta": info["beta"], "capital": capital, "long_notional": round(notional, 0),
           "im_price": im_px, "hedge_lots": lots, "w_hash": h,
           "status": "open", "days_held": 0,
           "ret_long": 0.0, "ret_hedge": 0.0, "ret_net": 0.0, "cost_pct": COST_BP / 1e4 * 100,
           "nav": 1.0, "bench_852": 0.0, "excess": 0.0, "im_caliber": im_caliber,
           "note": "历史补录" if backfill else "新开期"}
    led = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=list(row))
    led = led[led["score_date"].astype(str) != date]
    led = pd.concat([led, pd.DataFrame([row])], ignore_index=True).sort_values("score_date")
    led["period"] = range(1, len(led) + 1)
    led.to_csv(LEDGER, index=False, encoding="utf-8-sig")
    print(f"[init] 第 {row['period']} 期：打分 {date} → 建仓 {info['entry_date']}，"
          f"{info['n_stocks']} 只，β={info['beta']:.3f}，IM {lots} 手（{im_px:.0f} 点），hash={h}")
    print(f"       持仓明细 -> {TR/f'{tag}_pos.csv'}")


# ------------------------------------------------------------------ 更新
def do_update(asof: str | None, im_caliber: str) -> None:
    if not LEDGER.exists():
        print("台账还不存在，先 init"); return
    d = _data(im_caliber)
    px, im, idx = d["px"], d["im"], d["idx"]
    led = pd.read_csv(LEDGER, dtype={"exit_date": str, "score_date": str, "entry_date": str})
    for c in ("exit_date",):
        led[c] = led[c].where(led[c].notna(), "").astype(str).replace("nan", "")
    for i, r in led.iterrows():
        if r["status"] != "open":
            continue
        tag = str(r["score_date"])
        pos = TR / f"{tag}_pos.csv"
        if not pos.exists():
            print(f"[skip] {tag} 缺持仓明细"); continue
        P = pd.read_csv(pos, dtype={"code": str})
        e = pd.Timestamp(r["entry_date"])
        end = pd.Timestamp(asof) if asof else px.index[-1]
        idx_span = px.index[(px.index >= e) & (px.index <= end)][:HORIZON + 1]   # 最多持有 20 个交易日
        if len(idx_span) == 0:
            continue
        # 多头：等权买入后不调仓 → 权重随涨跌漂移
        sub = px.loc[idx_span, P["code"].tolist()].ffill()
        rel = sub / sub.iloc[0]
        val = (rel.mul(P["w"].to_numpy(), axis=1))
        long_r = val.sum(axis=1) - 1.0
        # 空头：-β×IM 收益
        im_s = im.reindex(idx_span).ffill()
        hed_r = -float(r["beta"]) * (im_s / im_s.iloc[0] - 1.0)
        net = (1 + long_r) * (1 + hed_r) - 1 - COST_BP / 1e4
        # 基准
        b = 0.0
        for col in ("close", "000852", "close_tr"):
            if col in idx.columns:
                s0 = idx[col].reindex(idx_span).ffill()
                if s0.notna().all() and len(s0) > 1:
                    b = float(s0.iloc[-1] / s0.iloc[0] - 1); break
        led.loc[i, ["days_held", "ret_long", "ret_hedge", "ret_net", "nav",
                    "bench_852", "excess"]] = [
            len(idx_span) - 1, round(float(long_r.iloc[-1]) * 100, 4),
            round(float(hed_r.iloc[-1]) * 100, 4), round(float(net.iloc[-1]) * 100, 4),
            round(float(1 + net.iloc[-1]), 6), round(b * 100, 4),
            round(float(net.iloc[-1] - b) * 100, 4)]
        if len(idx_span) - 1 >= HORIZON:
            led.loc[i, "status"] = "closed"
            led.loc[i, "exit_date"] = str(idx_span[HORIZON].date())
    led.to_csv(LEDGER, index=False, encoding="utf-8-sig")
    print(f"[update] 已刷新 {int((led['status']=='open').sum())} 个未结期")


# ------------------------------------------------------------------ 报告
def do_report() -> None:
    if not LEDGER.exists():
        print("台账还不存在"); return
    led = pd.read_csv(LEDGER, dtype={"score_date": str, "entry_date": str, "exit_date": str})
    cols = ["period", "score_date", "entry_date", "days_held", "status", "n_stocks",
            "beta", "hedge_lots", "ret_long", "ret_hedge", "ret_net", "nav"]
    lines = ["# cs 腿（中证1000 选股 + IM 对冲）前向跟踪台账", "",
             f"更新：{pd.Timestamp.now():%Y-%m-%d %H:%M}　共 {len(led)} 期"
             f"（已结 {int((led['status']=='closed').sum())} 期）", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in led.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    closed = led[led.status == "closed"]
    if len(closed):
        nav = (1 + closed.ret_net / 100).cumprod()
        lines += ["", "## 统计", "",
                  f"- 已结 {len(closed)} 期：平均净收益 **{closed.ret_net.mean():+.3f}%/期**，"
                  f"中位 {closed.ret_net.median():+.3f}%，胜率 **{(closed.ret_net>0).mean()*100:.1f}%**",
                  f"- 平均多头 {closed.ret_long.mean():+.2f}% / 平均对冲 {closed.ret_hedge.mean():+.2f}%",
                  f"- 对 000852 平均超额 {closed.excess.mean():+.3f}%/期，超额胜率 {(closed.excess>0).mean()*100:.1f}%",
                  f"- 累计净值 **{nav.iloc[-1]:.4f}**（{len(closed)} 期，约合年化 "
                  f"{(nav.iloc[-1]**(12/len(closed))-1)*100:+.2f}%）", "",
                  "> ⚠ 历史补录期的宇宙/权重用的是**当前**官方权重表 → 含未来信息（见 §11.49：约 9pp/年），"
                  "所以上面这个年化只能当**上限**看；真正可信的是**从今天往后新增的期**。"]
    lines += ["", "## 判读标准（12 期后看这三行）", "",
              "- **平均每期净收益 > 0** 且 `ret_long - ret_hedge` 与基准同向 → 选股有效",
              "- **胜率 ≥ 58%**（回测口径 55%~58%）",
              "- **对 000852 的超额累计 > 0**，且 IC 均值落在 +0.01~+0.02 区间（回测 IC=+0.017）",
              "", f"- 已结期样本：{len(closed)}；"
              f"平均净收益 {closed.ret_net.mean():.3f}%" if len(closed) else "- 还没有已结期（正常，需要 20 个交易日）",
              "", "---", "口径：多头=官方权重选前 top 比例、等权买入后不调仓；"
              "空头=IM 主力 β 中性；成本 12bp/次；收益按占本金计。"]
    (TR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[3:8]))
    print(f"\n-> {TR/'report.md'}   {LEDGER}")


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="cs 腿前向跟踪台账")
    ap.add_argument("cmd", choices=["init", "update", "report", "dates", "auto"])
    ap.add_argument("--date", default=None, help="打分日（init 用）")
    ap.add_argument("--asof", default=None)
    ap.add_argument("--top", type=float, default=0.35)
    ap.add_argument("--capital", type=float, default=1_650_000)
    ap.add_argument("--im-caliber", default="close", choices=["close", "settle"])
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args()

    if a.cmd == "dates":
        for d0 in _available_score_dates():
            print(d0)
    elif a.cmd == "init":
        if not a.date:
            print("--date 必填"); return
        do_init(a.date, a.top, a.capital, a.im_caliber, a.backfill)
    elif a.cmd == "update":
        do_update(a.asof, a.im_caliber)
    elif a.cmd == "report":
        do_report()
    elif a.cmd == "auto":
        led = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame()
        for d0 in _available_score_dates():
            if len(led) and str(d0) in set(led["score_date"].astype(str)):
                continue
            try:
                do_init(d0, a.top, a.capital, a.im_caliber, backfill=True)
            except Exception as e:                     # noqa: BLE001
                print(f"[skip] {d0}: {e}")
        do_update(a.asof, a.im_caliber)
        do_report()


if __name__ == "__main__":
    main()
