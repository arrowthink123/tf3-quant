"""短线波动率门控 + 交易建议（TimesFM 3.0，15 分钟周期）。

为什么用 15 分钟而不是 1 分钟
---------------------------
TimesFM 需要 256 根以上的 context：
  * 1 分钟 × 256 = 4.3 小时  -> 只有当天数据，样本永远不够（今天实测只有 7 根）
  * 15 分钟 × 256 = 64 小时 ≈ 6 个交易日  -> `futures_15m` 表就有
所以短线口径取 15 分钟：预测未来 1~2 根（15~30 分钟）的波动率。
实测该口径有效：池化 MAE −12.9%，平均 z = −2.36，5/5 品种胜出（`validate_hf_vol.py`）。

数据
----
* 历史：`db/tables/futures_15m.parquet`（新浪，2019 起，日更）
* 当下：`db/raw/tick/<date>/bars1m.parquet`（ctp_md 采集器，盘中每 60 秒落盘）
  用最新 tick 价把「当前这根 15 分钟」补进去，避免用滞后 15 分钟的数据做决策

输出
----
* `execution/out/live/risk_state_short.json`  给 Tf3LegExecutor / 人工看
* `execution/out/intraday/forecast_log.csv`    每次预测记账，收盘后用于评估

用法
----
    .venv\\Scripts\\python.exe -m execution.intraday_guard --once
    .venv\\Scripts\\python.exe -m execution.intraday_guard --loop --interval 60
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

os.environ.setdefault("HF_HOME", str(C.ROOT / "hf_cache"))

LIVE = C.OUT / "live"
INTRA = C.OUT / "intraday"
LIVE.mkdir(parents=True, exist_ok=True)
INTRA.mkdir(parents=True, exist_ok=True)
STATE = LIVE / "risk_state_short.json"
LOG = INTRA / "forecast_log.csv"

CTX = 512            # 15m × 512 ≈ 13 个交易日
HORIZON = 2          # 预测未来 2 根 15m（30 分钟）
RECENT = 8           # 当前基准窗口（8 根 = 2 小时）
TICK_DIR = C.ROOT / "db" / "raw" / "tick"

DEFAULT_PRODS = ["IF", "IH", "IM"]


# ------------------------------------------------------------------ 数据
def load_15m(prods: list[str]) -> dict[str, pd.Series]:
    df = pd.read_parquet(
        C.DB / "futures_15m.parquet",
        columns=["datetime", "prod", "contract", "close", "volume"],
        filters=[("prod", "in", prods)],
    )
    if df.empty:
        raise SystemExit(f"futures_15m 里没有 {prods}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    out: dict[str, pd.Series] = {}
    for prod, g in df.groupby("prod"):
        c = g.groupby("contract")["volume"].sum().idxmax()
        s = g[g["contract"] == c].sort_values("datetime")
        px = pd.to_numeric(s["close"], errors="coerce").where(lambda x: x > 0).dropna()
        out[str(prod)] = pd.Series(px.to_numpy(), index=s["datetime"].iloc[px.index.map(
            lambda i: list(s.index).index(i))] if False else px.index.map(lambda i: s.loc[i, "datetime"]))
    return out


def current_tick_price(inst_candidates: dict[str, list[str]]) -> dict[str, float]:
    """从今天采集的 tick 里取每个品种最新价（用于补当前 15 分钟）。"""
    day = TICK_DIR / date.today().strftime("%Y%m%d")
    out: dict[str, float] = {}
    if not day.exists():
        return out
    for prod, files in inst_candidates.items():
        best, best_t = None, None
        for f in files:
            p = day / f"{f}.parquet"
            if not p.exists():
                continue
            try:
                d = pd.read_parquet(p, columns=["LastPrice", "LocalTime"])
                d = d.dropna().sort_values("LocalTime")
                if d.empty:
                    continue
                t = pd.to_datetime(d["LocalTime"].iloc[-1])
                if best_t is None or t > best_t:
                    best_t, best = t, float(d["LastPrice"].iloc[-1])
            except Exception:
                continue
        if best is not None:
            out[prod] = best
    return out


def main_contracts(prods: list[str]) -> dict[str, list[str]]:
    """每个品种今天的主力合约代码（用于找 tick 文件）。"""
    df = pd.read_parquet(
        C.DB / "futures_15m.parquet",
        columns=["datetime", "prod", "contract", "volume"],
        filters=[("prod", "in", prods)],
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    out: dict[str, list[str]] = {}
    for prod, g in df.groupby("prod"):
        last = g["datetime"].max()
        recent = g[g["datetime"] >= last - pd.Timedelta(days=5)]
        top = recent.groupby("contract")["volume"].sum().sort_values(ascending=False).head(3)
        out[str(prod)] = list(top.index)
    return out


# ------------------------------------------------------------------ 预测
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        t0 = time.time()
        _MODEL = TimesFM3Evaluator(ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch",
            per_core_batch_size=16, device="cpu", cache_dir=str(C.ROOT / "hf_cache")))
        print(f"[short] 模型加载 {time.time() - t0:.1f}s", flush=True)
    return _MODEL


def forecast(model, ctx: np.ndarray, horizon: int) -> np.ndarray:
    out = model.predict(ctx[None, :].astype(np.float32), horizon=horizon)
    f = np.asarray(getattr(out, "forecast", out), dtype=np.float64).squeeze()
    f = np.atleast_1d(f)
    return f[:horizon]


def assess(name: str, rv: pd.Series, pred: np.ndarray, cfg: dict) -> dict:
    recent = float(rv.iloc[-RECENT:].mean())
    pred_mean = float(np.mean(pred))
    ratio = pred_mean / recent if recent > 0 else 1.0
    hist = rv.iloc[-252:]
    pct = float((hist <= pred_mean).mean()) if len(hist) > 20 else 0.5

    block = ratio >= cfg["block_ratio"] or pct >= cfg["block_pct"]
    derisk = (not block) and (ratio >= cfg["derisk_ratio"] or pct >= cfg["derisk_pct"])
    return {
        "symbol": name,
        "last_bar": str(rv.index[-1]),
        "rv_recent": round(recent, 8),
        "rv_pred": round(pred_mean, 8),
        "ratio": round(ratio, 3),
        "pct": round(pct, 3),
        "trend": "rising" if ratio > 1.1 else ("falling" if ratio < 0.9 else "flat"),
        "block": bool(block),
        "derisk": bool(derisk),
    }


def build(prods: list[str], cfg: dict) -> dict:
    hist = load_15m(prods)
    tickpx = current_tick_price(main_contracts(prods))
    model = get_model()

    details = []
    for name, px in hist.items():
        if len(px) < 100:
            continue
        rv = px.pct_change().abs().dropna()
        # 用最新 tick 价把"当前这根"补进去（15m 表最多滞后 15 分钟）
        now_px = tickpx.get(name)
        if now_px and len(px) >= 1:
            rv_now = abs(now_px / float(px.iloc[-1]) - 1.0)
            stamp = pd.Timestamp(datetime.now().replace(second=0, microsecond=0))
            if stamp > rv.index[-1]:
                rv = pd.concat([rv, pd.Series([rv_now], index=[stamp])])
        ctx = rv.iloc[-CTX:].to_numpy(np.float64)
        if len(ctx) < CTX:
            ctx = np.pad(ctx, (CTX - len(ctx), 0), mode="edge")
        pred = forecast(model, ctx, HORIZON)
        details.append(assess(name, rv, pred, cfg))

    if not details:
        raise SystemExit("没有可预测的品种")

    block = any(d["block"] for d in details)
    derisk = any(d["derisk"] for d in details)
    driver = max(details, key=lambda d: d["ratio"])
    win_ok, win_why = in_open_window()
    return {
        "schema": "tf3.risk.short.v1",
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": "google/timesfm-3.0-pytorch",
        "freq": "15m",
        "horizon_bars": HORIZON,
        "horizon_min": HORIZON * 15,
        "cfg": cfg,
        "decision": {
            "block_open": bool(block or not win_ok),
            "derisk": bool(derisk),
            "scale": 0.5 if (block or not win_ok) else (0.7 if derisk else 1.0),
            "driver": driver["symbol"] if not block else driver["symbol"],
            "open_window_ok": bool(win_ok),
            "reason": ("不在开仓窗口（09:35-14:45），不开新仓" if not win_ok else
                       ("短周期波动率抬头(暂停开新仓)" if block
                        else ("短周期波动率偏高(降杠杆)" if derisk else "短周期波动率平稳"))),
        },
        "symbols": details,
    }


def in_open_window(now=None, start: str = "09:35", end: str = "14:45") -> tuple[bool, str]:
    """开仓窗口（2026-11-17 尾盘实测结论）：09:35 前不开、14:45 后不开新仓。

    依据：14:42–15:00 的 45 条样本里模型 MAE 比朴素基准差 +28.4%（收盘竞价波动放大），
    归一化「15 分钟均匀分布」在尾盘不成立。
    """
    now = now or datetime.now().time()
    h1, m1 = [int(x) for x in start.split(":")]
    h2, m2 = [int(x) for x in end.split(":")]
    t1 = now.hour * 60 + now.minute
    if t1 < h1 * 60 + m1:
        return False, "before"
    if t1 > h2 * 60 + m2:
        return False, "after"
    return True, ""


def advice(state: dict) -> list[str]:
    """把模型输出翻译成可执行建议（不是投资建议，是模型结论的转述）。"""
    d = state["decision"]
    out = []
    rising = [s["symbol"] for s in state["symbols"] if s["trend"] == "rising"]
    falling = [s["symbol"] for s in state["symbols"] if s["trend"] == "falling"]
    out.append(f"未来 {state['horizon_min']} 分钟波动率预测："
               f"{'上行' if rising else ('下行' if falling else '走平')}"
               f"（{d['driver']} 最极端，ratio={max(s['ratio'] for s in state['symbols']):.2f}）")
    if d["block_open"]:
        out.append("建议：**暂停开新仓**（尤其别加卖波动率的新单）；已有卖方仓位考虑买近月虚值保护。")
    elif d["derisk"]:
        out.append("建议：**降杠杆/减半开仓**；卖方仓位可保留但对冲 gamma。")
    else:
        out.append("建议：**可正常执行**既定信号；卖方在低波动环境有利，但仍需限价+拆单。")
    for s in state["symbols"]:
        if abs(s["ratio"] - 1) > 0.2:
            out.append(f"  · {s['symbol']}: 预测 {s['rv_pred']:.2e} vs 近 {s['rv_recent']:.2e}"
                       f"（{s['ratio']:.2f}×，分位 {s['pct']:.2f}）")
    return out


def log_row(state: dict) -> None:
    rows = []
    for s in state["symbols"]:
        rows.append({"ts": state["ts"], **s})
    df = pd.DataFrame(rows)
    if LOG.exists():
        df.to_csv(LOG, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        df.to_csv(LOG, index=False, encoding="utf-8-sig")


def write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="短线波动率门控（TimesFM 15m）")
    ap.add_argument("--prods", default=",".join(DEFAULT_PRODS))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--block-ratio", type=float, default=1.35)
    ap.add_argument("--derisk-ratio", type=float, default=1.15)
    ap.add_argument("--block-pct", type=float, default=0.90)
    ap.add_argument("--derisk-pct", type=float, default=0.75)
    args = ap.parse_args()

    prods = [p.strip().upper() for p in args.prods.split(",") if p.strip()]
    cfg = {"block_ratio": args.block_ratio, "derisk_ratio": args.derisk_ratio,
           "block_pct": args.block_pct, "derisk_pct": args.derisk_pct}

    while True:
        try:
            st = build(prods, cfg)
            st["advice"] = advice(st)
            write_atomic(STATE, st)
            log_row(st)
            d = st["decision"]
            print(f"[{datetime.now():%H:%M:%S}] block={d['block_open']} scale={d['scale']} "
                  f"{d['reason']}", flush=True)
            for s in st["symbols"]:
                print(f"     {s['symbol']:<4} ratio={s['ratio']:<5.2f} pct={s['pct']:<5.2f} "
                      f"{s['trend']:<7} rv_recent={s['rv_recent']:.2e} pred={s['rv_pred']:.2e}",
                      flush=True)
            for a in st["advice"]:
                print(f"  -> {a}", flush=True)
        except Exception as e:
            import traceback
            print(f"[short] 失败 {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
        if not args.loop:
            return
        time.sleep(max(20, args.interval))


if __name__ == "__main__":
    main()
