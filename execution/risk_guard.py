"""TimesFM 3.0 波动率守护：给出「能不能开新仓 / 要不要降杠杆」的实时风控信号。

为什么是波动率而不是价格
------------------------
本项目第一阶段结论（`工作进度.md` §6）：
  * 价格预测打不过随机游走（IF 95 起点 z≈0；8 个商品池化 z=−3.1，加协变量更差）
  * 波动率预测显著优于基准 16~21%（z≈+3）
所以模型只用来管**风险**（什么时候别开仓、什么时候降杠杆），方向仍由规则决定
（IV/VRP 卖方、动量趋势、期现套利）。这不是保守，是踩过坑。

做什么
------
1. 从 `db/tables/main_adj.parquet` 取主力连续日收益
2. 用日 |ret| 作为波动率代理，TimesFM 预测未来 H 天
3. 和「当前 20 日均值」「252 日分位」比较
4. 写 `execution/out/live/risk_state.json`（原子写），pythonGO 策略每 tick 读

判据（可调）
------------
    ratio = mean(预测未来H天) / mean(最近20天)
    ratio >= 1.50 或 分位 >= 0.95  ->  block_open=True, scale=0.50   （暂停开新仓）
    ratio >= 1.25 或 分位 >= 0.85  ->  block_open=False, scale=0.70  （降杠杆）
    其它                            ->  block_open=False, scale=1.00

用法
----
    :: 跑一次看看
    .venv\\Scripts\\python.exe -m execution.risk_guard --once

    :: 常驻（每 5 分钟更新，交易时段才跑）
    .venv\\Scripts\\python.exe -m execution.risk_guard --loop --interval 300

    :: 换品种池 / 调阈值
    .venv\\Scripts\\python.exe -m execution.risk_guard --once --symbols IM,IF,IH,AU,CU
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

OS_ENV = {"HF_HOME": str(C.ROOT / "hf_cache")}
for k, v in OS_ENV.items():
    os.environ.setdefault(k, v)

LIVE = C.OUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)
STATE = LIVE / "risk_state.json"

DEFAULT_SYMBOLS = ["IM", "IF", "IH"]
CTX_LEN = 512          # 喂给模型的上下文长度（日频）
HORIZON = 5            # 预测未来 5 个交易日
PCT_WINDOW = 252       # 分位窗口
CUR_WINDOW = 20        # 当前基准窗口


# ------------------------------------------------------------------ 数据
def load_vol_panel(symbols: list[str]) -> dict[str, pd.Series]:
    """main_adj 日收益 -> 每日 |ret|（波动率代理），带日期索引。"""
    df = pd.read_parquet(C.DB / "main_adj.parquet", columns=["date", "prod", "ret"])
    df = df[df["prod"].isin(symbols)].copy()
    df = df.dropna(subset=["ret"]).sort_values(["prod", "date"])
    out: dict[str, pd.Series] = {}
    for prod, g in df.groupby("prod"):
        s = pd.Series(g["ret"].abs().to_numpy(), index=pd.to_datetime(g["date"]))
        # 去掉极端异常（数据错误）但保留真实跳空
        s = s.clip(upper=s.quantile(0.999) * 3 if len(s) > 50 else None)
        out[str(prod)] = s
    return out


# ------------------------------------------------------------------ 模型
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        t0 = time.time()
        cfg = ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch",
            per_core_batch_size=8,
            device="cpu",
            cache_dir=str(C.ROOT / "hf_cache"),
        )
        _MODEL = TimesFM3Evaluator(cfg)
        print(f"[risk] 模型加载完成 {time.time() - t0:.1f}s", flush=True)
    return _MODEL


def forecast_one(model, ctx: np.ndarray, horizon: int) -> np.ndarray:
    out = model.predict(ctx[None, :].astype(np.float32), horizon=horizon)
    f = np.asarray(getattr(out, "forecast", out), dtype=np.float64)
    f = np.squeeze(f)
    if f.ndim == 0:
        f = f[None]
    return f[:horizon]


# ------------------------------------------------------------------ 决策

def load_intraday_ret(symbols: list[str]) -> dict[str, tuple[str, float]]:
    """用 futures_15m 算"今天到目前为止"的日收益（|ret|），补到日频序列末尾。

    这样盘中也能反映当天的真实波动，而不是永远停在昨天。
    返回 {prod: (date_str, |ret|)}
    """
    try:
        df = pd.read_parquet(
            C.DB / "futures_15m.parquet",
            columns=["datetime", "prod", "contract", "close", "volume"],
            filters=[("prod", "in", symbols)],
        )
    except Exception:
        return {}
    if df.empty:
        return {}
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["d"] = df["datetime"].dt.normalize()
    out: dict[str, tuple[str, float]] = {}
    for prod, g in df.groupby("prod"):
        g = g.sort_values("datetime")
        days = sorted(g["d"].unique())
        if len(days) < 2:
            continue
        today, prev = days[-1], days[-2]
        gt = g[g["d"] == today]
        if gt.empty:
            continue
        contract = gt["contract"].value_counts().idxmax()
        g2 = g[g["contract"] == contract]
        t = g2[g2["d"] == today]
        pv = g2[g2["d"] == prev]
        if t.empty or pv.empty or float(pv.iloc[-1]["close"]) <= 0:
            continue
        r = abs(float(t.iloc[-1]["close"]) / float(pv.iloc[-1]["close"]) - 1.0)
        # 至少要有一部分成交量，避免夜盘刚开盘的脏数据
        if float(t["volume"].sum()) <= 0:
            continue
        out[str(prod)] = (str(pd.Timestamp(today).date()), r)
    return out


def assess(name: str, s: pd.Series, pred: np.ndarray, cfg: dict) -> dict:
    cur = float(s.iloc[-CUR_WINDOW:].mean())
    pred_mean = float(np.mean(pred))
    ratio = pred_mean / cur if cur > 0 else 1.0
    hist = s.iloc[-PCT_WINDOW:]
    pct = float((hist <= pred_mean).mean()) if len(hist) > 20 else 0.5

    block = ratio >= cfg["block_ratio"] or pct >= cfg["block_pct"]
    derisk = (not block) and (ratio >= cfg["derisk_ratio"] or pct >= cfg["derisk_pct"])
    return {
        "symbol": name,
        "asof": str(s.index[-1].date()),
        "n_obs": int(len(s)),
        "rv_cur20": round(cur, 6),
        "rv_last": round(float(s.iloc[-1]), 6),
        "rv_pred_mean": round(pred_mean, 6),
        "rv_pred_path": [round(float(x), 6) for x in pred],
        "ratio": round(ratio, 3),
        "pct252": round(pct, 3),
        "block": bool(block),
        "derisk": bool(derisk),
    }


def build_state(symbols: list[str], cfg: dict, intraday: bool = True) -> dict:
    panel = load_vol_panel(symbols)
    if not panel:
        raise SystemExit(f"db 里没有这些品种的 main_adj: {symbols}")

    intra = load_intraday_ret(symbols) if intraday else {}
    n_intra = 0
    for name, s in list(panel.items()):
        hit = intra.get(name)
        if not hit:
            continue
        d_str, r = hit
        d = pd.Timestamp(d_str)
        if len(s) and d <= s.index[-1]:
            continue                     # 日频已经有这天了
        s = pd.concat([s, pd.Series([r], index=[d])])
        panel[name] = s
        n_intra += 1
    if intraday:
        print(f"[risk] 盘中补入 {n_intra} 个品种的今日部分收益", flush=True)

    model = get_model()

    details = []
    for name, s in panel.items():
        if len(s) < 60:
            continue
        ctx = s.iloc[-CTX_LEN:].to_numpy(dtype=np.float64)
        try:
            pred = forecast_one(model, ctx, HORIZON)
        except Exception as e:
            print(f"[risk] {name} 预测失败: {e}", flush=True)
            continue
        details.append(assess(name, s, pred, cfg))

    if not details:
        raise SystemExit("没有任何品种预测成功")

    worst = max(details, key=lambda d: (d["block"], d["ratio"]))
    block = any(d["block"] for d in details)
    derisk = any(d["derisk"] for d in details)
    scale = 0.5 if block else (0.7 if derisk else 1.0)

    return {
        "schema": "tf3.risk.v1",
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": "google/timesfm-3.0-pytorch",
        "horizon_days": HORIZON,
        "cfg": cfg,
        "intraday": bool(intraday),
        "decision": {
            "block_open": bool(block),
            "derisk": bool(derisk),
            "scale": scale,
            "driver": worst["symbol"],
            "reason": ("波动率预测跳升(暂停开新仓)" if block
                       else ("波动率偏高(降杠杆)" if derisk else "波动率正常")),
        },
        "symbols": details,
    }


def write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------ 主循环
def in_session(now: dtime) -> bool:
    return (dtime(8, 45) <= now <= dtime(11, 35)) or (dtime(12, 45) <= now <= dtime(15, 10)) \
        or (dtime(20, 45) <= now <= dtime(23, 59)) or (now <= dtime(2, 35))


def main() -> None:
    global HORIZON
    ap = argparse.ArgumentParser(description="TimesFM 波动率风控守护")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=300, help="秒")
    ap.add_argument("--only-session", action="store_true", default=True,
                    help="只在交易时段更新(默认开)")
    ap.add_argument("--all-hours", action="store_true", help="不分时段，一直更新")
    ap.add_argument("--no-intraday", action="store_true", help="不用 15m 盘中数据补当日")
    ap.add_argument("--block-ratio", type=float, default=1.50)
    ap.add_argument("--derisk-ratio", type=float, default=1.25)
    ap.add_argument("--block-pct", type=float, default=0.95)
    ap.add_argument("--derisk-pct", type=float, default=0.85)
    args = ap.parse_args()

    HORIZON = args.horizon
    cfg = {
        "block_ratio": args.block_ratio, "derisk_ratio": args.derisk_ratio,
        "block_pct": args.block_pct, "derisk_pct": args.derisk_pct,
    }
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    run_once = args.once or not args.loop
    while True:
        now = datetime.now()
        if args.all_hours or in_session(now.time()):
            try:
                st = build_state(symbols, cfg, intraday=not args.no_intraday)
                write_atomic(STATE, st)
                d = st["decision"]
                print(f"[{now:%H:%M:%S}] block={d['block_open']} scale={d['scale']} "
                      f"driver={d['driver']} {d['reason']}", flush=True)
                for x in st["symbols"]:
                    print(f"     {x['symbol']:<4} ratio={x['ratio']:<6.2f} pct252={x['pct252']:<5.2f} "
                          f"cur20={x['rv_cur20']:.4f} pred={x['rv_pred_mean']:.4f}", flush=True)
            except Exception as e:
                print(f"[{now:%H:%M:%S}] 更新失败: {type(e).__name__}: {e}", flush=True)
        elif run_once:
            print(f"[{now:%H:%M:%S}] 非交易时段，跳过（用 --all-hours 强制）", flush=True)

        if run_once:
            return
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    main()
