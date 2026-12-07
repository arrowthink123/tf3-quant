"""验证：TimesFM 3.0 能不能预测**短周期**（15 分钟级）波动率变化。

背景
----
日频 RV 的结论已经有了（优于基准 16~21%，z≈+3），但"实时/日内"是另一回事：
15 分钟序列噪声大得多，未必还能赢。上线前必须先验证，否则等于拿真钱做实验。

做法
----
1. 用 `db/tables/futures_15m.parquet`（新浪 15 分钟线，2019 起）
2. 每个品种取成交量最大的合约，算每根 K 的 |收益|
3. 用过去 256 根的 |收益| 序列做 context，预测未来 H 根
4. 目标 = 未来 H 根的平均 |收益|；基准 = 最近 H 根的平均 |收益|（朴素续延）
5. 报 MAE、相对基准的变化、配对 z 值（>2 才算稳）

用法
----
    .venv\\Scripts\\python.exe -m execution.validate_hf_vol
    .venv\\Scripts\\python.exe -m execution.validate_hf_vol --prods IF,IM,cu,rb --h 8 --origins 150
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import config as C

os.environ.setdefault("HF_HOME", str(C.ROOT / "hf_cache"))

CTX = 256


def load_bars_1m(prods: list[str], require_days: int = 5) -> dict[str, pd.Series]:
    """1 分钟口径（P2）：只吃 `db/tables/bars1m_all.parquet`（ctp_md 采集合成）。

    门槛：连续录满 `require_days` 个交易日才允许跑（工作进度.md 第 13 节 P2 验收）。
    """
    path = C.DB / "bars1m_all.parquet"
    if not path.exists():
        raise SystemExit("没有 db/tables/bars1m_all.parquet，先跑 db.merge_bars1m（要先有 tick）")
    df = pd.read_parquet(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    days = df["datetime"].dt.normalize().nunique()
    if days < require_days:
        raise SystemExit(f"1 分钟数据只有 {days} 个交易日 < 门槛 {require_days}，"
                         f"按 P2 验收标准不上线（继续采集即可）")
    df["prod"] = (df["contract"].astype(str).str.extract(r"^([A-Za-z]+)")[0]
                  .str.upper())
    df = df[df["prod"].isin([p.upper() for p in prods])]
    if df.empty:
        raise SystemExit(f"bars1m_all 里没有这些品种 {prods}")
    out: dict[str, pd.Series] = {}
    for prod, g in df.groupby("prod"):
        c = g.groupby("contract")["volume"].sum().idxmax()
        s = g[g["contract"] == c].sort_values("datetime")
        px = pd.to_numeric(s["close"], errors="coerce").where(lambda x: x > 0)
        r = px.pct_change().abs().dropna()
        if len(r) < CTX + 200:
            print(f"  [1m] {prod} 只有 {len(r)} 根，样本不足（需要 {CTX + 200}），跳过")
            continue
        out[str(prod)] = pd.Series(r.to_numpy(), index=s["datetime"].iloc[1:])
    return out


def load_bars(prods: list[str], source: str = "15m") -> dict[str, pd.Series]:
    """每个品种取成交量最大的合约，返回按时间的 |收益| 序列。"""
    if source == "1m":
        return load_bars_1m(prods)
    df = pd.read_parquet(
        C.DB / "futures_15m.parquet",
        columns=["datetime", "prod", "contract", "close", "volume"],
        filters=[("prod", "in", prods)],
    )
    if df.empty:
        raise SystemExit("futures_15m 里没有这些品种")
    df["datetime"] = pd.to_datetime(df["datetime"])
    out: dict[str, pd.Series] = {}
    for prod, g in df.groupby("prod"):
        c = g.groupby("contract")["volume"].sum().idxmax()
        s = g[g["contract"] == c].sort_values("datetime")
        px = pd.to_numeric(s["close"], errors="coerce")
        px = px.where(px > 0)
        r = px.pct_change().abs().dropna()
        if len(r) < CTX + 200:
            continue
        out[str(prod)] = pd.Series(r.to_numpy(), index=s["datetime"].iloc[1:])
    return out


def evaluate(model, series: pd.Series, horizon: int, origins: int, stride: int) -> dict:
    x = series.to_numpy(np.float64)
    n = len(x)
    idx = list(range(CTX, n - horizon, stride))[-origins:]
    if not idx:
        return {}

    ctxs = np.stack([x[i - CTX:i] for i in idx]).astype(np.float32)
    preds = []
    B = 64
    for s0 in range(0, len(ctxs), B):
        outs = model.predict_batch(list(ctxs[s0:s0 + B]), horizon=horizon, return_quantiles=False)
        for o in outs:
            f = np.asarray(o.forecast, dtype=np.float64)
            preds.append(float(np.mean(f[:horizon])))
    preds = np.asarray(preds)

    actual = np.array([x[i:i + horizon].mean() for i in idx])
    naive = np.array([x[i - horizon:i].mean() for i in idx])

    mae_m = float(np.mean(np.abs(preds - actual)))
    mae_n = float(np.mean(np.abs(naive - actual)))
    d = np.abs(preds - actual) - np.abs(naive - actual)      # 负值 = 模型更好
    z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std(ddof=1) > 0 else 0.0
    return {
        "n": len(d), "mae_model": mae_m, "mae_naive": mae_n,
        "delta_pct": (mae_m / mae_n - 1) * 100 if mae_n > 0 else None,
        "z": z,
        "corr": float(np.corrcoef(preds, actual)[0, 1]) if len(d) > 3 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prods", default="IF,IH,IM,cu,rb,SR,MA")
    ap.add_argument("--h", type=int, default=8, help="预测未来几根 15m K（8=2小时）")
    ap.add_argument("--origins", type=int, default=150)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--source", default="15m", choices=["15m", "1m"],
                    help="15m=新浪历史（已验证）；1m=CTP 采集（需≥5 个交易日）")
    args = ap.parse_args()

    prods = [p.strip() for p in args.prods.split(",") if p.strip()]
    print(f"[hfvol] 载入 {args.source} 数据: {prods}   horizon={args.h} 根  ctx={CTX}")
    panel = load_bars(prods, args.source)
    print(f"[hfvol] 可用品种: {list(panel)}")

    from timesfm3 import ModelConfig, TimesFM3Evaluator
    t0 = __import__("time").time()
    model = TimesFM3Evaluator(ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=32,
        device="cpu", cache_dir=str(C.ROOT / "hf_cache")))
    print(f"[hfvol] 模型加载 {__import__('time').time() - t0:.1f}s")

    rows = []
    for name, s in panel.items():
        r = evaluate(model, s, args.h, args.origins, args.stride)
        if r:
            rows.append({"prod": name, **r})
            print(f"  {name:<4} n={r['n']:<4} MAE 模型={r['mae_model']:.6f} "
                  f"基准={r['mae_naive']:.6f}  变化={r['delta_pct']:+.1f}%  z={r['z']:+.2f}  "
                  f"corr={r['corr']:.3f}")

    if not rows:
        raise SystemExit("没有可用结果")
    df = pd.DataFrame(rows)
    tag = "" if args.source == "15m" else f"_{args.source}"
    df.to_csv(C.OUT / f"hf_vol_validation{tag}.csv", index=False, encoding="utf-8-sig")
    print("\n[hfvol] 汇总")
    print(f"  池化 MAE 变化 = {(df['mae_model'].sum() / df['mae_naive'].sum() - 1) * 100:+.1f}%")
    print(f"  平均 z        = {df['z'].mean():+.2f}   （|z|>2 才算显著）")
    print(f"  胜出品种      = {(df['delta_pct'] < 0).sum()}/{len(df)}")
    _suf = "" if args.source == "15m" else "_1m"
    print(f"  保存 -> {C.OUT / f'hf_vol_validation{_suf}.csv'}")


if __name__ == "__main__":
    main()
