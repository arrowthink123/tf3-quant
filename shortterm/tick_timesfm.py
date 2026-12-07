"""Tick 级数据 + TimesFM 3.0：预测最新价，成交量/持仓/盘口做协变量，看有没有增益

数据（本地已有，CTP 直连录制）
------------------------------
`db/raw/tick/<日期>/<合约>.parquet`，28 个字段：
  LastPrice / Volume / Turnover / OpenInterest / BidPrice1-3 / BidVolume1-3 / AskPrice1-3 / AskVolume1-3 …
即：最新价 + 成交量 + 持仓量 + **买一到买三、卖一到卖三**（盘口档位由行情源决定，
CTP 标准行情给 1 档，本机录制到 3 档；5 档要交易所/期货公司 Level-2 付费行情）。

实验
----
把 tick 重采样成固定 1 秒 bar，预测未来 H 秒的**最新价**，四种口径对比：

  naive   : 用当前价当预测（随机游走基线）
  uni     : TimesFM 3.0 只看价格历史（上下文 C 秒）
  cov     : TimesFM 3.0 + 过去协变量（成交量、持仓变化、盘口失衡、价差、买一/卖一挂单量）
  cov_tod : cov + 已知的未来协变量（交易时段 sin/cos）

指标：MAE / RMSE（按合约跳数）、方向命中率、相对 naive 的增益。

用法
----
    .venv\\Scripts\\python.exe -m shortterm.tick_timesfm --contracts IM2612:20261118
    .venv\\Scripts\\python.exe -m shortterm.tick_timesfm --contracts IM2612:20261118,IF2612:20261118 \\
        --horizon 30 --ctx 512 --step 120
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TICK = ROOT / "db" / "raw" / "tick"
OUT = ROOT / "报告归档_20261125_tick_timesfm"
DBL = 1e300


# ---------------------------------------------------------------- 数据
def load_tick(inst: str, day: str) -> pd.DataFrame:
    f = TICK / day / f"{inst}.parquet"
    if not f.exists():
        raise SystemExit(f"没有 {f}")
    d = pd.read_parquet(f)
    d["t"] = pd.to_datetime(d["LocalTime"])
    d = d.sort_values("t").reset_index(drop=True)
    num = ["LastPrice", "Volume", "Turnover", "OpenInterest",
           "BidPrice1", "BidVolume1", "AskPrice1", "AskVolume1"]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # CTP 用 DBL_MAX 表示「无报价」
    for c in num:
        d.loc[d[c] > DBL, c] = np.nan
    d = d[(d["LastPrice"] > 0) & d["LastPrice"].notna()]
    return d


def to_bars(d: pd.DataFrame, rule: str = "1s") -> pd.DataFrame:
    """tick → 固定频率 bar：价格×4 + 盘口×4 + 量/仓/额差分。"""
    d = d.set_index("t")
    mid = (d["BidPrice1"] + d["AskPrice1"]) / 2
    spread = (d["AskPrice1"] - d["BidPrice1"]).where(d["AskPrice1"] > d["BidPrice1"])
    denom = (d["BidVolume1"] + d["AskVolume1"]).replace(0, np.nan)
    imb = (d["BidVolume1"] - d["AskVolume1"]) / denom
    micro = (d["BidPrice1"] * d["AskVolume1"] + d["AskPrice1"] * d["BidVolume1"]) / denom

    g = pd.DataFrame({
        "px": d["LastPrice"],
        "mid": mid,
        "micro": micro,
        "spread": spread,
        "imb": imb,
        "bvol": d["BidVolume1"],
        "avol": d["AskVolume1"],
        "vol": d["Volume"],
        "to": d["Turnover"],
        "oi": d["OpenInterest"],
    })
    out = g.resample(rule).agg({
        "px": "last", "mid": "last", "micro": "last", "spread": "mean", "imb": "mean",
        "bvol": "mean", "avol": "mean", "vol": "last", "to": "last", "oi": "last",
    })
    out[["px", "mid", "micro", "spread", "imb", "bvol", "avol"]] = \
        out[["px", "mid", "micro", "spread", "imb", "bvol", "avol"]].ffill(limit=30)
    # 量/仓/额：累计值 → 每 bar 增量
    for c in ("vol", "to", "oi"):
        out[f"d{c}"] = out[c].diff().clip(lower=0)
    out["doi"] = out["oi"].diff()
    out = out.dropna(subset=["px"])
    out["dp"] = out["px"].diff()
    return out.reset_index().rename(columns={"t": "time"})


def features(b: pd.DataFrame) -> pd.DataFrame:
    """协变量（都是 1 秒 bar 上可实时算出来的）。"""
    f = pd.DataFrame(index=b.index)
    f["dvol"] = np.log1p(b["dvol"])
    f["dto"] = np.log1p(b["dto"])
    f["doi"] = b["doi"].fillna(0.0)
    f["imb"] = b["imb"].fillna(0.0)
    f["spread"] = b["spread"].fillna(0.0)
    f["bvol"] = np.log1p(b["bvol"].fillna(0.0))
    f["avol"] = np.log1p(b["avol"].fillna(0.0))
    f["ret1"] = b["px"].pct_change().fillna(0.0)
    f["micro_gap"] = (b["micro"].ffill() / b["px"] - 1).fillna(0.0)
    return f


def tod(b: pd.DataFrame) -> np.ndarray:
    t = pd.to_datetime(b["time"])
    sec = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second).to_numpy(float)
    span = max(sec.max() - sec.min(), 1.0)
    x = (sec - sec.min()) / span * 2 * np.pi
    return np.stack([np.sin(x), np.cos(x)])          # (2, n)


# ---------------------------------------------------------------- 评估
def run_contract(model, inst: str, day: str, horizon: int, ctx: int, step: int,
                 tick_size: float, bar: str = "1s") -> pd.DataFrame:
    d = load_tick(inst, day)
    b = to_bars(d, bar)
    F = features(b)
    P = b["px"].to_numpy(float)
    T = tod(b)
    n = len(P)
    if n < ctx + horizon + 60:
        raise SystemExit(f"{inst} {day} 只有 {n} 根 {bar} bar，不够 ctx={ctx}+h={horizon}")
    origins = list(range(ctx, n - horizon, step))
    rows = []
    for o in origins:
        c = P[o - ctx:o]
        truth = P[o:o + horizon]
        naive = np.full(horizon, c[-1])

        # 协变量：用**上下文窗口内**的均值/方差标准化（不看未来）
        fc = F.iloc[o - ctx:o].to_numpy().T                       # (k, ctx)
        mu, sd = fc.mean(axis=1, keepdims=True), fc.std(axis=1, keepdims=True) + 1e-9
        fc = np.clip((fc - mu) / sd, -5, 5).astype(np.float32)

        t0 = time.time()
        uni = np.asarray(model.predict(c, horizon=horizon).forecast).squeeze()
        t_uni = time.time() - t0
        cov = np.asarray(model.predict(c, horizon=horizon,
                                       past_only_covariates=fc).forecast).squeeze()
        tf = T[:, o - ctx:o + horizon]
        covtod = np.asarray(model.predict(c, horizon=horizon,
                                          past_only_covariates=fc,
                                          past_future_covariates=tf.astype(np.float32)).forecast).squeeze()
        rows.append({
            "inst": inst, "day": day, "origin": o,
            "mae_naive": np.mean(np.abs(truth - naive)),
            "mae_uni": np.mean(np.abs(truth - uni)),
            "mae_cov": np.mean(np.abs(truth - cov)),
            "mae_covtod": np.mean(np.abs(truth - covtod)),
            "dir_naive": np.sign(truth[-1] - c[-1]) == 0,
            "dir_uni": np.sign(truth[-1] - c[-1]) == np.sign(uni[-1] - c[-1]),
            "dir_cov": np.sign(truth[-1] - c[-1]) == np.sign(cov[-1] - c[-1]),
            "dir_covtod": np.sign(truth[-1] - c[-1]) == np.sign(covtod[-1] - c[-1]),
            "t_uni": t_uni,
        })
    r = pd.DataFrame(rows)
    for c in ("mae_naive", "mae_uni", "mae_cov", "mae_covtod"):
        r[c] = r[c] / tick_size          # 折算成跳数
    r["h"] = horizon
    r["ctx"] = ctx
    return r


def linear_bench(inst: str, day: str, horizon: int, tick_size: float, bar: str = "1s") -> dict:
    """不看 TimesFM：直接 ridge 回归「未来 h 秒收益 ~ 当前协变量」，看协变量本身有没有信息。

    时间切分：前 70% 拟合、后 30% 检验（不 shuffle，避免未来信息）。
    """
    from numpy.linalg import lstsq  # noqa: PLC0415

    b = to_bars(load_tick(inst, day), bar)
    F = features(b)
    P = b["px"].to_numpy(float)
    n = len(P)
    fwd = np.full(n, np.nan)
    fwd[:n - horizon] = P[horizon:] / P[:n - horizon] - 1
    ok = np.isfinite(fwd)
    X = np.nan_to_num(F.to_numpy(float)[ok], nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e6, 1e6)
    y = fwd[ok] * 1e4                      # bp
    n_ok = len(y)
    cut = int(n_ok * 0.7)
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    A = np.hstack([np.ones((n_ok, 1)), Xs])
    lam = 1.0
    beta = lstsq(A[:cut].T @ A[:cut] + lam * np.eye(A.shape[1]), A[:cut].T @ y[:cut], rcond=None)[0]
    pred = A[cut:] @ beta
    truth = y[cut:]
    zero = np.zeros_like(truth)
    mae = lambda a, bb: float(np.mean(np.abs(a - bb)))  # noqa: E731
    return {
        "inst": inst, "day": day, "h": horizon, "bar": bar, "n_test": len(truth),
        "MAE_零": round(mae(zero, truth) / tick_size / 1e4 * 1e4, 2),
        "MAE_ridge": round(mae(pred, truth) / tick_size / 1e4 * 1e4, 2),
        "增益%": round(100 * (1 - mae(pred, truth) / mae(zero, truth)), 1),
        "方向命中": round(float(np.mean(np.sign(pred) == np.sign(truth))), 3),
        "IC": round(float(np.corrcoef(pred, truth)[0, 1]), 3),
        "beta_主项": ", ".join(f"{k}:{v:+.2f}" for k, v in
                             sorted(zip(["截距"] + list(F.columns), beta), key=lambda x: -abs(x[1]))[1:4]),
    }


def summarize(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (inst, day), g in r.groupby(["inst", "day"]):
        row = {"合约": inst, "日期": day, "样本": len(g)}
        for k in ("naive", "uni", "cov", "covtod"):
            row[f"MAE_{k}"] = round(float(g[f"mae_{k}"].mean()), 2)
            row[f"方向_{k}"] = round(float(g[f"dir_{k}"].mean()), 3)
        row["增益_uni"] = round(100 * (1 - row["MAE_uni"] / row["MAE_naive"]), 1)
        row["增益_cov"] = round(100 * (1 - row["MAE_cov"] / row["MAE_naive"]), 1)
        row["增益_covtod"] = round(100 * (1 - row["MAE_covtod"] / row["MAE_naive"]), 1)
        row["协变量增量"] = round(100 * (1 - row["MAE_cov"] / row["MAE_uni"]), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", default="IM2612:20261118,IF2612:20261118,IH2612:20261118")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--step", type=int, default=120)
    ap.add_argument("--bar", default="1s")
    ap.add_argument("--linear", action="store_true", help="额外跑协变量线性基准")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    pd.set_option("display.width", 240)

    os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
    from timesfm3 import ModelConfig, TimesFM3Evaluator  # noqa: PLC0415

    cfg = ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                      per_core_batch_size=8, device="cpu", cache_dir=str(ROOT / "hf_cache"))
    t0 = time.time()
    model = TimesFM3Evaluator(cfg)
    print(f"TimesFM 3.0 载入 {time.time() - t0:.1f}s  global_context={model.global_context}")

    spec = pd.read_parquet(ROOT / "db" / "tables" / "products.parquet",
                           columns=["prod", "tick"]).set_index("prod")["tick"].to_dict()
    frames = []
    for item in args.contracts.split(","):
        inst, day = item.strip().split(":")
        prod = "".join(ch for ch in inst if ch.isalpha()).upper()
        tick_size = float(spec.get(prod, 0.2))
        print(f"\n=== {inst} {day}  tick={tick_size}  bar={args.bar} "
              f"ctx={args.ctx} h={args.horizon}s step={args.step}s ===", flush=True)
        r = run_contract(model, inst, day, args.horizon, args.ctx, args.step, tick_size, args.bar)
        frames.append(r)
        s = summarize(r)
        print(s.to_string(index=False), flush=True)
    allr = pd.concat(frames, ignore_index=True)
    s = summarize(allr)
    print("\n=== 汇总 ===")
    print(s.to_string(index=False))

    if args.linear:
        print()
        print("=== 线性基准：未来收益 ~ 当前协变量（ridge，前 70% 拟合 / 后 30% 检验）===")
        rows = []
        for item in args.contracts.split(","):
            inst, day = item.strip().split(":")
            prod = "".join(ch for ch in inst if ch.isalpha()).upper()
            ts = float(spec.get(prod, 0.2))
            for h in (args.horizon, args.horizon * 2):
                rows.append(linear_bench(inst, day, h, ts, args.bar))
        L = pd.DataFrame(rows)
        print(L.to_string(index=False))
        L.to_csv(Path(args.out) / f"tick_linear_{args.bar}_h{args.horizon}.csv",
                 index=False, encoding="utf-8-sig")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.bar}_h{args.horizon}_ctx{args.ctx}"
    allr.to_csv(out / f"tick_forecast_{tag}.csv", index=False, encoding="utf-8-sig")
    s.to_csv(out / f"tick_forecast_summary_{tag}.csv", index=False, encoding="utf-8-sig")

    # 结论性数字
    print("\nMAE 平均（跳）：naive %.2f  uni %.2f  cov %.2f  cov+tod %.2f"
          % tuple(s[f"MAE_{k}"].mean() for k in ("naive", "uni", "cov", "covtod")))
    print("相对 naive 增益：uni %+.1f%%  cov %+.1f%%  cov+tod %+.1f%%"
          % (s["增益_uni"].mean(), s["增益_cov"].mean(), s["增益_covtod"].mean()))
    print("协变量相对单变量增量：%+.1f%%" % s["协变量增量"].mean())
    print(f"落盘：{out}")


if __name__ == "__main__":
    main()
