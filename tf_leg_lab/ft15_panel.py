"""15 分钟短线策略的预测面板：零样本 TimesFM3 vs 微调版（rv15_m15a），同一决策时点。

口径
----
* 数据：db/tables/futures_15m.parquet → 同品种同时刻取最活跃合约 → 保留 ≥60 交易日且 ≥8 根/日
* 目标：模型学的是 log(rv16)（未来 16 根的已实现波动序列），本文取 horizon=8（2 小时）的预测
* 标准化：只用训练期（≤2026-09-30）均值/标准差，与训练完全一致
* 决策时点：2026-10-01 ~ 2026-11-28，每个品种每 4 根（=1 小时）一次
* 输出：
    out/bars15.parquet      策略用的行情 + 特征（含 rv16_now 作为朴素基准）
    out/fc15_panel.parquet  两个模型的 σ̂（per-bar 对数收益标准差，h=8 与 h=16）

用法：.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\ft15_panel.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "hf_cache"))
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))
OUT = BASE / "tf_leg_lab" / "out"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch

import ft_data3 as D

CTX, HOR = 128, 16
TRAIN_END = "2026-09-30"
START, END = "2026-10-01", "2026-11-28"
STRIDE = 4                     # 每小时一个新的决策点
MODELS = {"base": "google/timesfm-3.0-pytorch",
          "ft": str(BASE / "finetune_timesfm3" / "model_local_rv15_m15a")}


def say(*a):
    print(*a, flush=True)


def bars():
    """行情 + 特征（与 ft_data3 完全一致的去重与过滤）"""
    d = pd.read_parquet(BASE / "db/tables/futures_15m.parquet")
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["volume"] = d["volume"].fillna(0)
    d["prod"] = d["prod"].str.upper()
    # 只用「主力连续」序列 X0：原表混了连续合约与具体合约，按成交量去重会不停换合约
    # （实测 13.8% 的 K 线发生换合约，换合约那根的 |收益| 均值 178bp vs 平常 23bp → 全是假跳空）
    d = d[d["contract"].str.upper() == d["prod"] + "0"].copy()
    d = d.sort_values(["prod", "datetime"]).groupby(["prod", "datetime"], as_index=False).tail(1)
    d["day"] = d["datetime"].dt.normalize()
    g = d.groupby("prod").agg(n=("datetime", "size"), days=("day", "nunique"))
    keep = g.index[(g["days"] >= 20) & (g["n"] / g["days"] >= 8)]
    d = d[d["prod"].isin(keep)].sort_values(["prod", "datetime"]).reset_index(drop=True)
    out = []
    for p, gg in d.groupby("prod"):
        gg = gg.reset_index(drop=True)
        c = gg["close"].astype(float)
        ret = np.log(c).diff()
        rv = ret.rolling(16, min_periods=16).std()
        rv64 = ret.rolling(64, min_periods=32).std()
        vol = np.log1p(gg["volume"].astype(float))
        relvol = vol - vol.rolling(64, min_periods=16).mean()
        oi = gg["oi"].astype(float)
        doi = oi.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.2, 0.2)
        rng = (gg["high"].astype(float) - gg["low"].astype(float)) / c
        vwap = (c * gg["volume"].fillna(0)).rolling(32, min_periods=16).sum() / \
               gg["volume"].fillna(0).rolling(32, min_periods=16).sum().replace(0, np.nan)
        out.append(pd.DataFrame({
            "prod": p, "datetime": gg["datetime"], "open": gg["open"].astype(float),
            "high": gg["high"].astype(float), "low": gg["low"].astype(float), "close": c,
            "volume": gg["volume"].astype(float), "oi": oi,
            "rv16": rv, "rv64": rv64, "absret": ret.abs(), "relvol": relvol, "doi": doi,
            "rng": rng, "vwap32": vwap, "y": np.log(rv.where(rv > 0)),
        }))
    B = pd.concat(out, ignore_index=True)
    return B.dropna(subset=["rv16", "rv64", "absret", "relvol", "doi", "rng", "y", "vwap32"]).reset_index(drop=True)


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    say("[data] 15m 行情 + 特征")
    B = bars()
    say(f"  {len(B):,} 行 / {B['prod'].nunique()} 品种 / {B['datetime'].min()} ~ {B['datetime'].max()}")
    B.to_parquet(OUT / "bars15.parquet")
    say("  (只用主力连续 X0 序列)")

    # 标准化（只用训练期统计量）
    covs = D.INTRA_COVS
    Z = B.copy()
    for p, g in Z.groupby("prod"):
        tr = g[g["datetime"] <= pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1)]
        mu, sd = tr[covs].mean(), tr[covs].std().replace(0, 1.0)
        Z.loc[g.index, covs] = ((g[covs] - mu) / sd).clip(-10, 10)
    key = Z.set_index(["prod", "datetime"])

    # 每个品种的「决策时点」：OOS 窗口内每 4 根一次
    per, marks = {}, []
    for p, g in Z.groupby("prod"):
        g = g.sort_values("datetime").reset_index(drop=True)
        idx_all = np.arange(len(g))
        ok = (g["datetime"] >= pd.Timestamp(START)) & (g["datetime"] <= pd.Timestamp(END)) & (idx_all >= CTX - 1)
        sel = idx_all[ok.to_numpy()]
        sel = sel[::STRIDE]
        if len(sel) == 0:
            continue
        per[p] = dict(y=g["y"].to_numpy(np.float32), c=g[covs].to_numpy(np.float32).T,
                      dt=g["datetime"].to_numpy(), idx=sel,
                      rv16=g["rv16"].to_numpy(np.float32))
        marks.extend([(p, i) for i in sel])
    say(f"  决策点 {len(marks):,} 个（{len(per)} 品种，每品种 1 小时一次）")

    rows = []
    for name, ckpt in MODELS.items():
        say(f"[model] {name}")
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=ckpt, per_core_batch_size=32,
                                           device="cpu", cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        ts = time.time()
        # 按时间排序后按批推理
        marks_sorted = sorted(marks, key=lambda t: (per[t[0]]["dt"][t[1]], t[0]))
        BATCH = 32
        for i in range(0, len(marks_sorted), BATCH):
            chunk = marks_sorted[i:i + BATCH]
            X = np.stack([per[p]["y"][j - CTX + 1:j + 1] for p, j in chunk])
            C = np.stack([per[p]["c"][:, j - CTX + 1:j + 1] for p, j in chunk])
            with torch.no_grad():
                out = net.decode(target=torch.from_numpy(X).unsqueeze(1), horizon=HOR,
                                 past_only_covariates=torch.from_numpy(C))[:, :1]
            o = out.cpu().numpy()          # [B,1,H,Q]
            med, lo, hi = o[:, 0, :, 4], o[:, 0, :, 0], o[:, 0, :, 8]
            for k, (p, j) in enumerate(chunk):
                rows.append(dict(datetime=pd.Timestamp(per[p]["dt"][j]), prod=p, model=name,
                                 h8=float(med[k, 7]), h16=float(med[k, 15]),
                                 lo8=float(lo[k, 7]), hi8=float(hi[k, 7]),
                                 now=float(per[p]["y"][j])))
            if (i // BATCH) % 40 == 0:
                say(f"  {name} {i + len(chunk)}/{len(marks_sorted)}  {time.time() - ts:.0f}s")
        del net
    P = pd.DataFrame(rows)
    P["sig8"] = np.exp(P["h8"])       # per-bar 对数收益标准差（预测 8 根后）
    P["sig16"] = np.exp(P["h16"])
    P["sig8_4h"] = P["sig8"] * np.sqrt(16)     # 4 小时尺度（用于价差阈值）
    P["rv_now"] = np.exp(P["now"])
    P.to_parquet(OUT / "fc15_panel.parquet")
    (OUT / "fc15_meta.json").write_text(json.dumps(dict(
        ctx=CTX, hor=HOR, train_end=TRAIN_END, start=START, end=END, stride=STRIDE,
        models=MODELS, n=len(P), seconds=round(time.time() - t0, 1)), ensure_ascii=False, indent=1),
        encoding="utf-8")
    say(f"[done] {len(P):,} 行 → {OUT/'fc15_panel.parquet'}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
