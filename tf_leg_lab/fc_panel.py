"""每日（2026 全样本外）波动率预测面板：零样本 TimesFM3 vs 微调版 TimesFM3。

目的
----
后续四腿（期权卖方 / 期权套利 / 股指对冲 / 商品海龟 CTA）都用「波动率预测」当仓位信号，
本脚本只负责：把同一批决策日、同一批协变量，分别喂给两个模型，落成一张可比的面板。

口径
----
* 数据：ft_data3.load_daily()（main_close 87 品种），y = log(rv20)（rv20 = 日对数收益 20 日标准差，未年化）
* 标准化：只用训练期（≤2025-12-31）均值/标准差（与训练完全一致，无前视）
* 决策日：2026-01-02 ~ 最后交易日，每 5 个交易日一次（≈ 每周），全部在训练期之后（真样本外）
* 模型：base = google/timesfm-3.0-pytorch 零样本；ft = LoRA(rvD_d87, 2026-11 云端训练) 本地合并版
* 输出：fc_panel.parquet（date, prod, model, h5, h20, lo5, hi5, band5, ...）

用法：.venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\fc_panel.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

import numpy as np
import pandas as pd
import torch

import ft_data3 as D

OUT = BASE / "tf_leg_lab" / "out"
OUT.mkdir(parents=True, exist_ok=True)

CTX, HOR = 256, 32
TRAIN_END = "2025-12-31"
START = "2026-01-02"
MODELS = {
    "base": "google/timesfm-3.0-pytorch",
    "ft": str(BASE / "finetune_timesfm3" / "model_local_rvD_d87"),
}
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def say(*a):
    print(*a, flush=True)


def build(net, X, C, batch=16):
    med, q10, q90 = [], [], []
    n = len(X)
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1)
            cb = torch.from_numpy(C[i:i + batch])
            out = net.decode(target=xb, horizon=HOR, past_only_covariates=cb)[:, :1]
            o = out.cpu().numpy()            # [B, 1, H, Q]
            med.append(o[:, 0, :, 4])
            q10.append(o[:, 0, :, 0])
            q90.append(o[:, 0, :, 8])
    return (np.concatenate(med).astype(np.float32),
            np.concatenate(q10).astype(np.float32),
            np.concatenate(q90).astype(np.float32))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dates", type=int, default=0, help="仅用于冒烟测试")
    ap.add_argument("--models", default="base,ft")
    ap.add_argument("--out", default="fc_panel.parquet")
    args = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    say("[data] 读日频面板 + 训练期标准化")
    raw = D.load_daily()
    df = D.zscore(raw, "rvD", ref_end=TRAIN_END)
    covs = D.SPEC["rvD"]["covs"]
    say(f"  {len(df):,} 行 / {df['prod'].nunique()} 品种 / {df['date'].min().date()} ~ {df['date'].max().date()}")

    dates = pd.DatetimeIndex(sorted(pd.to_datetime(df["date"]).unique()))
    dates = dates[dates >= pd.Timestamp(START)]
    # 每 5 个交易日一次（周频决策），最后一天必取
    dec = list(dates[::5])
    if dates[-1] not in dec:
        dec.append(dates[-1])
    if args.max_dates:
        dec = dec[:args.max_dates]
    say(f"[date] 决策日 {len(dec)} 个：{pd.Timestamp(dec[0]).date()} ~ {pd.Timestamp(dec[-1]).date()}")

    # 预先把每个品种的数组切好
    per = {}
    for p, g in df.groupby("prod"):
        g = g.sort_values("date")
        per[p] = dict(y=g["y"].to_numpy(np.float32),
                      c=g[covs].to_numpy(np.float32).T,
                      dates=g["date"].to_numpy())

    rows = []
    use = [m.strip() for m in args.models.split(",") if m.strip()]
    for mi, (name, ckpt) in enumerate((k, v) for k, v in MODELS.items() if k in use):
        say(f"[model] {name}: {ckpt}")
        ts = time.time()
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=ckpt, per_core_batch_size=16,
                                           device="cpu", cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        say(f"  就绪 {time.time() - ts:.0f}s")
        for di, d in enumerate(dec):
            d = pd.Timestamp(d)
            prods, X, C, cur = [], [], [], []
            for p, a in per.items():
                idx = np.searchsorted(a["dates"], np.datetime64(d), side="right")
                if idx < CTX:
                    continue
                prods.append(p)
                X.append(a["y"][idx - CTX:idx])
                C.append(a["c"][:, idx - CTX:idx])
                cur.append(a["y"][idx - 1])
            if not prods:
                continue
            med, q10, q90 = build(net, np.asarray(X, np.float32), np.asarray(C, np.float32))
            for k, p in enumerate(prods):
                rows.append(dict(date=d, prod=p, model=name,
                                 h5=float(med[k, 4]), h20=float(med[k, 19]),
                                 lo5=float(q10[k, 4]), hi5=float(q90[k, 4]),
                                 band5=float(q90[k, 4] - q10[k, 4]),
                                 now=float(cur[k])))
            if di % 8 == 0:
                say(f"  {name} {di + 1}/{len(dec)}  {d.date()}  prods={len(prods)}  已用 {time.time() - ts:.0f}s")
        del net
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    P = pd.DataFrame(rows)
    # 现在的 rv20 水平（年化）也给出来，便于做「预测 vs 现实」的比值
    P["rv_now"] = np.exp(P["now"]) * np.sqrt(252)
    P["rv_hat5"] = np.exp(P["h5"]) * np.sqrt(252)
    P["rv_hat20"] = np.exp(P["h20"]) * np.sqrt(252)
    P["q10_5"] = np.exp(P["lo5"]) * np.sqrt(252)
    P["q90_5"] = np.exp(P["hi5"]) * np.sqrt(252)
    P.to_parquet(OUT / args.out)
    (OUT / "fc_panel_meta.json").write_text(json.dumps(dict(
        ctx=CTX, hor=HOR, train_end=TRAIN_END, start=START, models=MODELS,
        n_dates=len(dec), date_range=[str(pd.Timestamp(dec[0]).date()), str(pd.Timestamp(dec[-1]).date())],
        n_rows=int(len(P)), seconds=round(time.time() - t0, 1)), ensure_ascii=False, indent=1),
        encoding="utf-8")
    say(f"[done] {len(P)} 行 → {OUT / args.out}  （{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
