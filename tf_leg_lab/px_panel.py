"""价格路径预测面板（给海龟 CTA 的「预测点位斜率」）：零样本 TimesFM3 vs 价格 LoRA。

* 数据：ft_data4.load_daily()（86 品种日频，y = log(adj_close)，协变量 rv20/|收益|/log持仓）
* 决策：2026-01-02 ~ 2026-11-18，每 5 个交易日一次（周频），与波动面板同频
* 输出：out/px_panel.parquet（date, prod, model, med_path(32), slope5/10/20, last）

用法：
  .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\px_panel.py --models base
  .venv\\Scripts\\python.exe -X utf8 tf_leg_lab\\px_panel.py --models ftpx --out px_panel_ft.parquet
"""
from __future__ import annotations

import argparse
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

CTX, HOR = 256, 32
TRAIN_END = "2025-12-31"
START, END = "2026-01-02", "2026-11-18"
MODELS_ALL = {"base": "google/timesfm-3.0-pytorch",
              "ftpx": str(BASE / "finetune_timesfm3" / "model_local_px_d87")}


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base")
    ap.add_argument("--out", default="px_panel.parquet")
    a = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    say("[data] ft_data4 / px")
    import ft_data4 as D
    df = D.zscore(D.load_target("px"), "px", ref_end=TRAIN_END)
    covs = D.SPEC["px"]["covs"]
    say(f"  {len(df):,} 行 / {df['prod'].nunique()} 品种 / {df['date'].min().date()} ~ {df['date'].max().date()}")

    dates = pd.DatetimeIndex(sorted(pd.to_datetime(df["date"]).unique()))
    dates = dates[(dates >= pd.Timestamp(START)) & (dates <= pd.Timestamp(END))]
    dec = list(dates[::5])
    if dates[-1] not in dec:
        dec.append(dates[-1])
    say(f"[date] 决策日 {len(dec)} 个")

    per = {}
    for p, g in df.groupby("prod"):
        g = g.sort_values("date")
        per[p] = dict(y=g["y"].to_numpy(np.float32), c=g[covs].to_numpy(np.float32).T,
                      dates=g["date"].to_numpy(), px=np.exp(g["y"].to_numpy(np.float64)))

    rows = []
    for name in [x.strip() for x in a.models.split(",") if x.strip()]:
        ckpt = MODELS_ALL[name]
        say(f"[model] {name}: {ckpt}")
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=ckpt, per_core_batch_size=16,
                                           device="cpu", cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        for di, d in enumerate(dec):
            prods, X, C, last = [], [], [], []
            for p, arr in per.items():
                idx = np.searchsorted(arr["dates"], np.datetime64(pd.Timestamp(d)), side="right")
                if idx < CTX:
                    continue
                prods.append(p)
                X.append(arr["y"][idx - CTX:idx])
                C.append(arr["c"][:, idx - CTX:idx])
                last.append(arr["y"][idx - 1])
            med = []
            B = 16
            with torch.no_grad():
                for i in range(0, len(X), B):
                    out = net.decode(target=torch.from_numpy(np.asarray(X[i:i + B], np.float32)).unsqueeze(1),
                                     horizon=HOR,
                                     past_only_covariates=torch.from_numpy(np.asarray(C[i:i + B], np.float32)))[:, :1]
                    med.append(out.cpu().numpy()[:, 0, :, 4])
            med = np.concatenate(med)
            for k, p in enumerate(prods):
                path = med[k]
                rows.append(dict(date=pd.Timestamp(d), prod=p, model=name,
                                 slope5=float((path[4] - last[k]) / 5),
                                 slope10=float((path[9] - last[k]) / 10),
                                 slope20=float((path[19] - last[k]) / 20),
                                 phat20=float(np.exp(path[19])),
                                 last=float(np.exp(last[k])),
                                 path=[float(x) for x in path]))
            if di % 10 == 0:
                say(f"  {name} {di + 1}/{len(dec)} {pd.Timestamp(d).date()} n={len(prods)} {time.time()-t0:.0f}s")
        del net
    P = pd.DataFrame(rows)
    P.to_parquet(OUT / a.out)
    say(f"[done] {len(P):,} 行 → {OUT / a.out}（{time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
