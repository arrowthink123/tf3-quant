"""中证1000 逐股预测（Stage 1）：对每个决策日、每只时点成分股，预测未来 32 天点位路径。

* 数据：ft_data5（as_panel.parquet），协变量按训练期（≤2023-12-31）标准化
* 股票池：rebal.parquet 的时点成分（每期 1000 只）
* 决策日：测试窗口内每 5 个交易日一次（周频），2024-07-01 ~ 2026-11-18
* 输出：as_preds_<model>.parquet（date, code, model, slope5, sigma, last, p5）

用法（云端）：
    TF3_BASE=/home/ubuntu/tf3 python as_fc.py --models base,ftas
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", (os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])) + "/hf_cache")
                      if os.name != "nt" else str(Path(__file__).resolve().parents[1] / "hf_cache"))
BASE = Path(os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

import numpy as np
import pandas as pd
import torch

CTX, HOR, STRIDE = 256, 32, 5
TRAIN_END = "2023-12-31"
T_LO, T_HI = "2024-07-01", "2026-11-18"
MODELS = {"base": "google/timesfm-3.0-pytorch",
          "ftas": str(BASE / "finetune_timesfm3" / "model_lora_as_A"),
          # 2026-12-05 大力版：A股全宇宙（5,129 只 × 2000-2026）微调
          "ftasl": str(BASE / "finetune_timesfm3" / "model_lora_asl"),
          # 2026-12-05 修超参版：lr 3e-4 / batch 32 / LoRA r16 / 更多步
          "ftasl2": str(BASE / "finetune_timesfm3" / "model_lora_asl_tuned")}


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,ftas")
    ap.add_argument("--max-dates", type=int, default=0)
    ap.add_argument("--outdir", default="")
    ap.add_argument("--data", default="ft_data5", choices=["ft_data5", "ft_data6"],
                    help="ft_data5=2449只（旧）；ft_data6=5129只全宇宙")
    ap.add_argument("--suffix", default="", help="产出文件名后缀，避免覆盖")
    a = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    import importlib
    D = importlib.import_module(a.data)
    tgt = "as" if a.data == "ft_data5" else "asl"
    df = D.zscore(D.load_target(tgt), tgt, ref_end=TRAIN_END)
    covs = D.SPEC[tgt]["covs"]

    reb = pd.read_parquet(BASE / "cs1000/out/rebal.parquet")
    reb["date"] = pd.to_datetime(reb["date"])
    reb_dates = np.array(sorted(reb["date"].unique()))

    def universe(d):
        prior = reb_dates[reb_dates <= np.datetime64(d)]
        if len(prior) == 0:
            return set()
        return set(reb[reb["date"] == prior[-1]]["code"])

    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    marks = dates[(dates >= pd.Timestamp(T_LO)) & (dates <= pd.Timestamp(T_HI))][::STRIDE]
    if a.max_dates:
        marks = marks[:a.max_dates]
    say(f"[data] {len(df):,} 行 / {df['prod'].nunique()} 只；决策日 {len(marks)} 个")

    per = {}
    for p, g in df.groupby("prod"):
        g = g.sort_values("date")
        per[p] = dict(y=g["y"].to_numpy(np.float32), c=g[covs].to_numpy(np.float32).T,
                      d=g["date"].to_numpy())
    uni = {d: universe(d) for d in marks}

    outdir = Path(a.outdir) if a.outdir else (BASE / "cs1000" / "out")
    outdir.mkdir(parents=True, exist_ok=True)
    for name in [x.strip() for x in a.models.split(",") if x.strip()]:
        say(f"[model] {name}: {MODELS[name]}")
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=MODELS[name], per_core_batch_size=64,
                                           device="cuda" if torch.cuda.is_available() else "cpu",
                                           cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        ts = time.time()
        rows = []
        for di, d in enumerate(marks):
            U = uni[d]
            codes, X, C, last, sig = [], [], [], [], []
            for p, arr in per.items():
                if p not in U:
                    continue
                idx = np.searchsorted(arr["d"], np.datetime64(d), side="right")
                if idx < CTX:
                    continue
                y = arr["y"][idx - CTX:idx]
                if not np.isfinite(y).all() or y.std() < 1e-6:
                    continue
                codes.append(p)
                X.append(y)
                C.append(arr["c"][:, idx - CTX:idx])
                last.append(arr["y"][idx - 1])
                sig.append(np.std(np.diff(y[-21:])))
            if not codes:
                continue
            X = torch.from_numpy(np.asarray(X, np.float32))
            Cc = torch.from_numpy(np.asarray(C, np.float32))
            if torch.cuda.is_available():
                X, Cc = X.cuda(), Cc.cuda()
            med = []
            with torch.no_grad():
                for i in range(0, len(X), 64):
                    o = net.decode(target=X[i:i + 64].unsqueeze(1), horizon=HOR,
                                   past_only_covariates=Cc[i:i + 64])[:, :1]
                    med.append(o[:, 0, :, 4].float().cpu().numpy())
            med = np.concatenate(med)
            for k, c in enumerate(codes):
                rows.append(dict(date=pd.Timestamp(d), code=c, model=name,
                                 p5=float(med[k, 4]), p10=float(med[k, 9]), p20=float(med[k, 19]),
                                 last=float(last[k]), sigma=float(sig[k])))
            if di % 20 == 0:
                el = time.time() - ts
                say(f"  {name} {di+1}/{len(marks)} {pd.Timestamp(d).date()} n={len(codes)} "
                    f"{el:.0f}s ({(el/(di+1))*1000:.1f}ms/date)")
        P = pd.DataFrame(rows)
        P["slope5"] = P["p5"] - P["last"]
        P["score"] = P["slope5"] / (P["sigma"] * np.sqrt(5))
        P.to_parquet(outdir / f"as_preds_{name}{a.suffix}.parquet")
        say(f"  {name} 完成 {len(P):,} 行，{time.time()-ts:.0f}s")
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    say(f"[done] {time.time()-t0:.0f}s")
    say(json.dumps(dict(marks=len(marks), rows_total=None)))


if __name__ == "__main__":
    main()
