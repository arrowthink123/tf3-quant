"""期权策略用的「日频」波动预测面板（2026 全年，逐日标记）：零样本 vs 微调 rvD。

期权卖方/套利每天都要决策（新到期日、止损、减仓），所以不能只用周频面板。

* 数据：ft_data3.load_daily()（main_close 87 品种，y=log rv20）
* 品种：opt_front 里有期权报价的商品（53 个）+ IF/IM/IH（股指期权套利的标的）
* 标记：2026-01-02 ~ 2026-11-18 每个交易日
* 输出：out/opt_fc_daily.parquet（date, prod, model, h5/h10/h20, lo20/hi20, now）

用法：
  本地/云端同一条命令：
    python opt_fc_daily.py                 # 全年
    python opt_fc_daily.py --max-dates 3   # 只跑前 3 天（测速）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])) + "/hf_cache" if os.name != "nt" else str(Path(__file__).resolve().parents[1] / "hf_cache"))
BASE = Path(os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])))
CODE = BASE / "finetune_timesfm3" / "code"
sys.path.insert(0, str(CODE))

import numpy as np
import pandas as pd
import torch

CTX, HOR = 256, 32
TRAIN_END = "2025-12-31"
START, END = "2026-01-02", "2026-11-18"
MODELS = {"base": "google/timesfm-3.0-pytorch",
          "ft": str(BASE / "finetune_timesfm3" / "model_local_rvD_d87")}
if os.name != "nt":      # 云端用训练产出的模型目录
    MODELS["ft"] = str(BASE / "finetune_timesfm3" / "model_lora_rvD_d87")


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dates", type=int, default=0)
    ap.add_argument("--models", default="base,ft")
    ap.add_argument("--out", default="opt_fc_daily.parquet")
    a = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    import ft_data3 as D
    df = D.zscore(D.load_target("rvD"), "rvD", ref_end=TRAIN_END)
    covs = D.SPEC["rvD"]["covs"]

    opt = pd.read_parquet(BASE / "db/tables/opt_front.parquet", columns=["date", "prod"])
    prods = set(opt["prod"].astype(str).str.upper().unique()) | {"IF", "IM", "IH"}
    prods = sorted(prods & set(df["prod"].unique()))
    df = df[df["prod"].isin(prods)]
    say(f"[data] {len(df):,} 行 / {len(prods)} 品种（期权池）")

    dates = pd.DatetimeIndex(sorted(pd.to_datetime(df["date"]).unique()))
    dates = dates[(dates >= pd.Timestamp(START)) & (dates <= pd.Timestamp(END))]
    if a.max_dates:
        dates = dates[:a.max_dates]
    say(f"[date] {len(dates)} 个交易日")

    per = {}
    for p, g in df.groupby("prod"):
        g = g.sort_values("date")
        per[p] = dict(y=g["y"].to_numpy(np.float32), c=g[covs].to_numpy(np.float32).T,
                      d=g["date"].to_numpy())

    rows = []
    for name in [x.strip() for x in a.models.split(",") if x.strip()]:
        ckpt = MODELS[name]
        say(f"[model] {name}: {ckpt}")
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=ckpt, per_core_batch_size=32,
                                           device="cuda" if torch.cuda.is_available() else "cpu",
                                           cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        ts = time.time()
        for di, d in enumerate(dates):
            prods_d, X, C, now = [], [], [], []
            for p, arr in per.items():
                idx = np.searchsorted(arr["d"], np.datetime64(pd.Timestamp(d)), side="right")
                if idx < CTX:
                    continue
                prods_d.append(p)
                X.append(arr["y"][idx - CTX:idx])
                C.append(arr["c"][:, idx - CTX:idx])
                now.append(arr["y"][idx - 1])
            if not prods_d:
                continue
            X = torch.from_numpy(np.asarray(X, np.float32))
            Cc = torch.from_numpy(np.asarray(C, np.float32))
            if torch.cuda.is_available():
                X, Cc = X.cuda(), Cc.cuda()
            med, lo, hi = [], [], []
            with torch.no_grad():
                for i in range(0, len(X), 32):
                    o = net.decode(target=X[i:i + 32].unsqueeze(1), horizon=HOR,
                                   past_only_covariates=Cc[i:i + 32])[:, :1].float().cpu().numpy()
                    med.append(o[:, 0, :, 4]); lo.append(o[:, 0, :, 0]); hi.append(o[:, 0, :, 8])
            med, lo, hi = np.concatenate(med), np.concatenate(lo), np.concatenate(hi)
            for k, p in enumerate(prods_d):
                rows.append(dict(date=pd.Timestamp(d), prod=p, model=name,
                                 h5=float(med[k, 4]), h10=float(med[k, 9]), h20=float(med[k, 19]),
                                 lo20=float(lo[k, 19]), hi20=float(hi[k, 19]), now=float(now[k])))
            if di % 20 == 0:
                el = time.time() - ts
                say(f"  {name} {di+1}/{len(dates)} {pd.Timestamp(d).date()} n={len(prods_d)} "
                    f"{el:.0f}s ({el/max(di+1,1):.2f}s/date)")
        say(f"  {name} 完成 {time.time()-ts:.0f}s")
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    P = pd.DataFrame(rows)
    P["rv5"] = np.exp(P["h5"]) * np.sqrt(252)
    P["rv10"] = np.exp(P["h10"]) * np.sqrt(252)
    P["rv20"] = np.exp(P["h20"]) * np.sqrt(252)
    P["rv_now"] = np.exp(P["now"]) * np.sqrt(252)
    P.to_parquet(BASE / "tf_leg_lab" / "out" / a.out if os.name == "nt" else BASE / "opt_fc_daily.parquet")
    say(f"[done] {len(P):,} 行，用时 {time.time()-t0:.0f}s")
    say(json.dumps(dict(n_rows=len(P), n_dates=len(dates), devices=str(torch.cuda.is_available()),
                        seconds=round(time.time() - t0, 1)), ensure_ascii=False))


if __name__ == "__main__":
    main()
