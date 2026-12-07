"""生成「每日」波动预测面板（给日内策略 + 隔夜缩放用），2026-12-07。

对每条合约序列、每个交易日 d：用 d 之前的 256 根 15 分钟 bar 预测未来 16 根的 log-rv 路径
→ rv_hat = exp(路径均值)（每-bar 波动），同时给出 rv_now = exp(上下文最后一根)。
两个模型都跑：base（零样本）/ model_lora_rv15x_s2（本次微调）。

产出 tf_leg_lab/out/rv15_s/fc_daily_<tag>.csv   date, prod, symbol, rv_hat, rv_now
用法（云端） python3 rv15_daily.py --models base,model_lora_rv15x_s2 --start 2026-08-01 --end 2026-12-06
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BASE = Path(os.environ.get("TF3_BASE", "/home/ubuntu/tf3"))
os.environ.setdefault("HF_HOME", str(BASE / "hf_cache"))
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

CTX, HOR = 256, 16
OUT = BASE / "tf_leg_lab" / "out" / "rv15_s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="base,model_lora_rv15x_s2")
    ap.add_argument("--start", default="2026-08-01")
    ap.add_argument("--end", default="2026-12-06")
    ap.add_argument("--per-batch", type=int, default=128)
    a = ap.parse_args()

    import ft_data7 as D
    df = D.load_target("rv15x", verbose=True)
    Z = D.zscore(df, "rv15x")
    Z["symbol"] = Z["prod"].str.split("|").str[-1]
    covs = D.SPEC["rv15x"]["covs"]

    lo, hi = pd.Timestamp(a.start), pd.Timestamp(a.end)
    per = {}
    for p, g in Z.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        per[p] = dict(y=g["y"].to_numpy(np.float64), c=g[covs].to_numpy(np.float64).T,
                      d=g["date"].to_numpy(), sym=str(g["symbol"].iloc[0]))

    from timesfm3 import ModelConfig, TimesFM3Evaluator
    for tag in a.models.split(","):
        ck = str(BASE / "finetune_timesfm3" / tag) if tag != "base" else "google/timesfm-3.0-pytorch"
        net = TimesFM3Evaluator(ModelConfig(checkpoint_path=ck, per_core_batch_size=64,
                                           device="cuda", cache_dir=str(BASE / "hf_cache"))).model
        net.eval()
        rows = []
        for p, arr in per.items():
            dts = pd.DatetimeIndex(arr["d"])
            days = pd.DatetimeIndex(sorted(set(dts.normalize())))
            days = days[(days >= lo) & (days <= hi)]
            for d in days:
                i = np.searchsorted(arr["d"], np.datetime64(d), side="right")
                if i < CTX:
                    continue
                y = arr["y"][i - CTX:i]
                if not np.isfinite(y).all() or y.std() < 1e-9:
                    continue
                rows.append((p, arr["sym"], pd.Timestamp(d), float(y[-1])))
        if not rows:
            print(f"[{tag}] 无窗口"); continue
        P = pd.DataFrame(rows, columns=["prod", "symbol", "date", "last_y"])
        print(f"[{tag}] {len(P)} 个窗口 / {P['prod'].nunique()} 序列", flush=True)
        outs = []
        for k in range(0, len(P), a.per_batch):
            chunk = P.iloc[k:k + a.per_batch]
            X, C = [], []
            for _, r in chunk.iterrows():
                arr = per[r["prod"]]
                i = np.searchsorted(arr["d"], np.datetime64(r["date"]), side="right")
                X.append(arr["y"][i - CTX:i]); C.append(arr["c"][:, i - CTX:i])
            X = torch.from_numpy(np.asarray(X, np.float32)).cuda()
            Cc = torch.from_numpy(np.asarray(C, np.float32)).cuda()
            with torch.no_grad():
                o = net.decode(target=X.unsqueeze(1), horizon=HOR, past_only_covariates=Cc)[:, 0, :, :]
            outs.append(o[:, :, 4].float().cpu().numpy())
            if k % (a.per_batch * 20) == 0:
                print(f"  {k}/{len(P)}", flush=True)
        med = np.concatenate(outs)
        P["rv_hat"] = np.exp(med.mean(axis=1))
        P["rv_now"] = np.exp(P["last_y"])
        nm = "base" if tag == "base" else tag.replace("model_lora_rv15x_", "")
        P[["date", "prod", "symbol", "rv_hat", "rv_now"]].to_csv(
            OUT / f"fc_daily_{nm}.csv", index=False, encoding="utf-8-sig")
        print(f"-> {OUT/f'fc_daily_{nm}.csv'} {len(P)} 行")


if __name__ == "__main__":
    main()
