"""给「海龟 CTA」生成 rv15x 的波动预测面板（2026-12-07）。

做法
    ① 用 ft_data7（300 条合约序列、5 协变量、y=log(4 小时已实现波动)）；
    ② 对海龟的每个周频决策日（2026-01-02~2026-11-18，45 个），在每个品种里挑**当天成交量最大的合约**；
    ③ 用微调好的 rv15x 模型（默认 s2）预测未来 16 根的 log-rv 路径 → rv15_hat = exp(路径均值)；
    ④ 同时输出 rv15_now = exp(上下文最后一个 y)，给「预测/当前」比值用。
产出
    tf_leg_lab/out/rv15_s/fc_panel15.csv   date, prod, symbol, rv15_hat, rv15_now, n_bars
用法（云端）
    python3 rv15_panel.py --model model_lora_rv15x_s2
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", os.environ.get("TF3_BASE", "/home/ubuntu/tf3") + "/hf_cache")
import sys
sys.path.insert(0, os.path.join(os.environ.get("TF3_BASE", "/home/ubuntu/tf3"), "finetune_timesfm3", "code"))
BASE = Path(os.environ.get("TF3_BASE", "/home/ubuntu/tf3"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

CTX, HOR = 256, 16
OUT = BASE / "tf_leg_lab" / "out" / "rv15_s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_lora_rv15x_s2")
    ap.add_argument("--start", default="2026-01-02")
    ap.add_argument("--end", default="2026-11-18")
    a = ap.parse_args()

    import ft_data7 as D
    df = D.load_target("rv15x", verbose=True)
    Z = D.zscore(df, "rv15x")
    # 需要成交量：从 futures_15m 补
    v = pd.read_parquet(BASE / "db/tables/futures_15m.parquet", columns=["datetime", "symbol", "volume"])
    v["datetime"] = pd.to_datetime(v["datetime"])
    v["volume"] = v["volume"].fillna(0)
    vd = v.groupby([v["datetime"].dt.normalize(), "symbol"])["volume"].sum().rename("vol").reset_index()
    vd.columns = ["day", "symbol", "vol"]

    Z["symbol"] = Z["prod"].str.split("|").str[-1]
    Z["day"] = Z["date"].dt.normalize()

    days = sorted(Z["day"].unique())
    marks = [d for d in pd.Series(days).groupby(pd.Series(days).dt.to_period("W")).max().tolist()
             if pd.Timestamp(a.start) <= d <= pd.Timestamp(a.end)]
    print(f"[marks] {len(marks)} 个周频决策日", flush=True)

    from timesfm3 import ModelConfig, TimesFM3Evaluator
    net = TimesFM3Evaluator(ModelConfig(checkpoint_path=str(BASE / "finetune_timesfm3" / a.model),
                                       per_core_batch_size=64,
                                       device="cuda" if torch.cuda.is_available() else "cpu",
                                       cache_dir=str(BASE / "hf_cache"))).model
    net.eval()

    covs = D.SPEC["rv15x"]["covs"]
    per = {}
    for p, g in Z.groupby("prod"):
        g = g.sort_values("date").reset_index(drop=True)
        per[p] = dict(y=g["y"].to_numpy(np.float64), c=g[covs].to_numpy(np.float64).T,
                      d=g["date"].to_numpy(), sym=g["symbol"].iloc[0])

    rows = []
    for d in marks:
        # 每个品种选当天成交量最大的合约
        vv = vd[vd["day"] == pd.Timestamp(d)]
        best = vv.sort_values("vol").groupby("symbol").tail(1)
        vol_by_sym = dict(zip(best["symbol"], best["vol"]))
        pick = {}
        for p, arr in per.items():
            s = arr["sym"]
            v0 = vol_by_sym.get(s, 0.0)
            if s not in pick or v0 > pick[s][1]:
                pick[s] = (p, v0)
        codes, X, C = [], [], []
        for s, (p, _) in pick.items():
            arr = per[p]
            i = np.searchsorted(arr["d"], np.datetime64(d), side="right")
            if i < CTX:
                continue
            y = arr["y"][i - CTX:i]
            if not np.isfinite(y).all() or y.std() < 1e-9:
                continue
            codes.append((p, s, float(y[-1])))
            X.append(y)
            C.append(arr["c"][:, i - CTX:i])
        if not codes:
            continue
        X = torch.from_numpy(np.asarray(X, np.float32)).cuda()
        Cc = torch.from_numpy(np.asarray(C, np.float32)).cuda()
        outs = []
        with torch.no_grad():
            for k in range(0, len(X), 64):
                o = net.decode(target=X[k:k + 64].unsqueeze(1), horizon=HOR,
                               past_only_covariates=Cc[k:k + 64])[:, 0, :, :]   # (b,h,9)
                outs.append(o[:, :, 4].float().cpu().numpy())                       # 中位数
        med = np.concatenate(outs)                                                 # (n,h)
        for (p, s, last_y), path in zip(codes, med):
            rows.append(dict(date=pd.Timestamp(d), prod=p.split("|")[0], symbol=s,
                             rv15_hat=float(np.exp(path.mean())),
                             rv15_now=float(np.exp(last_y)), n_bars=HOR))
        print(f"  {pd.Timestamp(d).date()} n={len(codes)}", flush=True)

    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "fc_panel15.csv", index=False, encoding="utf-8-sig")
    print(f"-> {OUT/'fc_panel15.csv'}  {R.shape}  {R['date'].nunique()} 天 / {R['prod'].nunique()} 品种")


if __name__ == "__main__":
    main()
