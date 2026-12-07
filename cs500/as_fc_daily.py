"""**逐日** TimesFM 预测（中证500 / 中证1000 通用）：网格 2024-07-01~2026-11-18，每个交易日一次。

与 `tf_leg_lab/as_fc.py` 的区别
    · 决策日从「每 5 个交易日」改成 **每个交易日**（stride=1）；
    · 股票池可选：
        cq500  —— cs500/out/rebal500_proxy.parquet（市值排名 301~800 的时点代理）
        cq1000 —— cs1000/out/rebal.parquet（官方时点成分）
    · 分数输出两套：`score`（斜率 / σ√5，风险调整）与 `slope`（原始斜率，纯方向）。

用法（云端）
    python3 as_fc_daily.py --universe cq500  --models base,ftasl2 --outdir cs500/out
    python3 as_fc_daily.py --universe cq1000 --models ftasl2        --outdir cs1000/out
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])) + "/hf_cache")
BASE = Path(os.environ.get("TF3_BASE", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(BASE / "finetune_timesfm3" / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

CTX, HOR = 256, 32
TRAIN_END = "2023-12-31"
T_LO, T_HI = "2024-07-01", "2026-11-18"
MODELS = {"base": "google/timesfm-3.0-pytorch",
          "ftasl2": str(BASE / "finetune_timesfm3" / "model_lora_asl_tuned"),
          "ftasl": str(BASE / "finetune_timesfm3" / "model_lora_asl")}
UNIV = {"cq500": BASE / "cs500/out/rebal500_proxy.parquet",
        "cq300": BASE / "cs500/out/rebal300_proxy.parquet",
        "cq1000": BASE / "cs1000/out/rebal.parquet"}


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="cq500", choices=list(UNIV))
    ap.add_argument("--models", default="base,ftasl2")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--max-dates", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    torch.set_num_threads(8)
    t0 = time.time()
    import ft_data6 as D
    df = D.zscore(D.load_target("asl"), "asl", ref_end=TRAIN_END)
    covs = D.SPEC["asl"]["covs"]

    U = pd.read_parquet(UNIV[a.universe])
    U["date"] = pd.to_datetime(U["date"])
    U["code"] = U["code"].astype(str)
    udates = np.array(sorted(U["date"].unique()))

    def universe(d):
        prior = udates[udates <= np.datetime64(d)]
        if len(prior) == 0:
            return set()
        return set(U.loc[U["date"] == prior[-1], "code"])

    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    marks = dates[(dates >= pd.Timestamp(T_LO)) & (dates <= pd.Timestamp(T_HI))]
    if a.max_dates:
        marks = marks[:a.max_dates]
    say(f"[data] {len(df):,} 行 / {df['prod'].nunique()} 只；决策日 **{len(marks)}** 个（逐日）")

    per = {}
    for p, g in df.groupby("prod"):
        g = g.sort_values("date")
        per[p] = dict(y=g["y"].to_numpy(np.float32), c=g[covs].to_numpy(np.float32).T,
                      d=g["date"].to_numpy())
    uni = {d: universe(d) for d in marks}
    say(f"[univ] {a.universe}：每日平均 {np.mean([len(v) for v in uni.values()]):.0f} 只")

    outdir = Path(a.outdir) if a.outdir else (BASE / "cs500" / "out")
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
            Ub = uni[d]
            codes, X, C, last, sig = [], [], [], [], []
            for p, arr in per.items():
                if p not in Ub:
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
            if len(codes) < 50:
                continue
            X = torch.from_numpy(np.asarray(X, np.float32))
            Cc = torch.from_numpy(np.asarray(C, np.float32))
            if torch.cuda.is_available():
                X, Cc = X.cuda(), Cc.cuda()
            med = []
            with torch.no_grad():
                for i in range(0, len(X), a.batch):
                    o = net.decode(target=X[i:i + a.batch].unsqueeze(1), horizon=HOR,
                                   past_only_covariates=Cc[i:i + a.batch])[:, :1]
                    med.append(o[:, 0, :, 4].float().cpu().numpy())
            med = np.concatenate(med)
            for k, c in enumerate(codes):
                rows.append(dict(date=pd.Timestamp(d), code=c, model=name,
                                 p5=float(med[k, 4]), p10=float(med[k, 9]), p20=float(med[k, 19]),
                                 last=float(last[k]), sigma=float(sig[k])))
            if di % 40 == 0:
                el = time.time() - ts
                say(f"  {name} {di + 1}/{len(marks)} {pd.Timestamp(d).date()} n={len(codes)} "
                    f"{el:.0f}s ({(el / (di + 1)) * 1000:.0f}ms/date)")
        P = pd.DataFrame(rows)
        P["slope"] = P["p5"] - P["last"]
        P["score"] = P["slope"] / (P["sigma"] * np.sqrt(5))
        f = outdir / f"as_preds_{name}_{a.universe}.parquet"
        P.to_parquet(f, index=False)
        say(f"  {name} 完成 {len(P):,} 行 / {P['date'].nunique()} 天 → {f.name}  {time.time() - ts:.0f}s")
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    say(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
