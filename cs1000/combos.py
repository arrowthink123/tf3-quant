"""把已有信号组合起来（不跑模型）：z 加权合成 → IC + 回测（含缓冲带）。

组件：TimesFM(模型, 52 期) / rev5 / rev20 / vol60 / maxret20
用法：python -m cs1000.combos
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cs1000 import improve
from cs1000.backtest_official import load

BASE = Path(__file__).resolve().parents[1] / "cs1000"
OUT = BASE / "out"
SC = OUT / "scores"

SRC = {"model": SC, "rev5": OUT / "scores_rev5", "rev20": OUT / "scores_rev20",
       "vol60": OUT / "scores_vol60", "maxret20": OUT / "scores_maxret20"}

COMBOS = {
    # tag: {component: weight}
    "m1_rv5_1": {"model": 1, "rev5": 1},
    "m1_rv5_2": {"model": 1, "rev5": 2},
    "m1_vol60_1": {"model": 1, "vol60": 1},
    "m1_vol60_2": {"model": 1, "vol60": 2},
    "rv5_1_vol60_1": {"rev5": 1, "vol60": 1},
    "m1_rv5_1_vol60_1": {"model": 1, "rev5": 1, "vol60": 1},
    "m1_rv20_1": {"model": 1, "rev20": 1},
    "m2_rv5_1": {"model": 2, "rev5": 1},
}


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std() + 1e-12)


def build(tag: str, parts: dict) -> Path:
    outdir = OUT / f"scores_c_{tag}"
    outdir.mkdir(exist_ok=True)
    dates = [p.stem for p in (SC).glob("*.parquet")]
    for d in dates:
        frames = {}
        for k in parts:
            f = SRC[k] / f"{d}.parquet"
            if not f.exists():
                frames = {}
                break
            frames[k] = pd.read_parquet(f).set_index("code")["score"]
        if not frames:
            continue
        df = pd.DataFrame(frames)
        df = df.dropna()
        if len(df) < 100:
            continue
        sc = sum(w * z(df[k]) for k, w in parts.items())
        pd.DataFrame({"code": sc.index, "score": sc.values}).to_parquet(
            outdir / f"{d}.parquet", index=False)
    return outdir


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    res = {}
    for tag, parts in COMBOS.items():
        sdir = build(tag, parts)
        for buf in (None, 0.7):
            r = improve.run(score_dir=sdir, buffer=buf)
            h = r["hedged"]
            key = f"{tag}{'_buf70' if buf else ''}"
            res[key] = {"parts": parts, "buffer": buf,
                        "annual": h["annual"], "mdd": h["mdd"],
                        "sharpe": h["sharpe"], "calmar": h["calmar"],
                        "turnover": r["turnover_on_rebal"]}
            print(f"{key:22s} 年化 {h['annual']*100:6.2f}% 回撤 {h['mdd']*100:6.2f}% "
                  f"Sharpe {h['sharpe']:5.2f} Calmar {h['calmar']:5.2f} "
                  f"换手 {r['turnover_on_rebal']*100:3.0f}%")
    # 单指标 + 缓冲带（对照）
    for name in ["rev5", "vol60", "rev20"]:
        for buf in (0.7, 0.8):
            r = improve.run(score_dir=OUT / f"scores_{name}", buffer=buf)
            h = r["hedged"]
            key = f"{name}_buf{int(buf*100)}"
            res[key] = {"parts": {name: 1}, "buffer": buf, "annual": h["annual"],
                        "mdd": h["mdd"], "sharpe": h["sharpe"],
                        "calmar": h["calmar"], "turnover": r["turnover_on_rebal"]}
            print(f"{key:22s} 年化 {h['annual']*100:6.2f}% 回撤 {h['mdd']*100:6.2f}% "
                  f"Sharpe {h['sharpe']:5.2f} Calmar {h['calmar']:5.2f} "
                  f"换手 {r['turnover_on_rebal']*100:3.0f}%")
    (OUT / "eval_combos.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    print("->", OUT / "eval_combos.json")


if __name__ == "__main__":
    main()
