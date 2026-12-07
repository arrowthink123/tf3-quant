"""用 `execution/out/sleeves_base.pkl`（db 现算）重建卖方腿 sv，并延长到 11-27。

口径与 `portfolio/data.py` 完全一致：
    R = daily / caps；只取 9 个卖方 sleeve；W（final_system.pkl）按日归一；
    sv = Σ (w_i × R_i) × 1e7

输出
    portfolio/out/sv_db.parquet     sv_research / sv_exec / sv_exec_scaled
    portfolio/out/sv_db.json        与旧 sv / sv_exec 的对账

说明
    * 新引擎是「tf3 db 版」，与 qiquan 研究 pkl 逐 sleeve corr ~0.75~0.82，
      不是逐日一致；exec 口径与旧 paper_c1 差得更多（corr ~0.41）。
    * 因此组合延长用 `sv_exec_scaled`：按重叠段的日波动比例缩放，保持与旧账本同一风险尺度。
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "portfolio" / "out"
SHORT = {"S1", "S2", "S3", "S4", "S11", "S12", "S15", "S18", "S21"}
EQ = 1e7


def stat(s: pd.Series) -> dict:
    s = s.dropna(); nav = (1 + s / EQ).cumprod()
    ann = nav.iloc[-1] ** (244 / len(s)) - 1
    dd = (nav / nav.cummax() - 1).min()
    return {"annual": round(float(ann) * 100, 2), "mdd": round(float(dd) * 100, 2),
            "calmar": round(float(ann / abs(dd)), 2) if dd < 0 else None,
            "days": int(len(s))}


def build(cal: str) -> pd.Series:
    o = pickle.load(open(ROOT / "execution" / "out" / "sleeves_base.pkl", "rb"))[cal]
    W = pickle.load(open(ROOT / "integrated" / "out" / "final_system.pkl", "rb"))["W"]
    d, caps = o["daily"], o["caps"]
    Wa = W.reindex(d.index, method="ffill").fillna(0.0)
    R = d.div(caps.reindex(d.columns), axis=1).fillna(0.0)
    cols = [c for c in d.columns if c.split("|")[1].split(" ")[0] in SHORT]
    sub = Wa.reindex(columns=cols).fillna(0.0)
    sw = sub.div(sub.sum(axis=1), axis=0).fillna(0.0)
    return (sw * R[cols]).sum(axis=1) * EQ


def main() -> None:
    sv_r = build("research")
    sv_e = build("exec")
    old = pd.read_csv(ROOT / "portfolio" / "out" / "daily.csv", parse_dates=["date"]).set_index("date")

    res = {"range": [str(sv_e.index.min().date()), str(sv_e.index.max().date())]}
    for name, ser, oldcol in (("research", sv_r, "sv"), ("exec", sv_e, "sv_exec")):
        x = old[oldcol].dropna()
        y = ser.reindex(x.index)
        k = x.notna() & y.notna()
        res[name] = {"stat_new": stat(ser), "stat_old": stat(x), "stat_new_on_overlap": stat(y[k]),
                     "corr_old": round(float(x[k].corr(y[k])), 4),
                     "vol_ratio": round(float(x[k].std() / y[k].std()), 4)}

    scale = res["exec"]["vol_ratio"]
    sv_scaled = sv_e * scale
    out = pd.DataFrame({"sv_research": sv_r, "sv_exec": sv_e, "sv_exec_scaled": sv_scaled})
    out.index.name = "date"
    out.to_parquet(OUT / "sv_db.parquet")
    res["exec_scaled"] = {"scale": scale, "stat": stat(sv_scaled),
                          "last60_vol_ratio": round(float(
                              old["sv_exec"].iloc[-60:].std() / sv_e.iloc[-60:].std()), 4)}
    (OUT / "sv_db.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"-> {OUT / 'sv_db.parquet'}  {out.index.min().date()} ~ {out.index.max().date()}")


if __name__ == "__main__":
    main()
