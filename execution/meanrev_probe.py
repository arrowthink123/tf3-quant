# -*- coding: utf-8 -*-
"""波动开关 + 短线震荡（均值回复）探针：用实盘 tick 合成 K 线，验证「开关有没有用」。

策略
    震荡：z = (close − MA_N) / STD_N，|z| ≥ z0 时反向开仓（z>0 做空、z<0 做多），
          持有 hold 根后平仓（时间止损），成本 = 价差 + 手续费。
    开关：TimesFM 预测未来 hold 根的分位带宽度 / 价格 = 预期振幅；
          只有 预期振幅 ≥ gate × 成本 才允许交易（否则空仓，不做无效交易）。

要看的三件事
    1) 震荡策略本身（不加开关）净收益是否 > 0；
    2) 加开关后，每笔净收益 / 胜率 / 夏普是否变好（说明开关选对了时段）；
    3) 开关有没有「选择性」：被放行的那批 bar，事后真实振幅是否确实更大。

用法
    .venv\\Scripts\\python.exe -m execution.meanrev_probe --bar-sec 30 --ctx 32 --z 1.5 --hold 3
    .venv\\Scripts\\python.exe -m execution.meanrev_probe --no-gate      # 只跑纯震荡，做对照
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "execution" / "out" / "meanrev"
FEE = 0.0046 / 100
DEFAULT = "au2612,IC2612,IF2612,IH2612,MA701,ru2701,TA703"

sys.path.insert(0, str(ROOT))
from execution.scalp_probe import load_bars  # noqa: E402


def stats(net: np.ndarray) -> dict:
    net = np.asarray(net, dtype=float)
    if len(net) == 0:
        return {"n": 0}
    sd = net.std(ddof=1) if len(net) > 1 else 0.0
    return {"n": int(len(net)), "mean_pct": float(net.mean() * 100),
            "win": float((net > 0).mean()),
            "t": float(net.mean() / sd * np.sqrt(len(net))) if sd else 0.0,
            "sum_pct": float(net.sum() * 100)}


def probe_inst(inst: str, bars: pd.DataFrame, ctx: int, hold: int, z0: float,
               use_gate: bool, gate_k: float, bar_sec: int) -> dict:
    import tf3lib
    closes = bars["close"].values.astype(float)
    n = len(closes)
    ma_n = 20
    s = pd.Series(closes)
    ma = s.rolling(ma_n).mean().values
    sd = s.rolling(ma_n).std().values
    z = np.where(sd > 0, (closes - ma) / sd, 0.0)
    spread = bars["spread"].astype(float).fillna(0).values
    seg = bars["seg"].values

    origins = [i for i in range(max(ma_n, ctx), n - hold) if seg[i] == seg[i - hold] and abs(z[i]) >= z0]
    if not origins:
        return {"inst": inst, "n": 0, "note": f"没有满足 |z|≥{z0} 的时点"}

    # TimesFM 预测未来 hold 根的区间带宽度（只在需要时跑）
    band = {}
    if use_gate:
        model = tf3lib.get_model()
        ctxs = [closes[i - ctx:i].astype(np.float32) for i in origins]
        _, los, his = tf3lib.predict(model, ctxs, horizon=hold)
        for k, i in enumerate(origins):
            lo = float(np.asarray(los[k]).ravel()[-1])
            hi = float(np.asarray(his[k]).ravel()[-1])
            band[i] = max(0.0, (hi - lo) / closes[i])

    rows = []
    for i in origins:
        entry, exit_ = closes[i], closes[i + hold]
        direction = -1.0 if z[i] > 0 else 1.0          # 震荡：反向
        gross = direction * (exit_ / entry - 1)
        cost = float(spread[i]) / entry + FEE
        net = gross - cost
        fut_amp = (np.max(closes[i + 1:i + hold + 1]) - np.min(closes[i + 1:i + hold + 1])) / entry
        rows.append({"t": str(bars.index[i]), "z": float(z[i]), "dir": direction,
                     "gross": gross, "cost": cost, "net": net, "fut_amp": fut_amp,
                     "band": band.get(i), "pass": (not use_gate) or (band.get(i, 0) >= gate_k * cost)})
    df = pd.DataFrame(rows)
    out = {"inst": inst, "price": float(closes[-1]), "bars": len(bars),
           "spread_pts": float(np.median(spread)), "trades": len(df),
           "all": stats(df["net"].values),
           "gross": stats(df["gross"].values)}
    if use_gate:
        g = df[df["pass"]]
        out["gated"] = stats(g["net"].values)
        out["gate_pass_rate"] = float(len(g) / len(df))
        if len(g) >= 5 and len(df) - len(g) >= 5:
            out["amp_pass"] = float(g["fut_amp"].mean() * 100)
            out["amp_fail"] = float(df[~df["pass"]]["fut_amp"].mean() * 100)
            out["band_rho"] = float(pd.Series(df["band"]).rank().corr(pd.Series(df["fut_amp"]).rank())) \
                if df["band"].notna().all() else None
    out["rows"] = df.tail(5).to_dict("records")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="meanrev_probe")
    ap.add_argument("--inst", default=DEFAULT)
    ap.add_argument("--bar-sec", type=int, default=30)
    ap.add_argument("--ctx", type=int, default=32)
    ap.add_argument("--hold", type=int, default=3)
    ap.add_argument("--z", type=float, default=1.5)
    ap.add_argument("--gate", type=float, default=2.0, help="预期振幅 ≥ gate × 成本 才交易")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    use_gate = not a.no_gate
    res = {"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "bar_sec": a.bar_sec,
           "ctx": a.ctx, "hold": a.hold, "z0": a.z, "gate": a.gate, "items": []}
    print(f"波动开关 + 震荡探针 · {a.bar_sec}s K 线 · z≥{a.z} · 持有 {a.hold} 根 · "
          f"开关={'开(≥%.1f×成本)' % a.gate if use_gate else '关'}\n")
    pooled_all, pooled_gate = [], []
    for inst in [x.strip() for x in a.inst.split(",") if x.strip()]:
        bars = load_bars(inst, a.bar_sec)
        if len(bars) < 40:
            print(f"{inst}: 只有 {len(bars)} 根，跳过")
            continue
        r = probe_inst(inst, bars, a.ctx, a.hold, a.z, use_gate, a.gate, a.bar_sec)
        res["items"].append(r)
        if not r.get("trades"):
            print(f"{inst}: {r.get('note') or '无样本'}")
            continue
        A = r["all"]
        line = (f"{inst:8s} 价差 {r['spread_pts']:>8.2f} 点 | 交易 {A['n']:>3d} 次 | "
                f"毛 {r['gross']['mean_pct']:+.4f}% | 净 {A['mean_pct']:+.4f}%/次 "
                f"(胜率 {A['win']*100:.0f}%, t={A['t']:+.2f})")
        if use_gate and "gated" in r:
            G = r["gated"]
            line += (f"\n         开关放行 {r['gate_pass_rate']*100:>4.0f}% → {G['n']:>3d} 次 | "
                     f"净 {G['mean_pct']:+.4f}%/次 (胜率 {G['win']*100:.0f}%, t={G['t']:+.2f})")
            if "amp_pass" in r:
                line += (f"\n         选择性：放行组真实振幅 {r['amp_pass']:.3f}% vs 拦截组 {r['amp_fail']:.3f}%"
                         f"（ρ={r.get('band_rho'):+.2f}）" if r.get("band_rho") is not None else "")
        print(line)
        # 汇池
        pooled_all.append(pd.DataFrame([{"net": A["mean_pct"] / 100}] * A["n"]))
        if use_gate and r.get("gated", {}).get("n"):
            pooled_gate.append(G["mean_pct"] / 100 * 0 + 0)  # 占位，下面用逐笔重算

    p = OUT / f"{pd.Timestamp.now():%Y%m%d_%H%M}_{a.bar_sec}s.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 {p}")
    print("判读：① 纯震荡净收益 >0 才有底子；② 开关放行后净收益明显变好 → 开关有用；\n"
          "      ③ 放行组真实振幅 > 拦截组 → 开关真的有选择性。样本 <100 次都只能当参考。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
