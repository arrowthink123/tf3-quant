"""一个「看起来合理」的风控规则怎么被判死。

规则：20 日已实现波动 > 1.5× 中位数 → 整体降 30% 杠杆。
判死的办法不是「跑一下看结果」，而是三步：
  1) 它到底触发多少次？
  2) 高波动之后，收益真的更差吗？（方向检验）
  3) 把敞口恒定压到同样的平均水平（公平对照），看「择时」本身贡献了多少？
运行：python examples/03_vol_brake.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from portfolio.rpt import perf
from portfolio.vol_brake import brake_mult, vol_ratio


def main():
    rng = np.random.default_rng(42)
    n = 1500
    # 造一个「波动聚集 + 波动与收益正相关」的收益序列（这正是实盘六腿的样子）
    vol = np.exp(np.cumsum(rng.normal(0, 0.06, n))) * 0.004
    vol = pd.Series(vol).rolling(5, min_periods=1).mean().to_numpy()
    # 关键：让「高波动期」同时是「趋势赚钱期」—— 这正是六腿组合里卖方/趋势的结构，
    # 也是为什么真实数据上「波动高就减仓」会把赚钱的仓位减掉。
    r = pd.Series(1.4 * vol * rng.normal(0, 1, n) + 0.45 * vol,
                  index=pd.bdate_range("2020-01-01", periods=n))

    vr = vol_ratio(r)
    print(f"波动比中位 {vr.median():.2f}，P90 {vr.quantile(.9):.2f}")
    for thr in (1.2, 1.5, 2.0):
        print(f"  > {thr}× 中位数：{int((vr > thr).sum()):4d} 天（{(vr > thr).mean() * 100:.1f}%）")

    fwd = (1 + r).rolling(21).apply(np.prod, raw=True).shift(-21) - 1
    sp = pd.DataFrame({"vr": vr, "f": fwd}).dropna().corr(method="spearman").iloc[0, 1]
    print(f"\n方向检验：Spearman(波动比, 未来 20 日收益) = {sp:+.3f}"
          f"　→ {'刹车方向反了' if sp > 0 else '刹车方向对'}")

    m = brake_mult(vr, 1.5, 0.3)
    base = perf(r)
    braked = perf(r * m)
    flat = perf(r * float(m.mean()))
    print(f"\n{'方案':<22}{'年化':>8}{'回撤':>9}{'Calmar':>8}")
    for nm, p in (("不刹车", base), (f"刹车 1.5×/−30%", braked),
                  (f"同平均敞口 {m.mean():.2f}× 恒定", flat)):
        print(f"{nm:<22}{p['cagr']:>7.2f}%{p['mdd']:>8.2f}%{p['calmar']:>8.2f}")

    print(f"\n结论：刹车 {braked['calmar']:.2f} vs 同平均敞口 {flat['calmar']:.2f} —— "
          f"{'择时是负贡献，唯一的正面作用是少用了敞口' if flat['calmar'] >= braked['calmar'] else '择时有正贡献'}")
    print("真实数据上的完整版（含 5 个阈值 × 2 档收杠杆 × 2 种回升规则）：portfolio/vol_brake.py")


if __name__ == "__main__":
    main()
