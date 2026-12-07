"""腿收益的统一加载器（**唯一入口**，避免各处各自拼表拼出对齐错误）。

为什么需要它
    2026-11-20 曾出现一次对齐事故：把 legs4(985 天) 与趋势腿(1007 天) 拼在一起
    并 fillna(0)，多出的 22 个"某腿没有数据"的日期被当成 0 收益，
    于是低波动腿的波动被低估 → 逆波动配权给它过高权重 → Calmar 从 2.5 虚增到 4.8。
    本模块强制用 `legs4` 的交易日做基准（它是最短的、最"真"的一腿），
    任何腿缺数据就**报错**而不是填 0。

口径
    sv / arb / cs : portfolio/out/legs4.parquet
    bond          : portfolio/out/legs5.parquet
    fut           : portfolio/out/fut_close.parquet 的 ret（**收盘价口径**）
    fut_pub       : 同文件的 ret_settle（结算价口径 = 现行实盘用的那条）

用法
    from portfolio.leg_returns import load
    L, meta = load("2022-08-31", "2026-10-30")
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "portfolio" / "out"


def load(start: str = "2022-08-31", end: str = "2026-10-30", verbose: bool = True,
         extra: list[str] | None = None):
    l4 = pd.read_parquet(OUT / "legs4.parquet")
    l5 = pd.read_parquet(OUT / "legs5.parquet")
    fc = pd.read_parquet(OUT / "fut_close.parquet")     # 可能比 legs4 多几天

    base = l4.index.intersection(l5.index).sort_values()
    base = base[(base >= pd.Timestamp(start)) & (base <= pd.Timestamp(end))]

    d = pd.DataFrame({
        "sv": l4["sv"].reindex(base),
        "arb": l4["arb"].reindex(base),
        "cs": l4["cs"].reindex(base),
        "bond": l5["bond"].reindex(base),
        "fut": fc["ret"].reindex(base),
        "fut_pub": fc["ret_settle"].reindex(base),
    })
    # v4 新增腿（因子腿 / 模型腿）：从 v4/out/legs/all_legs.parquet 取，仍然严格对齐
    if extra:
        v4p = Path("D:/tf3/v4/out/legs/all_legs.parquet")
        V = pd.read_parquet(v4p)
        V.index = pd.to_datetime(V.index)
        for k in extra:
            if k not in V.columns:
                raise KeyError(f"v4 腿 {k} 不存在于 {v4p}；先跑 v4.lab.13_model_legs")
            d[k] = V[k].reindex(base)
    bad = d.isna().sum()
    if bad.any():
        raise ValueError(f"这些腿在基准交易日上缺数据，禁止填 0：\n{bad[bad > 0]}\n"
                         f"基准区间 {base.min().date()}~{base.max().date()}，共 {len(base)} 天")
    meta = {"start": str(base.min().date()), "end": str(base.max().date()), "days": len(base),
            "dropped_from_fut": int(len(fc) - len(fc.reindex(base))),
            "note": "基准 = legs4∩legs5 的交易日；趋势腿多出的日期被丢弃（不做前向填充）"}
    if verbose:
        print(f"[leg_returns] {meta['start']} → {meta['end']}，{meta['days']} 个交易日；"
              f"趋势腿丢弃 {meta['dropped_from_fut']} 个非共同交易日")
    return d, meta


if __name__ == "__main__":
    L, m = load()
    print(L.tail(3).round(6).to_string())
    print(m)
