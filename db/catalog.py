"""生成品种/字段清单（db/品种清单.md）。

    python catalog.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from dbconfig import DB, TABLES, say

T = TABLES


def fmt_date(x):
    return "" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float) and np.isnan(v):
                cells.append("")
            elif isinstance(v, (pd.Timestamp,)):
                cells.append(fmt_date(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build() -> pd.DataFrame:
    F = pd.read_parquet(T / "futures_daily.parquet",
                        columns=["date", "prod", "contract", "exchange", "oi", "volume"])
    O = pd.read_parquet(T / "options_daily.parquet",
                        columns=["date", "prod", "contract", "exchange", "iv", "oi",
                                 "delta", "yyyymm"])
    M = pd.read_parquet(T / "main_adj.parquet", columns=["date", "prod", "pick"])
    P = pd.read_parquet(T / "products.parquet")

    f = F.groupby("prod").agg(
        fut_start=("date", "min"), fut_end=("date", "max"),
        fut_days=("date", "nunique"), fut_contracts=("contract", "nunique"),
        fut_oi=("oi", lambda s: s.notna().mean()))
    o = O.groupby("prod").agg(
        opt_start=("date", "min"), opt_end=("date", "max"),
        opt_days=("date", "nunique"), opt_expiries=("yyyymm", "nunique"),
        opt_contracts=("contract", "nunique"),
        iv_ok=("iv", lambda s: s.notna().mean()),
        opt_oi=("oi", lambda s: s.notna().mean()),
        opt_delta=("delta", lambda s: s.notna().mean()))
    m = M.groupby("prod").agg(main_start=("date", "min"),
                              main_end=("date", "max"),
                              main_days=("date", "nunique"),
                              main_src=("pick", lambda s: s.value_counts().index[0]))

    A = f.join(o, how="outer").join(m, how="outer").join(
        P.set_index("prod")[["exchange", "name", "mult"]], how="left").reset_index()
    A = A.rename(columns={"index": "prod"})
    A["type"] = np.select(
        [A.fut_days.notna() & A.opt_days.notna(),
         A.opt_days.notna() & A.fut_days.isna() & A.main_days.notna(),
         A.opt_days.notna() & A.fut_days.isna() & A.main_days.isna(),
         A.fut_days.notna() & A.opt_days.isna()],
        ["期货+期权", "主连+期权", "仅期权", "仅期货"], default="仅主连")
    for c in ("fut_oi", "iv_ok", "opt_oi", "opt_delta"):
        A[c] = (A[c] * 100).round(0)
    A = A.sort_values(["exchange", "prod"]).reset_index(drop=True)
    A.to_parquet(T / "catalog.parquet", index=False)
    return A


def fields() -> pd.DataFrame:
    rows = []
    for p in sorted(T.glob("*.parquet")):
        if p.stem in ("coverage", "catalog"):
            continue
        cols = list(pd.read_parquet(p).columns)
        rows.append(dict(table=p.stem, n_cols=len(cols), columns=", ".join(cols)))
    return pd.DataFrame(rows)


def main() -> None:
    A = build()
    fld = fields()

    n_all = len(A)
    cnt = A["type"].value_counts()
    both = A[A["type"] == "期货+期权"]
    fonl = A[A["type"] == "仅期货"]
    oonl = A[A["type"] == "仅期权"]

    # 主表：压缩列
    show = A[["prod", "name", "exchange", "type", "fut_start", "fut_end",
              "fut_days", "fut_contracts", "main_start", "main_end",
              "opt_start", "opt_end", "opt_days", "opt_expiries", "iv_ok"]].copy()
    show = show.rename(columns={"prod": "代码", "name": "名称", "exchange": "交易所",
                                "type": "类型", "fut_start": "逐合约起",
                                "fut_end": "逐合约止", "fut_days": "期货天数",
                                "fut_contracts": "合约数", "main_start": "主连起",
                                "main_end": "主连止", "opt_start": "期权起",
                                "opt_end": "期权止", "opt_days": "期权天数",
                                "opt_expiries": "到期月数", "iv_ok": "IV覆盖%"})
    for c in ("逐合约起", "逐合约止", "主连起", "主连止", "期权起", "期权止"):
        show[c] = show[c].map(fmt_date)
    show = show.astype(object).where(pd.notna(show), "")

    md_txt = [f"# 品种 / 字段清单（生成 {time.strftime('%Y-%m-%d %H:%M')}）\n",
              "## 1. 总览\n",
              f"- 品种总数：**{n_all}**",
              f"- 期货 + 期权都有：**{len(both)}**",
              f"- 只有期货：**{len(fonl)}**",
              f"- 只有期权：**{len(oonl)}**",
              f"- 期货逐合约：**{int(A.fut_days.notna().sum())}** 个品种",
              f"- 期权全链：**{int(A.opt_days.notna().sum())}** 个品种",
              f"- 数据截止：**2026-11-13**\n",
              "## 2. 品种明细\n", md(show), "",
              "## 3. 表字段\n"]
    for _, r in fld.iterrows():
        md_txt.append(f"### `{r.table}`（{r.n_cols} 列）\n\n{r.columns}\n")
    (DB / "品种清单.md").write_text("\n".join(md_txt), encoding="utf-8")

    print(f"品种总数 {n_all}｜期货+期权 {len(both)}｜仅期货 {len(fonl)}｜仅期权 {len(oonl)}")
    print(f"期货逐合约 {int(A.fut_days.notna().sum())}｜期权全链 {int(A.opt_days.notna().sum())}")
    print(f"\n-> {DB/'品种清单.md'}")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
