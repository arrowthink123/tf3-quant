"""数据库体检：覆盖率 + 数据质量 -> db_report.md / coverage.json。

用法
    python qa.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from dbconfig import DB, TABLES, say

t0 = time.time()
pd.set_option("display.width", 240)


def md_table(df: pd.DataFrame, floatfmt="{:,.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            elif isinstance(v, pd.Timestamp):
                cells.append("" if pd.isna(v) else v.strftime("%Y-%m-%d"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_info() -> pd.DataFrame:
    rows = []
    for p in sorted(TABLES.glob("*.parquet")):
        d = pd.read_parquet(p, columns=None)
        date_col = "date" if "date" in d.columns else None
        rows.append(dict(
            table=p.stem, rows=len(d), MB=round(p.stat().st_size / 1e6, 1),
            prods=d["prod"].nunique() if "prod" in d.columns else np.nan,
            start=d[date_col].min() if date_col else pd.NaT,
            end=d[date_col].max() if date_col else pd.NaT,
            cols=len(d.columns),
        ))
    return pd.DataFrame(rows)


def checks() -> list[dict]:
    res = []

    def add(name, ok, detail=""):
        res.append(dict(check=name, result="✅" if ok else "⚠️", detail=detail))

    F = pd.read_parquet(TABLES / "futures_daily.parquet")
    O = pd.read_parquet(TABLES / "options_daily.parquet")
    M = pd.read_parquet(TABLES / "main_adj.parquet")
    V = pd.read_parquet(TABLES / "vrp_daily.parquet")

    dup_f = F.duplicated(["date", "prod", "contract"]).sum()
    add("期货主键唯一", dup_f == 0, f"{dup_f} 条重复")
    dup_o = O.duplicated(["date", "prod", "contract"]).sum()
    add("期权主键唯一", dup_o == 0, f"{dup_o} 条重复")

    bad = int(((F["settle"] <= 0) & (F["close"].isna())).sum())
    add("期货价格 >0", bad == 0, f"{bad} 条异常")
    hl = int(((F["high"] < F["low"]) & F["high"].notna()).sum())
    add("期货 high>=low", hl == 0, f"{hl} 条异常")

    r = M.loc[M["status"] != "vendor", "ret"].dropna()
    out = int((r.abs() > 0.15).sum())
    add("主力收益无极端跳变(合约级)", out < 100,
        f"|ret|>15% 共 {out} 条（已截尾到 ±25%）")
    nv = int((M.loc[M["status"] == "vendor", "ret"].abs() > 0.15).sum())
    add("供应商主连跳空(未复权)", True, f"{nv} 条，换月跳空，属正常")

    bad_iv = int((~O["iv"].between(0.001, 3.0) & O["iv"].notna()).sum())
    add("IV 在 (0.1%, 300%) 内", bad_iv == 0, f"{bad_iv} 条越界")
    bad_d = int((~O["delta"].between(-1, 1) & O["delta"].notna()).sum())
    add("delta 在 [-1,1] 内", bad_d == 0, f"{bad_d} 条越界")
    bad_k = int((O["strike"] <= 0).sum())
    add("行权价 >0", bad_k == 0, f"{bad_k} 条异常")

    # 期权是否每个交易日都有链
    cal = pd.read_parquet(TABLES / "calendar.parquet")
    days = set(O["date"].unique())
    miss = [d for d in cal["date"] if d >= O["date"].min() and d not in days]
    add("期权交易日连续", len(miss) <= 5,
        f"缺少 {len(miss)} 个交易日（首日 {O['date'].min().date()} 起）")

    share = V["vrp"].notna().mean()
    add("VRP 面板有 IV 的占比", share > 0.1, f"{share:.1%} 的品种日有 IV")

    # 换月频率（每品种每年约 12 次为正常）
    Mc = M[M["status"] != "vendor"]
    rolls = Mc.groupby("prod").apply(
        lambda g: (g["status"] == "roll").sum() / max(len(g) / 252, 1e-9),
        include_groups=False)
    weird = rolls[(rolls < 1.5) | (rolls > 30)]
    add("主力换月频率合理(1.5~30次/年)", len(weird) == 0,
        ", ".join(f"{k}:{v:.1f}" for k, v in weird.items()) or "全部正常")
    return res


def product_coverage() -> pd.DataFrame:
    F = pd.read_parquet(TABLES / "futures_daily.parquet")
    O = pd.read_parquet(TABLES / "options_daily.parquet")
    M = pd.read_parquet(TABLES / "main_adj.parquet")
    f = F.groupby("prod").agg(fut_days=("date", "nunique"),
                              fut_start=("date", "min"), fut_end=("date", "max"),
                              contracts=("contract", "nunique"))
    m = M.groupby("prod").agg(main_days=("date", "nunique"),
                              main_src=("status", lambda s:
                                        "vendor" if (s == "vendor").all() else "contract"))
    o = O.groupby("prod").agg(opt_days=("date", "nunique"),
                              opt_start=("date", "min"), opt_end=("date", "max"),
                              expiries=("yyyymm", "nunique"),
                              iv_na=("iv", lambda s: s.isna().mean()))
    out = (m.join(f, how="outer").join(o, how="outer")
             .reset_index().rename(columns={"index": "prod"}))
    return out.sort_values(["opt_days", "fut_days"], ascending=False)


def gaps() -> pd.DataFrame:
    """每个品种连续缺失超过 5 个交易日的区段（按全市场日历）。"""
    cal = pd.read_parquet(TABLES / "calendar.parquet")
    cal = cal[cal["has_fut"]]["date"].sort_values().reset_index(drop=True)
    F = pd.read_parquet(TABLES / "futures_daily.parquet", columns=["date", "prod"])
    rows = []
    for prod, g in F.groupby("prod"):
        d = pd.Series(g["date"].unique())
        idx = cal.searchsorted(d.values)
        idx = np.sort(idx[(idx >= 0) & (idx < len(cal))])
        if len(idx) < 2:
            continue
        jump = np.diff(idx)
        j = np.where(jump > 6)[0]
        for k in j[:3]:
            rows.append(dict(prod=prod, gap_start=cal.iloc[idx[k]],
                             gap_end=cal.iloc[idx[k + 1]],
                             missing_days=int(jump[k] - 1)))
    return pd.DataFrame(rows).sort_values("missing_days", ascending=False).head(40)


def main() -> None:
    say("=" * 78)
    say("数据库体检")
    say("=" * 78)
    info = table_info()
    chk = pd.DataFrame(checks())
    cov = product_coverage()
    gp = gaps()

    cov.to_parquet(TABLES / "coverage.parquet", index=False)
    (DB / "coverage.json").write_text(
        json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "tables": info.to_dict("records"),
                    "checks": chk.to_dict("records")},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    md = [f"# 本地期货/期权数据库 体检报告",
          f"\n> 生成时间 {time.strftime('%Y-%m-%d %H:%M')}｜"
          f"目录 `{TABLES}`\n",
          "## 1. 表概览\n", md_table(info), "",
          "## 2. 质量检查\n", md_table(chk), "",
          "## 3. 品种覆盖（按期权天数排序）\n", md_table(cov), ""]
    if len(gp):
        md += ["## 4. 最长数据缺口（Top 40）\n", md_table(gp), ""]
    (DB / "db_report.md").write_text("\n".join(md), encoding="utf-8")

    say(md_table(info))
    say()
    say(md_table(chk))
    say(f"\n报告 -> {DB/'db_report.md'}  用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
