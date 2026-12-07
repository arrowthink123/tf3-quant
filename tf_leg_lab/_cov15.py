import pandas as pd, numpy as np
from pathlib import Path
d = Path(__file__).resolve().parents[1] / "db" / "tables"
a = pd.read_parquet(d / "futures_15m.parquet", columns=["datetime", "prod", "contract", "close", "volume", "source"])
a["date"] = a["datetime"].dt.normalize()
a["prod"] = a["prod"].str.upper()
a["is_main"] = a["contract"].str.upper() == (a["prod"] + "0")
main = a[a["is_main"]].copy()
print("主力连续行数", len(main), "品种", main["prod"].nunique())
print("local_1m_close 的品种/区间:", a[a["source"] == "local_1m_close"].groupby("prod").agg(
    n=("datetime", "size"), d0=("datetime", "min"), d1=("datetime", "max")).to_string())

rows = []
for p, g in a.groupby("prod"):
    m = g[g["is_main"]]
    rows.append(dict(prod=p,
                     main_bars=len(m), main_days=m["date"].nunique(),
                     main_d0=m["datetime"].min(), main_d1=m["datetime"].max(),
                     all_bars=len(g), all_contracts=g["contract"].nunique(),
                     all_d0=g["datetime"].min(), all_d1=g["datetime"].max(),
                     all_days=g["date"].nunique(),
                     bpd=round(len(m) / max(m["date"].nunique(), 1), 1)))
C = pd.DataFrame(rows).sort_values(["main_days", "all_days"], ascending=False)
C.to_csv(str(Path(__file__).resolve().parents[1] / "tf_leg_lab" / "out" / "cov15.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
show = C.copy()
for c in ("main_d0", "main_d1", "all_d0", "all_d1"):
    show[c] = show[c].astype(str).str[:10]
print("\n== 每品种 15m 覆盖（main=主力连续 X0；all=含具体月份合约）==")
print(show.to_string(index=False))
print(f"\n品种数 {len(C)}；主力连续总 bar {int(C.main_bars.sum()):,}；含合约总 bar {int(C.all_bars.sum()):,}")
print("\n== 分档 ==")
for lab, cond in (("≥200 天（可做长回测）", C.main_days >= 200),
                  ("100~200 天", (C.main_days >= 100) & (C.main_days < 200)),
                  ("56~100 天（2026-08/09 起）", (C.main_days >= 50) & (C.main_days < 100)),
                  ("<50 天", C.main_days < 50)):
    sub = C[cond]
    print(f"  {lab}: {len(sub)} 个 → {', '.join(sub['prod'].head(40))}")
