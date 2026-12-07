# -*- coding: utf-8 -*-
"""主力合约 + 报价体检：以「库内真实行情」为准，仿真柜台只做参考。

为什么要有这个：
    仿真柜台的报价/持仓量可能和真实市场完全对不上（实测 rb 仿真 4748 vs 库内 2968，+60%），
    如果按仿真的持仓量挑主力、按仿真价格算保证金，会挑错合约、算错仓位。

产出
    execution/out/live/main_contracts.json   以库内主力为准 + 仿真报价偏离（price_dev）
    execution/out/live/quote_check.csv       每个品种一行：库内价、仿真价、偏离、是否可用
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]; LIVE = ROOT / "execution" / "out" / "live"


def norm(c: str) -> str:
    """rb202701 → rb2701；IF202612 → IF2612；TA202701 → TA701"""
    import re
    m = re.match(r"^([A-Za-z_]+)(\d{6})$", c)
    if not m:
        return c
    p, ym = m.group(1), m.group(2)
    return f"{p}{ym[2:4]}{ym[4:6]}" if p.isupper() and len(p) <= 2 else f"{p}{ym[2:4]}{ym[4:6]}"


def main() -> int:
    m = pd.read_parquet(ROOT / "db" / "tables" / "main_adj.parquet",
                        columns=["date", "prod", "main_contract", "price"])
    last = m.sort_values("date").groupby("prod").tail(1)
    sim_path = LIVE / "main_contracts.json"
    sim = json.loads(sim_path.read_text(encoding="utf-8")) if sim_path.exists() else {"map": {}}
    sim_map = sim.get("map", {})

    rows, out_map = [], {}
    for _, r in last.iterrows():
        prod = str(r["prod"])
        db_code = norm(str(r["main_contract"]))
        db_px = float(r["price"])
        s = sim_map.get(prod) or sim_map.get(prod.lower()) or {}
        sim_px = float(s.get("last") or 0)
        dev = (sim_px / db_px - 1) if (sim_px and db_px) else None
        ok = (dev is None) or abs(dev) <= 0.08
        rows.append({"prod": prod, "db_main": db_code, "db_price": db_px,
                     "sim_main": s.get("instrument"), "sim_price": sim_px,
                     "dev_pct": round(dev * 100, 1) if dev is not None else None,
                     "usable": ok})
        out_map[prod] = {"instrument": db_code, "source": "db-main",
                         "db_price": db_px,
                         "sim_instrument": s.get("instrument"), "sim_price": sim_px,
                         "price_dev": round(dev, 4) if dev is not None else None,
                         "usable": ok,
                         "candidates": s.get("candidates", [])}

    pd.DataFrame(rows).to_csv(LIVE / "quote_check.csv", index=False, encoding="utf-8-sig")
    sim_path.write_text(json.dumps({"ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "source": "db-main（仿真报价仅参考）", "map": out_map},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    df = pd.DataFrame(rows).sort_values("dev_pct", key=lambda x: x.abs(), ascending=False)
    print(f"{'品种':6s}{'库内主力':>12s}{'库内价':>10s}{'仿真主力':>12s}{'仿真价':>10s}{'偏离':>9s}  可用")
    for _, r in df.iterrows():
        print(f"{r['prod']:6s}{r['db_main']:>12s}{r['db_price']:>10.1f}{(r['sim_main'] or '-'):>12s}"
              f"{r['sim_price']:>10.1f}{(r['dev_pct'] if r['dev_pct'] is not None else 0):>8.1f}%  "
              f"{'✅' if r['usable'] else '❌ 报价不可信'}")
    n_bad = int((~df['usable']).sum())
    print(f"\n可用 {len(df)-n_bad}/{len(df)} 个品种；不可用 {n_bad} 个（仿真报价与真实市场偏离 >8%）")
    print(f"已写 {sim_path}、{LIVE/'quote_check.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
