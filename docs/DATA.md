# Data: what is used, what is free, and what is deliberately absent

## Not in this repo

No market data is redistributed. Reasons: licensing, size, and the fact that free sources backfill
history — a frozen parquet would silently become wrong. The repo ships only one static file,
`db/tables/products.parquet` (92 contract specifications: multiplier, tick, margin-relevant fields),
which is public exchange metadata.

## What the system expects

```
db/tables/
  products.parquet        合约规格（随仓库提供）
  main_vendor.parquet     主力连续日线（78 品种，2005→）
  futures_daily.parquet   逐合约日线（用于比率复权连续）
  options_daily.parquet   期权全链日行情（53 品种，settle/close/IV/delta/F）
  opt_atm.parquet         ATM 平值序列（派生）
  opt_front.parquet       近月/次月（期限结构）
  vrp_daily.parquet       VRP 面板
  futures_{1,5,15,30,60}m.parquet   期货分钟 bar
  calendar.parquet        交易日历
```

## Free sources used

| Source | What | Limits |
|---|---|---|
| `akshare` (Sina / CSIndex / exchange pages) | futures & options daily, minute bars, index levels | silent backfills, occasional gaps, no history for delisted contracts |
| Sina minute API | minute bars for hot contracts | 1-min only keeps a few days |
| CSIndex open data | CSI-1000 constituents & weights | published **after** rebalance → leak risk, see `METHODS.md` |
| Tushare (optional, `TUSHARE_TOKEN`) | A-share daily panel, index weights | token required, points-limited |

`db/backfill.py`, `db/build.py`, `db/derive.py`, `db/qa.py` implement fetch → normalise → derive → QA.
`db/daily_update.bat 12` refreshes the last 12 calendar days (~6 minutes end to end).

## Sample fetch (the demo path)

```bash
python scripts/fetch_sample.py            # 10 products, ~10 years of daily main-continuous bars
```

It writes `db/tables/main_vendor.parquet` only. Everything in `sim/` runs on that:
`sim/data.load_bars_adj` falls back to the main-continuous series when `futures_daily.parquet`
(per-contract) is absent, so the multi-symbol engine and both terminals work without it.

What the sample path **cannot** do: portfolio-level backtests (`portfolio/`, `tf_leg_lab/`) need
option chains and the A-share panel. Those modules fail loudly with a "file not found" rather than
silently producing numbers — that is intentional.

## Known data defects (kept in the log, not hidden)

- 15-min bars for `AG0` between 2024-04 and 2026-09 have **no volume** (free-source limit) → any
  volume-based intraday rule cannot be evaluated on that stretch.
- Option chains have **expiry gaps**: on some dates no contract sits in the 20–40 DTE window at all.
  `portfolio/positions_snapshot.py` falls back to the nearest expiry and prints a warning.
- The A-share panel (`cs1000/out/close_hfq.parquet`) has a hard-coded `END` date; refreshing it means
  re-pulling ~5,200 symbols (~20–40 min). Until then, the index-enhancement leg uses the last
  available score file, and the log says so.
