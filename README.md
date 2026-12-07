# TF3 — TimesFM for Chinese Futures: what a time-series foundation model can (and cannot) do

[![ci](https://github.com/arrowthink123/tf3-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/arrowthink123/tf3-quant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-18%20PDF%20reports-green.svg)](docs/reports/)

![TF3 in one picture: free data → TimesFM evaluation → six-leg portfolio → three replay terminals → 18 PDFs](assets/hero_en.png)

**An honest, end-to-end research repo:** forecasting, portfolio construction, replayable trading
simulators and a full risk book — built around one question:

> *Does a time-series foundation model (Google **TimesFM 3.0**) actually make money in Chinese
> futures, and if not, where exactly does the alpha die?*

The short answer, measured on **1,020 trading days / 95 rolling origins / 78 products**:
**it prices volatility well, it prices direction at random-walk level, and the money is made (or
lost) in the position-sizing layer, not in the model.**

| Result | Number | Verdict |
|---|---|---|
| Direction (price) forecast vs random walk | pooled `z ≈ 0` | ❌ no edge |
| Realized-volatility forecast vs GBDT baseline | **+8.6%** better, pooled `z ≈ +3` | ✅ real edge |
| Vol forecast after LoRA fine-tune (3 seeds) | MAE **−3.6%**, IC(Δ) **+10%**, calibration **worse** | ⚠️ model learns, money doesn't |
| 15-min intraday strategy with the better model | profit factor 0.86 vs 0.98 without | ❌ no edge |
| Six-leg portfolio (option selling + arb + index-enhance + trend + long-vol + bond spread) | 8.07% CAGR, 3.50% vol, −2.24% MDD, **Calmar 3.60** | ✅ (with honest haircuts: 5.04%) |
| Same, after per-leg haircuts + tail scenarios | 5.04% CAGR, MDD −5…−8% | ⚠️ what to actually promise |
| Volatility "brake" (de-risk when vol > 1.5× median) | Calmar 3.60 → **3.42** | ❌ direction is inverted |
| Multi-symbol account vs 10 separate accounts | same P&L, MDD −22.0% → **−15.7%** | ✅ shared cash self-de-risks |

Everything in this README is reproducible from the scripts in `portfolio/`, `cs1000/`, `tf_leg_lab/`
and `sim/` (data is **not** in the repo — see [quickstart](#quickstart)).

![Four-leg book replay terminal](assets/demo_legs.gif)

*Four-leg book replay: 1,019 trading days, 16,300 position rows, equity + drawdown + every position.
The same book in two other terminals: a single-symbol practice ticket and a multi-symbol shared
account (below).*

---

## Why this repo exists

Most "LLM/TSFM for trading" repos show a backtest curve. This one shows **the negative results and
the audit trail**, because that is where the value is:

* **A leak audit** that found ~9 pp/yr of the reported index-enhancement alpha was look-ahead
  (official index weights published *after* the rebalance date), and what the alpha looks like after
  removing it (`docs/cs1000_官方权重口径结论.md`).
* **Statistical honesty**: block-bootstrap (20-day blocks × 400) P5 Calmar, deflated Sharpe, PBO,
  and a "haircut" column next to every backtest number.
* **Bug post-mortems**: net-value date misalignment, volume-less 15-min bars, DTE gaps in option
  chains, an adjusted-futures cache that ignored file mtimes — each one cost a wrong conclusion
  before it was found (grep `【修 bug】` in `docs/RESEARCH_LOG.zh-CN.md`).
* **A cost ledger**: 3 seeds × 8k steps of LoRA on a rented GPU = ~8 CNY ≈ 1 hour. The repo states
  what was *not* bought (multi-domain fine-tune, 93 CNY) and why.

## What is in the box

```
portfolio/     six-leg portfolio: option selling, arbitrage, index enhancement, trend, long-vol,
               bond spread; weight search, capital (k) constraints, risk budget, volatility brake
cs1000/        CSI-1000 index enhancement: TimesFM cross-sectional scoring, official-weight
               backtest, live portfolio generator, IC tests, sector/horizon sweeps
tf_leg_lab/    research lab: 6 delivered spec documents, weight/capital optimisers, 15-min probes,
               turtle CTA × volatility-source comparisons
db/            local market database: futures/options/minute panels, free-source backfill,
               Black-76 IV fill, put-call-parity forward fill, QA
sim/           replay simulators: single-symbol practice terminal, 8 strategies, auto-trade scans,
               four-leg book replay, multi-symbol shared-account engine, 5-step plan wizard
execution/     CTP (Chinese futures) session probes, paper/bridge OMS, daily runner
autoexec/      order-management layer with paper / bridge / CTP brokers
finetune_timesfm3/  TimesFM 3.0 LoRA fine-tuning + evaluation harness
docs/          research log (Chinese, ~8.8k lines), method notes, 18 PDF reports
```

Three local web apps (no CDN, no framework, works offline):

| App | Port | What it does |
|---|---|---|
| `sim/run.bat` | 8765 | single-symbol practice terminal (candles, MACD, order ticket, 8 strategies) |
| `sim/run_legs.bat` | 8790 | four-leg book replay: 1,019 days × 16,300 position rows, equity + drawdown + every position |
| `sim/run_multi.bat` | 8766 | **multi-symbol shared-account engine**: one timeline, N products, one cash/margin pool |

![Multi-symbol shared-account terminal: 10 products, one cash pool, 4 positions open, equity and drawdown in the bottom panel](assets/demo_multi.gif)

## Quickstart

The repo ships **no market data** (it is not mine to redistribute). Two commands get you a working demo:

```bash
git clone https://github.com/arrowthink123/tf3-quant && cd tf3-quant
pip install -r requirements.txt

# 1) fetch ~10 years of free daily bars for 10 liquid Chinese futures (akshare, ~30 s)
python scripts/fetch_sample.py

# 2) run the multi-symbol shared-account engine headless
python -m sim.multi --symbols AG0,CU0,AL0,RB0,I0,MA0,TA0,P0,Y0,SR0 \
                    --period 1d --strategy atrchan --params n=20,k=3 --equity 1000000 --bars 1200

# ...or open the terminal
python -m sim.multi_server --port 8766     # http://127.0.0.1:8766
```

No API keys are required for the demo. `TUSHARE_TOKEN` (optional) unlocks the A-share panel used by
`cs1000/`; TimesFM weights download automatically from HuggingFace on first use (1.26 GB, CPU is fine).

### Run the portfolio backtest (still no market data)

The repo ships a **250 KB derived leg-return snapshot** (`data/legs/`: five legs + six spreads + 165
real arbitrage fills). It is *output*, not price data, and it makes the portfolio layer reproducible
in one command:

```bash
python -m portfolio.vol_brake        # volatility-brake verdict: Calmar 3.60 → 3.42, rejected
python -m portfolio.four_leg_opt     # 633 weight combinations + the capital constraint k
python -m tf_leg_lab.doc_01_combo    # regenerate the 5-page system spec PDF
```

Each prints / writes exactly the numbers used in `docs/reports/`, and **CI re-checks them on every
push** (`tests/test_backtest_repro.py`: 1,020 days, 8.07% / −2.24% / Calmar 3.60, brake 135 trigger
days, sv↔trend −0.23). What still needs real data: the
option-chain legs (`portfolio/positions_snapshot.py`), the A-share scoring (`cs1000/signals.py`)
and anything intraday — see [`docs/DATA.md`](docs/DATA.md) for why (licensing + size).

## The six legs

| Leg | Weight | 1× CAGR | 1× vol | Model used | Status |
|---|---:|---:|---:|---|---|
| Option selling (short ATM strangle, IV > RV, IV percentile ≥ 60%) | 55% | 1.79% | 1.31% | rvD (fine-tuned TimesFM) | live / paper mix |
| Option arbitrage (12 structures, real fills) | 10% | 0.84% | 2.81% | none | real records |
| CSI-1000 enhancement (basket long + IM short, 338 names) | 10% | 6.41% | 8.89% | none (dslope5 + 80% buffer) | paper |
| Commodity trend (turtle Top-10, 20-day breakout, 2N stop) | 10% | 7.81% | 10.04% | rvD | paper |
| Long volatility (buy strangles when IV < 0.9 × RV) | 10% | 3.64% | 2.20% | rvD | paper |
| Government-bond spread (T–TS) | 5% | 12.02% | 9.83% | none | paper |

![Six-leg daily return correlation: max off-diagonal +0.19, 8 of 15 pairs negative, short-vol vs trend −0.23](assets/legs_corr.png)

Portfolio at `k = 2.18`: **8.07% CAGR / 3.50% vol / −2.24% MDD / Calmar 3.60**.
After per-leg haircuts (0.50–0.75): **5.04% / 2.34% / Calmar 3.33**, and tail scenarios say plan for
**−5…−8%** drawdowns.

![Monthly returns of the six-leg book, 2022-09 to 2026-11: five negative months, worst −1.55%, best +3.03%, 51 of 51 rolling 12-month windows positive](assets/monthly_returns.png) The binding constraint is **margin usage (64%)**, not volatility (3.5% of a 6% budget) —
i.e. *"not enough capital per unit of risk"*, not *"too much risk"*.

## What the foundation model is actually good for

* **Volatility, not direction.** `σ` forecasts beat a GBDT baseline by 8.6% zero-shot and the edge
  survives 95 rolling origins. Directional forecasts are indistinguishable from a random walk —
  and adding covariates makes them *worse* (pooled `z = −3.1`).
* **Mean-reverting targets work.** IV term-structure slope `+24%` (`z = +2.8`), IF basis `+11%`
  (`z = +2.1`). This is where a TSFM's "shape reading" pays off.
* **Fine-tuning helps the metric, not the strategy.** LoRA on 15-min realized vol: MAE −3.6%, IC of
  *changes* +10% (3/3 seeds), but pinball loss unstable and 80% coverage collapses 79.5% → 41–62%.
  Deployed anyway? No. It is archived (`s2`) and **not used by any live leg**; the production model
  is the earlier `rvD` checkpoint.
* **The money is in sizing.** The same turtle signals produce Calmar 0.25 with naive sizing and
  **0.89** with the live layer (Top-N + sector equal-risk + target vol + add-on caps). A ~3.5×
  difference from position sizing alone.

## Honest limitations

* **One market, one regime.** 2022-09 → 2026-11 was kind to short-vol + trend. 51/51 rolling 12-month
  windows are positive — that is a warning sign, not a feature.
* **Data lineage.** Free sources only (akshare / Sina / CSIndex). 15-min history is deep for `AG0`
  only; option quotes are end-of-day. Nothing here is tick-level except a one-week sample.
* **No execution modelling of limits**: limit-up/limit-down, halts, queue position and market impact
  are not simulated. `execution/` contains real CTP probes but they are *probes*, not a production OMS.
* **Capacity untested.** Margin utilisation of 64% on 11 M CNY says nothing about 1 B CNY.
* **Not investment advice.** Nothing in this repo is a recommendation; see `DISCLAIMER`.

## Documentation

| Doc | What |
|---|---|
| [`docs/FAQ.md`](docs/FAQ.md) | the 12 questions this repo gets asked, answered with file pointers |
| [`docs/RESULTS.md`](docs/RESULTS.md) | every headline number with its source run |
| [`docs/METHODS.md`](docs/METHODS.md) | no-look-ahead discipline, bootstrap/DSR/PBO, haircuts |
| [`docs/DATA.md`](docs/DATA.md) | data sources, what is free, how the sample fetch works |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | module map, the three terminals, the CTP path |
| [`docs/RESEARCH_LOG.zh-CN.md`](docs/RESEARCH_LOG.zh-CN.md) | the full Chinese lab notebook (8.8k lines, 1 Nov → 7 Dec) |
| [`docs/reports/`](docs/reports/) | 18 PDFs (39-page system spec, leg specs, option library, post-mortems) |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | what I would do next, and what I refuse to do |

## Contributing

Issues and PRs are welcome — especially **reproduction failures** (data quirks, dependency drift)
and **methodology critiques**. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) first.
If you find a look-ahead leak, that is a security-grade report: see [`SECURITY.md`](SECURITY.md).

## Citing

```bibtex
@misc{tf3quant2026,
  title  = {TF3: TimesFM for Chinese Futures — forecasting, portfolio and replay},
  author = {TF3 research},
  year   = {2026},
  note   = {https://github.com/arrowthink123/tf3-quant}
}
```

## License

Code: **MIT**. Documents, PDFs and images: **CC BY-NC 4.0** (no commercial reuse without permission).
Market data is **not** included and remains subject to the original providers' terms.

---

### 中文版

同一套内容的完整中文说明见 **[README.zh-CN.md](README.zh-CN.md)** ——
六条腿怎么配、波动刹车为什么判死、多品种共享账户为什么回撤更小，都在里面。
研究过程的原始记录（8,800 行、逐条结论与打脸记录）在
[`docs/RESEARCH_LOG.zh-CN.md`](docs/RESEARCH_LOG.zh-CN.md)。
