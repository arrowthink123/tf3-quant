# Roadmap (and anti-roadmap)

Ordered by "value per day of work", not by novelty.

## Next

1. **Move the live sizing layer into the simulator** (2–3 days).
   `sim/strategies.py` currently sizes with a fixed-lot / ATR-risk rule, which yields Calmar 0.25 on
   the same turtle signals that reach 0.89 live. The missing piece is the portfolio layer: Top-N
   product selection, sector equal-risk, target volatility, add-on caps. Until it is ported, the
   simulator *understates* the strategy and cannot be used to test sizing ideas.
2. **Option legs in the replay engine** (3–5 days). 55% of the book is short volatility and is not
   simulated at all today (only replayed from a pre-built book).
3. **Limit-up / limit-down and halt filter** (half a day). Cheap, removes the most obvious
   optimism in intraday tests.
4. **Refresh the A-share panel + re-score** (1 hour, mostly waiting). `close_hfq` is pinned to
   2026-11-18; the next monthly rebalance is 2026-12-18.
5. **Capacity study** (2 days): re-run the six legs with 0.5× / 1× / 5× / 20× capital and find where
   the option-selling and bond-spread legs stop scaling.

## Wanted but blocked

- **Option buyer history** for a proper long-vol leg (only seller-side quotes exist today).
- **Per-contract option quotes** for exact mark-to-market of the short-vol leg (data exists, the
  join is the work).

## Anti-roadmap (things that were tested and rejected — please do not re-litigate without new data)

| Idea | Verdict | Why |
|---|---|---|
| Deploy the 15-min fine-tuned model (`rv15x`) | ❌ | improves MAE 3.6% but no strategy improves; calibration regresses to 41–62% coverage |
| Multi-domain / multi-frequency fine-tuning | ❌ | 93 CNY + ~6 days for a sub-percent metric change |
| Volatility brake (de-risk above 1.5× median vol) | ❌ | reverse-signed: Spearman +0.136; constant same-average exposure is better |
| Raise the short-vol cap from 30% to 40% | ❌ | concentration, not return, becomes the binding risk |
| Covariates for directional price forecasts | ❌ | pooled z −3.1 on commodities, worse than no covariates |
| Intraday 15-min strategies as a standalone leg | ❌ | profit factor 0.86–0.98 after costs, across 8 strategies |

## How to contribute to the roadmap

Open an issue with the tag `roadmap` and a **falsifiable** proposal (metric, sample, cost model).
"Add an LSTM" is not a proposal; "here is a leak-free re-test of X showing Calmar +0.2 with costs"
is.
