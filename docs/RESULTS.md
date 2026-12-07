# Results — every headline number, and where it came from

All numbers are **in-sample** unless stated. "1×" means the leg at unit size (weights applied later).
Market: Chinese futures / options / CSI-1000 constituents. Sample: **2022-08-31 → 2026-11-18**
(1,020 trading days) for the portfolio, longer where noted. Data vintage: 2026-12-07 rebuild.

> Read `METHODS.md` first. Every number below has a haircut column somewhere in this repo; the
> discounted column, not the in-sample column, is what gets promised to anyone.

## 1. Does the foundation model forecast anything? (TimesFM 3.0, 330M, CPU)

| Target | Variant | Result vs baseline | Pooled z | Verdict |
|---|---|---|---:|---|
| IF futures price (H = 5/10/20) | zero-shot, 95 rolling origins | ≈ random walk | ≈ 0 | ❌ |
| 8 commodity products, price | + covariates | **worse** | −3.1 | ❌ |
| Realized vol (RV10) | zero-shot | **+16…21%** | +3 | ✅ |
| IV term-structure slope | zero-shot | **+24%** | +2.8 | ✅ |
| IF basis | zero-shot | +11% | +2.1 | ✅ |
| 15-min futures RV after LoRA (rv15x) | 3 seeds | MAE −3.6%, IC(Δ) +10%, pinball 1/3 | — | ⚠️ model yes, money no |
| 80% interval coverage after fine-tune | 3 seeds | 79.5% → **41–62%** | — | ❌ calibration regressed |

Sources: `docs/reports/大白话_TF微调与落地.pdf`, `docs/reports/rv15微调_20261207.pdf`,
`docs/reports/微调总评判_20261207.pdf`. Scripts: `backtest_covariates.py`, `exp_*.py`, `tf3lib.py`,
`finetune_timesfm3/`.

## 2. Does a better volatility model make money?

| Strategy | Without model | Zero-shot | rvD (prod) | rv15x (new) |
|---|---:|---:|---:|---:|
| Turtle CTA, same-vol Calmar | — | 6.8 | 8.2 | 7.9 |
| 15-min intraday, profit factor | 0.98 | 0.88 | — | 0.86 |
| Overnight scaling, portfolio IC | — | −0.05 | −0.12 | +0.15 |

**The model is not the bottleneck.** Same turtle signals: naive sizing → Calmar **0.25**; live layer
(Top-N + sector equal risk + target vol + add-on caps) → **0.89**. A 3.5× gap from sizing alone.

## 3. Six-leg portfolio (final configuration, k = 2.18)

| Leg | Weight | 1× CAGR | 1× vol | Model | Status |
|---|---:|---:|---:|---|---|
| Option selling (`sv`) | 55% | 1.79% | 1.31% | rvD | live/paper |
| Option arbitrage (`arb`) | 10% | 0.84% | 2.81% | none | real fills |
| CSI-1000 enhancement (`cs`) | 10% | 6.41% | 8.89% | none | paper |
| Commodity trend (`trend`) | 10% | 7.81% | 10.04% | rvD | paper |
| Long volatility (`volL`) | 10% | 3.64% | 2.20% | rvD | paper |
| Bond spread T–TS (`spread`) | 5% | 12.02% | 9.83% | none | paper |

| Metric | Backtest | After haircuts (0.50–0.75) |
|---|---:|---:|
| CAGR | **8.07%** | **5.04%** |
| Volatility | 3.50% | 2.34% |
| Max drawdown | −2.24% (2022-11-15) | −1.53% → **plan for −5…−8%** |
| Calmar | 3.60 | 3.33 |
| Worst month | −1.55% | — |
| Rolling 12-month windows negative | 0 of 51 | (that is a warning, not a feature) |

**Constraint check:** margin usage **64%** (binding), volatility **3.50%** of a 6% budget (42% unused).
The problem is "not enough capital per unit of risk", not "too much risk".

Sources: `docs/reports/01_模型组合说明书.pdf`, `组合体检_20261207.pdf`, `四腿最优配比_20261207.pdf`.
Scripts: `portfolio/four_leg_opt.py`, `tf_leg_lab/four_leg_report.py`, `tf_leg_lab/docsuite.py`.

## 4. Three counter-intuitive findings

| # | Finding | Evidence |
|---|---|---|
| 1 | Adding a **5% bond-spread leg** lifts Calmar 6.24% → 7.94% for 5% of margin (corr −0.05) | `四腿最优配比_20261207.pdf` |
| 2 | A **volatility brake is reverse-signed**: Spearman(vol ratio, forward 20-day return) = **+0.136**; constant same-average exposure gives Calmar 3.59 > brake 3.42; worst 10 days covered 4/10 | `波动刹车_20261207.pdf`, `portfolio/vol_brake.py` |
| 3 | A **shared account** beats 10 separate accounts on drawdown (−15.7% vs −22.0%) with identical P&L — losses shrink position size automatically | `多品种组合账户_20261207.pdf`, `sim/multi_check.py` |

## 5. Sizing and capital (k)

| Constraint | Value | Binding? |
|---|---:|---|
| Volatility budget | 6.0% | no (3.50% used) |
| Target margin | 70% | **yes** (64%) |
| Hard margin | 75% | no |
| Option-selling cap | 30% | **yes** (binds k) |
| Arbitrage cap | 65% | no |

`k = min(6%/σ₁ₓ, 70%/margin₁ₓ, 75%/margin₁ₓ, sv 30%, arb 65%) = 2.18`.

Marginal CAGR per 1% of margin: **bond spread 2.87% ≫ trend 0.65% ≫ short-vol 0.072% ≫ index 0.056% ≫ arb 0.029%**
— a 40× spread. This is why the weight search pushes toward spread/trend and why the book is not
"vol selling plus decoration".

## 6. Robustness checks that were actually run

| Check | Setup | Result |
|---|---|---|
| Block bootstrap | 20-day blocks × 400 | Calmar P5 > 1.0, median 2.3–2.5 → promise the median, not 3.6 |
| Deflated Sharpe / PBO | weight search over 633–5,207 configurations | reported with each optimiser output |
| Official-weight look-ahead audit | CSI-1000 weights published after rebalance | ~9 pp/yr of the 12.39% is future information; true model gain ≈ +1 pp/yr (t ≈ 0.3) |
| Multi-year trend leg | 2019 → 2026 | stable sign, but 2022–2026 is the friendliest sub-sample |
| Leg deletion | drop each leg | short-vol and trend are irreplaceable; arb is nearly free to drop (0.029%/margin) |
| Data repair audit | 15-min bars without volume, DTE gaps | two conclusions were wrong before the fix (`RESEARCH_LOG` §11.226, §11.241) |

## 7. What is explicitly *not* claimed

- No claim about capacity above ~1 B CNY.
- No claim that 2022–2026 repeats. Tail scenarios: single month −6.5% (2018-02 style), −7.6% (2020-03
  style), −7.3% (short-vol + trend double hit).
- No claim about intraday execution quality: fills are next-bar-open + 1 tick, no queue simulation.
- No claim that rv15x helps. It is archived, **not used by any leg**.
