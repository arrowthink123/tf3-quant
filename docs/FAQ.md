# FAQ — the questions this repo gets asked

> Short answers, each pointing at the file that backs it up. If your question is not here, open an
> issue; the answer will be added to this page.

## 1. "Calmar 3.6 on four years in-sample is overfitting."

Probably partly. That is why every report carries a **haircut column** (8.07% → 5.04%), why I quote
the **block-bootstrap median** Calmar (2.3–2.5) instead of the in-sample 3.6, and why the README
flags that **51/51 rolling 12-month windows are positive** as a warning sign rather than a feature.
What is *not* overfit-able is the negative results (direction ≈ random walk, the brake being
reverse-signed) — those are the parts I would defend in a review.
→ `docs/METHODS.md`, `docs/reports/组合体检_20261207.pdf`

## 2. "Do you have a live track record?"

No, not one worth showing. One leg has a real/paper mix (option selling), one uses real fills
(arbitrage), three are paper reconstructions plus a shadow book. The position snapshot says
explicitly which parts are reconstructed. That is why this is called *research*, not a product.
→ `docs/reports/05_当前持仓与盈亏.pdf`, `docs/RESULTS.md`

## 3. "Free data is garbage. Can any of this be trusted?"

The defects are documented, not hidden: 15-min bars for `AG0` have **no volume** from 2024-04 to
2026-09; options are end-of-day only; one product's intraday history starts 2026-09. Free sources
also **silently backfill history** — if your numbers differ from mine, check the data vintage before
the code. And nothing here is tick-level beyond a one-week sample.
→ `docs/DATA.md`

## 4. "Why TimesFM and not an LSTM / TCN / GBDT?"

Because it is the only time-series foundation model that runs out of the box on CPU (1.26 GB
weights, no GPU needed). The GBDT baseline uses the **same features and target**; both the price and
the volatility targets went through the same pipeline. The result is deliberately two-sided: TSFM
loses on direction (and loses more with covariates, z = −3.1) and wins on volatility (+8.6%
zero-shot).
→ `docs/RESULTS.md` §1

## 5. "Was the GBDT baseline tuned?"

Only early stopping. So **+8.6% is "zero-shot vs a lightly-tuned baseline"**, a setting that
flatters TimesFM. The claim survives because it also survives downstream in the option-selling leg —
but I state the limitation rather than hide it.
→ `docs/reports/rv15微调_20261207.pdf`

## 6. "Why six legs — did you cherry-pick?"

Legs were added one at a time, and each step has a *deletion* experiment behind it: short-vol and
trend are irreplaceable, arbitrage is nearly free to drop (0.029% CAGR per 1% of margin — the worst
leg), and the bond spread was added last because 5% of margin buys a Calmar lift from 6.24% to 7.94%.
Failed legs are also listed: 15-minute intraday (profit factor 0.86–0.98) never made it in.
→ `docs/RESEARCH_LOG.zh-CN.md`, `docs/reports/02_分腿策略说明书.pdf`

## 7. "How much money do you actually run?"

The book is modelled at 1,100 万 CNY notional with k = 2.18 and 64% margin usage. I do not use that
as a selling point: **1.1 M says nothing about 1 B.** The more transferable number is marginal CAGR
per 1% of margin (bond spread 2.87% ≫ trend 0.65% ≫ short-vol 0.072% ≫ index 0.056% ≫ arb 0.029%).
Capacity has not been tested.
→ `docs/reports/03_资金分配说明书.pdf`

## 8. "Where is the alpha, really?"

In position sizing. The **same** turtle signals produce Calmar **0.25** with naive sizing and
**0.89** with the live layer (Top-N selection + sector equal-risk + target vol + add-on caps). That
is a 3.5× gap that has nothing to do with the model, and it is the single most transferable finding
in this repo.
→ `docs/reports/01_模型组合说明书.pdf`, `sim/strategies.py`

## 9. "Isn't the volatility brake obviously a good idea?"

It looks good and it is **reverse-signed** here. Spearman(vol ratio, forward 20-day return) =
**+0.136**: high-volatility days in this book are also the days the trend leg earns. Holding the
same *average* exposure constantly gives Calmar 3.59 versus the brake's 3.42; the brake covers 4 of
the 10 worst days and its multiplier on the max-drawdown day is exactly 1.0. Tested, documented,
rejected.
→ `portfolio/vol_brake.py`, `docs/reports/波动刹车_20261207.pdf`

## 10. "How do I reproduce a specific number?"

Each PDF names the script that produced it (see the table in `docs/ARCHITECTURE.md`). The pipeline is
`db/` (fetch → build → derive → qa) → the leg builder (`portfolio/` or `cs1000/`) → the report
generator in `tf_leg_lab/`. Scripts write to `*/out/`, reports to `报告归档_*`, both git-ignored.
The demo path (`scripts/fetch_sample.py`) deliberately reproduces only the simulator parts, not the
portfolio — that needs option chains and the A-share panel.

## 11. "Why is the code 1,000 files in a flat layout?"

Because it grew as a lab notebook over five weeks, not as a library. Three things were made true
instead of pretty: it **runs** (CI green on 3.11/3.12), it is **traceable** (every claim → script),
it is **reproducible** (one command for sample data). Refactoring the sizing layer into the simulator
is the next step and will force a cleanup.
→ `docs/ROADMAP.md`

## 12. "Does it place real orders?"

`execution/` talks to CTP (Chinese futures) and contains real integration evidence — login
matrices, `4:用户不活跃` vs `63:客户端认证失败` diagnosis, settlement-confirm quirks. It is a
**probe**, not a production OMS, and the default broker is `paper`. No credentials are in the repo;
they come from environment variables or a git-ignored local file.
→ `docs/ARCHITECTURE.md`, `SECURITY.md`

---

## 中文速答

| 问题 | 一句话回答 |
|---|---|
| 过拟合了吗 | 部分是。所以每个报告都有「打折后」列（8.07%→5.04%），对外只承诺 bootstrap 中位数 Calmar 2.3~2.5 |
| 有实盘曲线吗 | 没有能对外展示的。一条腿实盘/纸面混合、一条真实成交、三条纸面重建 —— 报告里写清了哪些是重建 |
| 免费数据可信吗 | 缺陷都写在 `docs/DATA.md`；免费源会静默回填历史，复现不一致时先查数据日期 |
| 为什么用 TimesFM | 它是唯一能在 CPU 上开箱跑的时序基础模型；GBDT 基准用同一批特征，只做了早停 |
| 钱在哪 | 在仓位：同一批信号，裸信号 Calmar 0.25，加上线上仓位层 0.89 |
| 波动刹车呢 | 方向是反的（Spearman +0.136），同平均敞口恒定反而更好（3.59 vs 3.42），已判死 |
| 资金多大 | 模型口径 1,100 万、k=2.18、占用 64%；**容量完全没测**，这不是卖点 |
| 能自动下单吗 | 有 CTP 探针与联调记录，但不是生产 OMS，默认 paper，仓库里没有任何凭据 |
