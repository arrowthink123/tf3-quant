# Contributing

Thanks for looking. This project started as a private lab notebook, so a few ground rules keep it
useful for everyone.

## The three things most likely to be wrong

1. **Look-ahead leaks.** Any feature, weight, universe or expiry that uses information published
   *after* the decision timestamp. If you find one, please open an issue tagged `leak` — that is the
   single most valuable contribution you can make.
2. **Survivorship.** Universes are built from data that exists today. Historical delisting is not
   modelled for A-shares.
3. **Costs.** Commission, slippage and margin are approximations (1 tick slippage, per-lot fees,
   fixed margin rates). A strategy that only works without costs is not a strategy.

## Reporting a bug

Please include: the command, the module, the first 20 lines of the traceback, and whether you had
run `python scripts/fetch_sample.py` (i.e. which data vintage you are on). Data-vintage bugs are
common because free sources silently backfill.

## Pull requests

- Keep diffs focused; one logical change per PR.
- Every numerical claim in a PR description needs the script that produced it.
- `pytest` must pass and `ruff check .` must be clean (CI runs both; they need no market data).
- New research code belongs in `portfolio/` (portfolio layer), `cs1000/` (equity index enhancement),
  `tf_leg_lab/` (experiments) or `sim/` (replay tooling). Do not add new top-level packages.
- Do not commit data, model weights, credentials, broker account numbers or `.parquet` outputs.
  `.gitignore` covers the usual suspects; `SECURITY.md` says what to do if you slip.

## Style

- Python 3.11+, `from __future__ import annotations`, type hints where they help the reader.
- Chinese comments are fine and often clearer for the domain (contract specs, margin rules);
  keep identifiers and public docstrings in English so search works for everyone.
- Numbers in docstrings should say **which script produced them** and on which data vintage.

## What I will not merge

- Anything that requires redistributing market data.
- "Improved" backtests without a cost model, or with the same in-sample window used for tuning.
- Credentials, account numbers or personal data — see `SECURITY.md`.
