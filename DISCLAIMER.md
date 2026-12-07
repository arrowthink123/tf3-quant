# Disclaimer

This repository is **research and engineering documentation**, not investment advice.

- Nothing here is a recommendation to buy or sell any instrument.
- Historical backtests — especially in-sample, single-market, four-year windows — do not
  predict future performance. Every headline number in this repo carries an explicit
  haircut and tail-scenario caveat; please read `docs/METHODS.md` before quoting any of them.
- The trading simulators (`sim/`) are **replay tools**. They do not model limit-up/limit-down,
  halts, queue position, market impact or settlement, and they are not connected to any broker
  by default.
- `execution/` and `autoexec/` contain integration code for CTP (Chinese futures) venues.
  Credentials are read from environment variables or local config files that are **not** in this
  repository. Running them against a live account is entirely at your own risk, and may be
  restricted by your broker and by local regulation.
- Market data is not redistributed here. Any data you fetch with the provided scripts remains
  subject to the terms of the original provider.

If you are a regulator, exchange or data vendor and believe something in this repository should
not be public, open an issue or contact the maintainer — it will be removed promptly.
