# Security policy

## What is out of scope for this repo

This repository contains **no credentials**. Broker accounts, CTP passwords, Tushare tokens and
cloud API keys are read from environment variables or from local files that are git-ignored:

| Secret | Where it comes from | Notes |
|---|---|---|
| `TUSHARE_TOKEN` | environment variable | optional, only for the A-share panel |
| CTP `investor` / `password` / `front` | `execution/out/live/ctp.json` (git-ignored) or CLI flags | never commit this file |
| Cloud GPU keys | `gpu/host.json` (git-ignored) | only `gpu/host.example.json` is public |

If you fork this repo, **rotate anything that was ever committed** — a scrubbed file still lives in
git history.

## Reporting

If you find:

- a credential or personal identifier in the repo,
- a look-ahead leak that would mislead a reader about performance,
- or a data-licensing problem,

please open a **private security advisory** (Security → Report a vulnerability) or email the
maintainer rather than filing a public issue. Expect an answer within 7 days. Facts about
implementation bugs (not leaks/credentials) are welcome as normal issues.
