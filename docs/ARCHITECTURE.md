# Architecture

Four layers, one rule: **research code may be messy, the money path may not.**

```
┌──────────────────────────────────────────────────────────────────────┐
│ 4. Dispatch / execution        execution/  autoexec/                 │
│    CTP sessions, paper & bridge OMS, daily runner, kill switches     │
├──────────────────────────────────────────────────────────────────────┤
│ 3. Replay & UX                 sim/                                  │
│    single-symbol terminal (8765) · four-leg book (8790) ·            │
│    multi-symbol shared account (8766) · plan wizard (8800)           │
├──────────────────────────────────────────────────────────────────────┤
│ 2. Portfolio & sizing          portfolio/  tf_leg_lab/               │
│    six legs, k constraints, risk budget, brakes, spec documents      │
│    cs1000/  — equity index enhancement (scoring → live portfolio)    │
├──────────────────────────────────────────────────────────────────────┤
│ 1. Data & models               db/  finetune_timesfm3/  tf3lib.py    │
│    free-source backfill, derived panels, QA, TimesFM eval & LoRA     │
└──────────────────────────────────────────────────────────────────────┘
```

## Module map

| Path | Lines | Role | Key entry points |
|---|---:|---|---|
| `db/` | ~6k | fetch → normalise → derive → QA | `backfill.py`, `build.py`, `derive.py`, `qa.py`, `daily_update.bat` |
| `tf3lib.py` | ~350 | TimesFM loading/inference wrapper | `get_model()`, `predict()` |
| `finetune_timesfm3/` | ~4k | LoRA fine-tune + evaluation harness | `code/ft_lora_train.py`, `code/ft_eval*.py` |
| `portfolio/` | ~12k | six legs, weighting, capital, brakes, shadow book | `four_leg_opt.py`, `vol_brake.py`, `positions_snapshot.py`, `combine5.py` |
| `cs1000/` | ~6k | CSI-1000 scoring, official-weight backtest, live basket | `signals.py`, `backtest_official.py`, `live_portfolio_official.py` |
| `tf_leg_lab/` | ~10k | research lab + report builders (PDF) | `docsuite.py`, `doc_01..06*.py`, `four_leg_report.py` |
| `sim/` | ~4k | replay engines, strategies, servers, pages | `engine.py`, `multi.py`, `server.py`, `legs_server.py`, `multi_server.py` |
| `execution/` | ~5k | CTP probes, paper/bridge OMS, daily run | `ctp_session.py`, `ctp_probe.py`, `run_daily.py` |
| `autoexec/` | ~2k | broker abstraction + order management | `broker.py`, `engine.py`, `oms.py` |

## The three terminals (and why three)

| Terminal | Question it answers | Engine |
|---|---|---|
| 8765 single-symbol practice | "what does one product do while I trade it by hand?" | `sim/engine.py` (one account, one symbol) |
| 8790 four-leg book | "what did the **actual configured book** do, day by day?" | `sim/legs_server.py` over a pre-built book (`sim/build_book.py`) |
| 8766 multi-symbol shared account | "what happens when **N products compete for one pile of cash**?" | `sim/multi.py` (`MultiEngine`, shared cash/margin, union timeline) |

8765/8766 both fill at next-bar-open with 1-tick slippage; 8790 replays a pre-computed book and is
read-only by design (you cannot trade a historical book).

**Consistency guarantee:** `sim.multi` reproduces `sim.engine` trade-for-trade on a single symbol
(258/258 fills, identical equity to the cent) — see `sim/multi_check.py` and `tests/`.

## The CTP path (and why it is behind a flag)

`execution/` talks to CTP (Chinese futures) through `openctp-ctp`. It is useful as **evidence**
(login matrices, `4:用户不活跃` vs `63:客户端认证失败` diagnosis, settlement-confirm quirks) but it is
not a production OMS:

```
python -m execution.ctp_probe --front <front> --broker <id> --investor <id> --password <pw>
python -m autoexec selftest              # 23 checks, no network
```

Credentials never live in the repo: `execution/out/live/ctp.json` is git-ignored and every field can
be passed as a CLI flag or environment variable instead. See `SECURITY.md`.

## Report generation

Every PDF in `docs/reports/` is produced by a script, not by hand:

| Report | Script |
|---|---|
| 01–06 system spec (39 pages) | `tf_leg_lab/doc_01_combo.py` … `doc_06_optionlib.py` (common base `docsuite.py`) |
| four-leg optimum / portfolio health | `tf_leg_lab/four_leg_report.py`, `portfolio/four_leg_opt.py` |
| volatility brake | `portfolio/vol_brake.py --report` |
| multi-symbol account | `sim/multi_check.py` → `sim/multi_report.py` |
| position snapshot | `portfolio/positions_snapshot.py` → `portfolio/snapshot_report_now.py` |
| replay terminals | `sim/legs_report.py`, `sim/doc_report.py` |

Markdown → HTML → PDF is done with headless Edge (`portfolio/rpt.py::save_report`), so no LaTeX or
weasyprint dependency is needed on Windows.

## Conventions

- Outputs go to `<module>/out/` and are git-ignored; reports land in `报告归档_<date>_<topic>/`.
- `python -m <pkg>.<module>` from the repo root; `BASE` is derived from `__file__`
  (`Path(__file__).resolve().parents[n]`), so the tree is relocatable.
- Chinese is used for domain terms and log entries; identifiers and docstrings stay English.
