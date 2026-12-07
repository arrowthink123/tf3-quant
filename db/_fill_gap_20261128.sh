#!/usr/bin/env bash
set -x
cd /d/tf3/db
export PYTHONIOENCODING=utf-8
PY=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe
$PY backfill.py opt --ex all --from 2026-11-19 --to 2026-11-28
$PY backfill.py fut --ex all --from 2026-11-19 --to 2026-11-28
$PY backfill.py cffex --from 2026-11-19 --to 2026-11-28
$PY backfill.py fut-sina
$PY backfill.py main --from 2026-11-19 --to 2026-11-28
echo ALLDONE
