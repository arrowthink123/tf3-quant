#!/usr/bin/env bash
cd /d/tf3/db
PY=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe
export PYTHONIOENCODING=utf-8
echo "=== FUT czce 2018-01-01 ~ 2021-12-31 ==="; $PY backfill.py fut --ex czce --from 2018-01-01 --to 2021-12-31
echo "=== FUT shfe 2018-01-01 ~ 2021-12-31 ==="; $PY backfill.py fut --ex shfe --from 2018-01-01 --to 2021-12-31
echo "=== FUT ine  2018-01-01 ~ 2021-12-31 ==="; $PY backfill.py fut --ex ine  --from 2018-01-01 --to 2021-12-31
echo "=== DONE ==="
