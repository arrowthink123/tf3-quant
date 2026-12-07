#!/usr/bin/env bash
cd /d/tf3/db
PY=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe
export PYTHONIOENCODING=utf-8
echo "=== CZCE 2017-04-19 ~ 2020-12-31 ==="; $PY backfill.py opt --ex czce --from 2017-04-19 --to 2020-12-31
echo "=== SHFE 2018-09-21 ~ 2020-12-31 ==="; $PY backfill.py opt --ex shfe --from 2018-09-21 --to 2020-12-31
echo "=== GFEX 2022-12-22 ~ 2026-11-02 ==="; $PY backfill.py opt --ex gfex --from 2022-12-22 --to 2026-11-02
echo "=== DONE ==="
