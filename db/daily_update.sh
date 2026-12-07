#!/usr/bin/env bash
# 每日/每周更新：补最近 N 个自然日 -> 重建 -> 体检
# 用法: bash daily_update.sh 5
set -e
cd /d/tf3/db
N=${1:-5}
PY_SYS=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe
PY_VENV=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8

echo "==== 1/5 期权 (SHFE/CZCE/GFEX) 最近 $N 天"
$PY_SYS backfill.py opt --ex all --days $N
echo "==== 2/5 期货逐合约 (CZCE/SHFE/INE) 最近 $N 天"
$PY_SYS backfill.py fut --ex all --days $N
echo "==== 3/5 中金所 期权+期货 最近 $N 天"
$PY_SYS backfill.py cffex --days $N
echo "==== 4/5 大商所逐合约 + 新浪主连"
$PY_SYS backfill.py fut-sina
$PY_SYS backfill.py main
echo "==== 5/5 重建 + 体检"
$PY_VENV build.py
$PY_VENV derive.py
$PY_VENV qa.py
echo "==== DONE: tables/ 已更新"
