@echo off
REM ==========================================================================
REM  Daily data update (native Windows, no WSL/bash needed)
REM  Usage:  daily_update.bat 5      -> backfill last 5 calendar days
REM          daily_update.bat        -> default 3 days
REM
REM  Same steps as daily_update.sh:
REM    options(SHFE/CZCE/GFEX) -> futures per-contract -> CFFEX
REM    -> DCE/Sina main -> rebuild + QA
REM  Fetching uses system Python 3.12 (akshare), rebuild uses tf3 .venv
REM ==========================================================================
setlocal
set N=%1
if "%N%"=="" set N=3

set DB=%~dp0
set PY_SYS=C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe
set PY_VENV=%DB%..\python

set PYTHONIOENCODING=utf-8
cd /d %DB%

if not exist "%PY_SYS%" (
  echo [ERROR] system python not found: %PY_SYS%
  exit /b 1
)
if not exist "%PY_VENV%" (
  echo [ERROR] venv not found: %PY_VENV%
  exit /b 1
)

echo ==== 1/5 options (SHFE/CZCE/GFEX), last %N% days
"%PY_SYS%" backfill.py opt --ex all --days %N%
if errorlevel 1 echo [WARN] opt had failures, continue

echo ==== 2/5 futures per contract (CZCE/SHFE/INE), last %N% days
"%PY_SYS%" backfill.py fut --ex all --days %N%
if errorlevel 1 echo [WARN] fut had failures, continue

echo ==== 3/5 CFFEX options+futures, last %N% days
"%PY_SYS%" backfill.py cffex --days %N%
if errorlevel 1 echo [WARN] cffex had failures, continue

echo ==== 4/5 DCE per contract + Sina main
"%PY_SYS%" backfill.py fut-sina
if errorlevel 1 echo [WARN] fut-sina had failures, continue
"%PY_SYS%" backfill.py main
if errorlevel 1 echo [WARN] main had failures, continue

echo ==== 5/5 rebuild + QA
"%PY_VENV%" build.py
if errorlevel 1 goto failed
"%PY_VENV%" derive.py
if errorlevel 1 goto failed
"%PY_VENV%" qa.py
if errorlevel 1 goto failed


echo ==== 6/6 bars1m merge (CTP tick -> 1m table, P2)
"%PY_VENV%" -m db.merge_bars1m
if errorlevel 1 echo [WARN] bars1m merge failed (tick 没采到就忽略)

echo ==== 7/7 sina minute snapshot (web_minute_{1,5,15}m)
REM 1m 只装得下 3~4 天，漏跑一天就永久丢；收盘 15:35 和夜盘 23:35 各跑一次最稳
"%PY_VENV%" -m db.sina_minute --hot 45 --periods 1,5,15
if errorlevel 1 echo [WARN] sina_minute failed (网络/限流，改天补跑)

echo ==== DONE: tables updated
exit /b 0

:failed
echo [ERROR] rebuild/QA failed, tables may be half-updated
exit /b 1
