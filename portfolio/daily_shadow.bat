@echo off
REM 趋势加强版影子账本 —— 每日自动跑（2026-11-30 建立）
REM 依赖：db/tables 已更新到最新交易日（先跑数据刷新，再跑本脚本）
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."

echo [%date% %time%] start >> portfolio\out\shadow_daily.log

<repo>\python -m portfolio.build_trend_leg >> portfolio\out\shadow_daily.log 2>&1
<repo>\python -m portfolio.shadow --config portfolio\shadow_trend25.json --capital 11000000 >> portfolio\out\shadow_daily.log 2>&1

echo [%date% %time%] done >> portfolio\out\shadow_daily.log
