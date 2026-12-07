@echo off
REM 分钟数据日常累积（关键：新浪 1m 只给 1023 根 ≈ 4 个交易日，漏一天丢一天）
REM 建议：交易日 15:35 与 23:35 各跑一次（任务计划程序）
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
python -m db.minute_collect --periods 1,5,15,30,60 --workers 4
python -m db.minute_collect --stat
echo [%date% %time%] minute collect done >> db\minute_daily.log
