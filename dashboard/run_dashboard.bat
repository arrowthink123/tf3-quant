@echo off
REM ==========================================================================
REM  tf3 ���ӻ���壺������� http://127.0.0.1:8710
REM
REM  �÷���
REM     dashboard\run_dashboard.bat            ǰ̨���У��ش��ڼ�ͣ��
REM     dashboard\run_dashboard.bat bg         ��̨���У���־ dashboard\out\server.log��
REM     dashboard\run_dashboard.bat bg 9000    ���˿�
REM ==========================================================================
setlocal
set DB=%~dp0..
set PY=%DB%\python
set PORT=8710
if not "%2"=="" set PORT=%2
set PYTHONIOENCODING=utf-8
cd /d "%DB%"

if /i "%1"=="bg" (
  if not exist "%DB%\dashboard\out" mkdir "%DB%\dashboard\out"
  echo [dash] ��̨���� http://127.0.0.1:%PORT%  ��־ dashboard\out\server.log
  start "tf3-dash" /min cmd /c ""%PY%" -m dashboard --port %PORT% --open >> "%DB%\dashboard\out\server.log" 2>&1"
  exit /b 0
)

"%PY%" -m dashboard --port %PORT% --open
