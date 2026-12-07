@echo off
REM ==========================================================================
REM  autoexec ȫ��·һ���ű�
REM
REM  �÷���
REM     autoexec\run_daily.bat check      ��ǰ��ȷ�� tick �ɼ����ܡ���������
REM     autoexec\run_daily.bat preopen    09:05 ��ǰ���ɼ��Լ� + TimesFM բ��
REM     autoexec\run_daily.bat intraday   09:30 ���У����ý���ı����Զ�������ֽ��/�Žӣ�
REM     autoexec\run_daily.bat close      15:10 ���̣�����Ƶ�� + ȫ��·�����쵥
REM     autoexec\run_daily.bat report     ���⣺�ѵ���ɽ�/���������
REM
REM  ˵����
REM   * intraday Ĭ�� paper��ֽ�棩��Ҫ���������װ� BROKER �ĳ� bridge
REM   * close �� --integrate full ���� db\daily_update.bat��3~8 ���ӣ�akshare ������ã�
REM   * ���в����� autoexec\out\pipeline\ ��
REM ==========================================================================
setlocal
chcp 936 >nul
set DB=%~dp0..
set PY=%DB%\python
set MODE=%1
set BROKER=paper
set PYTHONIOENCODING=utf-8
cd /d "%DB%"

if "%MODE%"=="" goto usage

if /i "%MODE%"=="check" (
  "%PY%" -m autoexec pipeline --stages collect --start-collector
  goto done
)

if /i "%MODE%"=="preopen" (
  "%PY%" -m autoexec pipeline --stages collect,forecast --start-collector --continue-on-error
  goto done
)

if /i "%MODE%"=="intraday" (
  "%PY%" -m autoexec pipeline --stages plan,execute,record,report --plan-source auto --broker %BROKER% --feed ctp
  goto done
)

if /i "%MODE%"=="close" (
  for /f "tokens=1-3 delims=/- " %%a in ("%DATE%") do set TODAY=%%a-%%b-%%c
  "%PY%" -m autoexec pipeline --date %TODAY% --stages collect,integrate,forecast,select,plan --integrate full --plan-source regenerate --continue-on-error
  goto done
)

if /i "%MODE%"=="report" (
  "%PY%" -m autoexec pipeline --stages record,report
  goto done
)

:usage
echo �÷�: run_daily.bat check^|preopen^|intraday^|close^|report
exit /b 1

:done
echo ==== autoexec %MODE% ���� code=%errorlevel%
exit /b %errorlevel%
