@echo off
REM ==========================================================================
REM  ��פ CTP ����ɼ���P0-3���������Զ�������ÿ���Զ����� tick + 1m/5m ��
REM
REM  �÷���
REM     db\start_md.bat                -> ǰ̨��פ���ش��ڼ�ͣ��
REM     db\start_md.bat bg             -> ��̨��������־д db\raw\tick\md_console.log��
REM
REM  ˵����2026-11-17 ʵ�⣩��
REM    * SimNow ����ǰ�ò�У������ -> �����뽻�׿ɽ���ɼ�����Ҫ��ʵƾ֤
REM    * 500ms һ�ʣ�1-5 ����11 ����ԼԼ 12 ��/�룬һ��Լ 2 ���� / 3~5 MB
REM    * ÿ���Ӻϳ� bars1m�����̺��� db.merge_bars1m �ϲ������
REM ==========================================================================
setlocal
set DB=%~dp0
set PY=%DB%..\python
set LOGDIR=%DB%raw\tick
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

REM --- �ɼ���Լ��IF/IH/IM ���� + MO/IO/HO ��ƽֵ���ٵ��� ---------------------
if "%TF3_MD_INSTR%"=="" (
  set INSTR=IF2612,IH2612,IM2612,MO2612-C-6300,MO2612-P-6300,IO2612-C-3950,IO2612-P-3950,HO2612-C-2750,HO2612-P-2750
) else (
  set INSTR=%TF3_MD_INSTR%
)

set FRONT=tcp://182.254.243.31:30011
set BROKER=0001
set INVESTOR=SIMNOW_DEMO_ID
if "%CTP_PASSWORD%"=="" set CTP_PASSWORD=1

set PYTHONIOENCODING=utf-8
cd /d "%DB%.."

if /i "%1"=="bg" (
  echo [md] ��̨��������־ %LOGDIR%\md_console.log
  start "tf3-md" /min cmd /c "db\start_md.bat run >> %LOGDIR%\md_console.log 2>&1"
  exit /b 0
)

echo [md] ��Լ %INSTR%
echo [md] ǰ�� %FRONT%  �˺� %INVESTOR%  �������� CTP_PASSWORD��SimNow ��У�飩
echo [md] ÿ 300 �����̣�ͬʱ�ۺ� 1m/5m �ߣ�Ctrl+C ֹͣ

:loop
"%PY%" -m db.ctp_md --loop --flush-sec 300 --bars 1,5 ^
    --instruments %INSTR% --front %FRONT% --broker %BROKER% --investor %INVESTOR%
echo [md] �ɼ��˳���code=%errorlevel%����30 �������...
"%SystemRoot%\System32\timeout.exe" /t 30 /nobreak >nul
goto loop
