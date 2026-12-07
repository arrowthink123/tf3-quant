@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================
echo   TF3 四腿组合回放终端
echo   启动后请保持这个黑窗口开着（关掉=服务停止）
echo ============================================
start "" http://127.0.0.1:8790
python -X utf8 -m sim.legs_server 8790
pause
