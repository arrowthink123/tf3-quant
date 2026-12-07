@echo off
cd /d "%~dp0.."
start "" http://127.0.0.1:8765
python -X utf8 -m sim.server --port 8765
