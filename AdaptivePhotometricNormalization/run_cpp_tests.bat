@echo off
setlocal
cd /d "%~dp0"
python run_all_tests.py --engines cpp %*
exit /b %errorlevel%
