@echo off
setlocal
cd /d "%~dp0"
python run_all_tests.py %*
exit /b %errorlevel%
