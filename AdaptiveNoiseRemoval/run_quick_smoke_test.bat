@echo off
cd /d "%~dp0"
python run_all_tests.py --quick --skip-real %*
exit /b %errorlevel%
