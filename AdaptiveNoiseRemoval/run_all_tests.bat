@echo off
cd /d "%~dp0"
python run_all_tests.py --cpp-compiler auto --warmup 5 --runs 20 %*
exit /b %errorlevel%
