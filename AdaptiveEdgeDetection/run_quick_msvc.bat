@echo off
cd /d "%~dp0"
python run_all_tests.py --quick --engines java cpp python --cpp-compiler msvc --warmup 3 --runs 5 %*
exit /b %errorlevel%
