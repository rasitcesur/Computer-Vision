@echo off
cd /d "%~dp0"
python run_all_tests.py --quick --no-std --cpp-compiler msvc --warmup 3 --runs 5 %*
exit /b %errorlevel%
