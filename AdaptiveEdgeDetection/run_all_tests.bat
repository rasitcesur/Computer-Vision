@echo off
cd /d "%~dp0"
python run_all_tests.py --native --no-std --cpp-compiler msvc %*
exit /b %errorlevel%
