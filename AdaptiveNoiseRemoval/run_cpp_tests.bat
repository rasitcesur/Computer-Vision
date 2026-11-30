@echo off
cd /d "%~dp0"
python run_cpp_tests.py %*
exit /b %ERRORLEVEL%
