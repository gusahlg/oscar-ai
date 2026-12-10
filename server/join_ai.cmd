@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0join_ai.ps1" %*
exit /b %ERRORLEVEL%
