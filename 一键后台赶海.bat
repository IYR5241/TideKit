@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "app=%~dp0StarryCoastSuite.exe"
if not exist "%app%" set "app=%~dp0desktop_clone\publish\StarryCoastSuite.exe"
if not exist "%app%" (
  echo 找不到 StarryCoastSuite.exe，请先运行 scripts\build.ps1
  pause
  exit /b 1
)
start "" "%app%" --auto-beachcombing
