@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "app=%~dp0TideKit.exe"
if not exist "%app%" set "app=%~dp0desktop_clone\publish\TideKit.exe"
if not exist "%app%" (
  echo 找不到 TideKit.exe，请先运行 scripts\build.ps1
  pause
  exit /b 1
)
start "" "%app%" --auto-coastal-fish
