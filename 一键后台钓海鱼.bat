@echo off
setlocal
cd /d "%~dp0"
set "app=%~dp0TideKit.exe"
if not exist "%app%" set "app=%~dp0desktop_clone\publish\TideKit.exe"
if not exist "%app%" (
  chcp 65001 >nul
  echo 找不到 TideKit.exe，请先运行 scripts\build.ps1
  pause
  exit /b 1
)
if "%TIDEKIT_DRYRUN%"=="1" (
  echo DRYRUN_OK="%app%" --auto-coastal-fish
  exit /b 0
)
start "" "%app%" --auto-coastal-fish
exit /b %errorlevel%
