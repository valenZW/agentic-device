@echo off
rem AgenticDevice Launcher
rem Interactively choose the model family and language, then start the Web console.
rem Non-interactive use:  start.bat <gan|silicon> <zh|en> [port]
rem
rem The console exits by itself ~30s after every page is closed, so a normal
rem launch finds the port free and always starts in the language just chosen.
rem If a console is still running (page open), it is stopped and restarted in
rem the chosen language; open tabs reload themselves.
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
set "LOG=%~dp0start.log"

set MODEL=%~1
set LANG=%~2
set PORT=%~3
if not defined PORT set PORT=8090

if not defined MODEL (
  echo.
  echo Select model family:
  echo   1^) GaN HEMT      ^(AgenticDevice-GaN^)
  echo   2^) Silicon CMOS  ^(AgenticDevice-Si, planned^)
  echo.
  set /p CHOICE=Enter 1 or 2 [1]:
  if not defined CHOICE set CHOICE=1
  if "!CHOICE!"=="1" (set MODEL=gan) else (set MODEL=silicon)
)
if not defined LANG (
  echo.
  echo Select language:
  echo   1^) Chinese  ^(zh^)
  echo   2^) English  ^(en^)
  echo.
  set /p CHOICE2=Enter 1 or 2 [1]:
  if not defined CHOICE2 set CHOICE2=1
  if "!CHOICE2!"=="1" (set LANG=zh) else (set LANG=en)
)
echo [%date% %time%] launch MODEL=!MODEL! LANG=!LANG! PORT=!PORT! >> "%LOG%"

if /i "!MODEL!"=="gan" goto :gan
if /i "!MODEL!"=="silicon" (
  echo [!] Silicon module ^(AgenticDevice-Si^) is planned but not implemented yet.
  echo [%date% %time%] silicon planned - exit >> "%LOG%"
  goto :done
)
echo [!] Unknown model family: !MODEL!  ^(use gan or silicon^)
echo [%date% %time%] unknown model !MODEL! >> "%LOG%"
goto :done

:gan
if not exist "%~dp0modules\gan\webui\run.bat" (
  echo [!] GaN module not found: modules\gan\webui\run.bat
  echo [%date% %time%] ERROR gan module missing >> "%LOG%"
  goto :done
)

rem Any instance on the port is stopped first: a leftover one may run in another
rem language, and a fresh start is the only way to guarantee the choice applies.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if errorlevel 1 (
  echo [i] Port %PORT% is in use - stopping the old console ...
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0modules\gan\webui\stop.ps1" -Port %PORT%
  echo [%date% %time%] stopped old console on %PORT% >> "%LOG%"
)

call "%~dp0modules\gan\webui\run.bat" %PORT% %LANG%
echo [%date% %time%] starting console on %PORT% lang=%LANG% >> "%LOG%"

rem Wait until the console answers AND reports the requested language (~15s max).
rem A stale instance on the port would answer with the wrong lang and time out.
powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:%PORT%/status' -TimeoutSec 1; if ($r.lang -eq '%LANG%') { exit 0 } } catch { }; Start-Sleep -Milliseconds 250 }; exit 1"
if errorlevel 1 (
  echo.
  echo [!] Console did not come up on port %PORT% with language=%LANG%.
  echo     Try running modules\gan\webui\run.bat manually to see the error.
  echo [%date% %time%] ERROR console did not report lang=%LANG% on %PORT% >> "%LOG%"
  goto :done
)
echo [%date% %time%] console up on %PORT% lang=%LANG% >> "%LOG%"
start "" "http://127.0.0.1:%PORT%/"
echo.
echo Console is running: http://127.0.0.1:%PORT%/   (language=%LANG%^)
echo It stops automatically ~30s after all pages are closed.

:done
rem Keep the window open when launched by double-click (interactive).
if "%~1"=="" pause >nul
exit /b 0