@echo off
rem AgenticDevice-GaN web console - standalone start (no terminal/session needed)
rem Usage: run.bat [port] [language]
rem   port      default 8090
rem   language  zh (default) | en  -- controls UI, agent prompts and log language
rem Examples:
rem   run.bat            (zh, port 8090)
rem   run.bat 8090 en    (English, port 8090)
setlocal
cd /d "%~dp0"
if "%~1"=="" (set PORT=8090) else (set PORT=%~1)
set LANG=%~2
if "%LANG%"=="" set LANG=%AGENTIC_GAN_PROMPT_LANG%
if "%LANG%"=="" set LANG=zh
set AGENTIC_GAN_PROMPT_LANG=%LANG%

if exist "%~dp0..\llm.env" for /f "usebackq eol=# tokens=1,* delims==" %%a in ("%~dp0..\llm.env") do if not "%%a"=="" set "%%a=%%b"

set PYEXE=pythonw
if exist "%~dp0..\..\..\.venv\Scripts\pythonw.exe" set PYEXE=%~dp0..\..\..\.venv\Scripts\pythonw.exe
start "" "%PYEXE%" "%~dp0server.py" --port %PORT%
echo AgenticDevice-GaN console (language=%LANG%) -^> http://127.0.0.1:%PORT%
