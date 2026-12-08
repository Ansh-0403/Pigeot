@echo off
rem Double-click to start the PIGEOT demo. It opens in your browser; close this window to stop it.
cd /d "%~dp0"
title PIGEOT demo
".venv\Scripts\python.exe" scripts\app.py
if errorlevel 1 pause
