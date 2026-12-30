@echo off
cd /d "%~dp0"
python BCI_Assistent.py
if errorlevel 1 pause
