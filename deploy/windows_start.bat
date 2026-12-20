@echo off
REM Runs FundForge on Windows. For 24/7 use, add this to Task Scheduler with
REM "Run whether user is logged on or not" and "Restart on failure".
REM A laptop that sleeps will miss trades - a small always-on server is better.
cd /d %~dp0\..
if not exist .venv (python -m venv .venv && .venv\Scripts\pip install -r requirements.txt)
.venv\Scripts\python -m fundforge run
