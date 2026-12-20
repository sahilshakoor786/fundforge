#!/bin/bash
# Runs as root on the server after each code update (called by fundforge-update).
git config --system --add safe.directory /opt/fundforge/app 2>/dev/null
cd /opt/fundforge/app || exit 0
# (Re)run the one-time real-data backtest if it has no results yet.
if ! grep -q "mean daily IC" reports/backtest_output.txt 2>/dev/null; then
  sudo -u fundforge nohup .venv/bin/python -m fundforge -c config/paper_3day.yaml backtest > reports/backtest_output.txt 2>&1 &
fi
