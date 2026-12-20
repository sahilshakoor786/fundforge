#!/bin/bash
# Runs as root on the server after each code update (called by fundforge-update).
git config --system --add safe.directory /opt/fundforge/app 2>/dev/null
cd /opt/fundforge/app || exit 0
# (Re)run the real-data backtest if it has no results yet, or lacks a market
# that is now switched on (HK/China was added on 20 Dec).
if ! grep -q "mean daily IC" reports/backtest_output.txt 2>/dev/null || ! grep -q "=== HK" reports/backtest_output.txt 2>/dev/null; then
  [ -f reports/backtest_output.txt ] && cp reports/backtest_output.txt reports/backtest_output_nse_us.txt
  sudo -u fundforge nohup .venv/bin/python -m fundforge -c config/paper_3day.yaml backtest > reports/backtest_output.txt 2>&1 &
fi
