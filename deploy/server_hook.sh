#!/bin/bash
# Runs as root on the server after each code update (called by fundforge-update).
git config --system --add safe.directory /opt/fundforge/app 2>/dev/null
cd /opt/fundforge/app || exit 0
# Check for code updates every 5 minutes (was 15).
cat > /etc/cron.d/fundforge <<'CRON'
*/10 * * * * root /usr/local/bin/fundforge-snapshot
*/5 * * * * root /usr/local/bin/fundforge-update
CRON
PY=.venv/bin/python
CFG=config/paper_3day.yaml
# (Re)run the real-data backtest if it has no results yet, or lacks a market now switched on.
if ! grep -q "mean daily IC" reports/backtest_output.txt 2>/dev/null || ! grep -q "=== HK" reports/backtest_output.txt 2>/dev/null; then
  if ! pgrep -f "[m] fundforge -c config/paper_3day.yaml backtest" >/dev/null; then
    [ -f reports/backtest_output.txt ] && cp reports/backtest_output.txt reports/backtest_output_nse_us.txt
    sudo -u fundforge nohup $PY -m fundforge -c $CFG backtest > reports/backtest_output.txt 2>&1 &
  fi
fi
# News-event study (orders/contracts, approvals, results...): run once per version, after the backtest.
pkill -f "while pgrep -f 'fundforge" 2>/dev/null   # an earlier waiting loop that matched itself
if ! grep -q "event-study v2" reports/event_study.txt 2>/dev/null && ! pgrep -f "[r]un_event_study.sh" >/dev/null \
   && ! pgrep -f "[m] fundforge -c config/paper_3day.yaml event-study" >/dev/null; then
  nohup bash deploy/run_event_study.sh >/dev/null 2>&1 &
fi
