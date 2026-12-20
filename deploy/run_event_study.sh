#!/bin/bash
# Waits for any running backtest to finish, then runs the news-event study once.
cd /opt/fundforge/app || exit 0
while pgrep -f "[m] fundforge -c config/paper_3day.yaml backtest" >/dev/null; do sleep 30; done
sudo -u fundforge .venv/bin/python -m fundforge -c config/paper_3day.yaml event-study > reports/event_study_log.txt 2>&1
chown fundforge:fundforge reports/event_study_log.txt 2>/dev/null
