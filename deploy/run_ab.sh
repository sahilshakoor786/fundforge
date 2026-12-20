#!/bin/bash
# Rule A/B test on real history; waits for the research jobs so the small server is not overloaded.
cd /opt/fundforge/app || exit 0
while pgrep -f "[r]un_research.sh" >/dev/null || pgrep -f "[m] fundforge -c config/paper_3day.yaml backtest" >/dev/null; do sleep 60; done
sudo -u fundforge .venv/bin/python -m fundforge -c config/paper_3day.yaml ab-test > reports/ab_test_log.txt 2>&1
