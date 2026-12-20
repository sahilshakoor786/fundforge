#!/bin/bash
# Research jobs, one after another, each only if its current version has not run yet.
cd /opt/fundforge/app || exit 0
PY=".venv/bin/python -m fundforge -c config/paper_3day.yaml"
while pgrep -f "[m] fundforge -c config/paper_3day.yaml backtest" >/dev/null; do sleep 30; done
sudo -u fundforge $PY source-check > /dev/null 2>&1
if ! grep -q "event-study v3" reports/event_study.txt 2>/dev/null; then
  sudo -u fundforge $PY event-study > reports/event_study_log.txt 2>&1
fi
if ! grep -q "news-model v2" reports/news_model.txt 2>/dev/null; then
  sudo -u fundforge nice -n 15 $PY news-model --months 60 > reports/news_model_log.txt 2>&1
fi
chown fundforge:fundforge reports/*.txt 2>/dev/null
