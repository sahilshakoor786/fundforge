#!/bin/bash
# Runs as root on the server after each code update (called by fundforge-update).
git config --system --add safe.directory /opt/fundforge/app 2>/dev/null
cd /opt/fundforge/app || exit 0
# 2 GB swap so a big training job can never push the trading engine out of memory (1 GB server).
if ! swapon --show 2>/dev/null | grep -q /swapfile; then
  [ -f /swapfile ] || { fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null; }
  swapon /swapfile 2>/dev/null
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  sysctl -qw vm.swappiness=10
fi
{ swapon --show; free -m; } > reports/memory.txt 2>&1
# Check for code updates every 5 minutes (was 15).
# All times are INDIA time (the server clock is set to Asia/Kolkata). On 24 Dec four lines still had UTC hours.
timedatectl set-timezone Asia/Kolkata 2>/dev/null
cat > /etc/cron.d/fundforge <<'CRON'
*/10 * * * * root /usr/local/bin/fundforge-snapshot
*/5 * * * * root /usr/local/bin/fundforge-update
30 10 * * 0 root pgrep -f "[m] fundforge -c config/paper_3day.yaml news-model" >/dev/null || { cd /opt/fundforge/app && sudo -u fundforge .venv/bin/python -m fundforge -c config/paper_3day.yaml news-model --months 1 > reports/news_model_weekly_log.txt 2>&1; }
40 14 * * 1-5 fundforge cd /opt/fundforge/app && .venv/bin/python -m fundforge -c config/paper_3day.yaml ipo-desk --early > reports/ipo_desk_early.txt 2>&1
5 16 * * 1-5 fundforge cd /opt/fundforge/app && .venv/bin/python -m fundforge -c config/paper_3day.yaml ipo-desk > reports/ipo_desk_log.txt 2>&1
12 19-23 * * 1-5 fundforge /usr/local/bin/fundforge-foreign >/dev/null 2>&1
12 0-2 * * 2-6 fundforge /usr/local/bin/fundforge-foreign >/dev/null 2>&1
17 10,12,14 * * 1-5 fundforge cd /opt/fundforge/app && python3 fundforge/zerodha_pot.py check >/dev/null 2>&1
50 15 * * 1-5 fundforge cd /opt/fundforge/app && nice -n 15 .venv/bin/python -m fundforge -c config/paper_3day.yaml movers > reports/movers_log.txt 2>&1
45 6 * * 2-6 fundforge cd /opt/fundforge/app && nice -n 15 .venv/bin/python -m fundforge -c config/paper_3day.yaml movers > reports/movers_log.txt 2>&1
CRON
# Real money switched on: new code comes in only when Sahil types fundforge-update himself.
[ -f /etc/fundforge/updates.off ] && sed -i '/fundforge-update/d' /etc/cron.d/fundforge
PY=.venv/bin/python
CFG=config/paper_3day.yaml
# (Re)run the real-data backtest if it has no results yet, or lacks a market now switched on.
if ! grep -q "mean daily IC" reports/backtest_output.txt 2>/dev/null || ! grep -q "=== HK" reports/backtest_output.txt 2>/dev/null; then
  if ! pgrep -f "[m] fundforge -c config/paper_3day.yaml backtest" >/dev/null; then
    [ -f reports/backtest_output.txt ] && cp reports/backtest_output.txt reports/backtest_output_nse_us.txt
    sudo -u fundforge nohup $PY -m fundforge -c $CFG backtest > reports/backtest_output.txt 2>&1 &
  fi
fi
# Status page also on port 80 (read-only, same token path) so it can be read without Sahil's PC.
cat > /etc/systemd/system/fundforge-web80.service <<'UNIT'
[Unit]
Description=FundForge read-only report page on port 80
After=network-online.target
[Service]
Type=simple
User=fundforge
AmbientCapabilities=CAP_NET_BIND_SERVICE
ExecStart=/usr/bin/python3 -m http.server 80 --bind 0.0.0.0 --directory /srv/www
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
ufw allow 80/tcp >/dev/null 2>&1 || true
systemctl daemon-reload
systemctl enable --now fundforge-web80 >/dev/null 2>&1
# Event trader (paper): its own service, separate from the main engine.
cat > /etc/systemd/system/fundforge-events.service <<UNIT
[Unit]
Description=FundForge news-event trader (paper)
After=network-online.target
Wants=network-online.target
[Service]
Type=simple
User=fundforge
WorkingDirectory=/opt/fundforge/app
ExecStart=/opt/fundforge/app/.venv/bin/python -m fundforge -c config/paper_3day.yaml event-run
Restart=always
RestartSec=60
Environment=PYTHONUNBUFFERED=1
[Install]
WantedBy=multi-user.target
UNIT
grep -q "fundforge-events" /usr/local/bin/fundforge-update || \
  sed -i 's/  systemctl restart fundforge$/  systemctl restart fundforge fundforge-events/' /usr/local/bin/fundforge-update
systemctl daemon-reload
systemctl enable fundforge-events >/dev/null 2>&1
systemctl restart fundforge-events
# copy the event trader's log lines into the status page
grep -q "events_log" /usr/local/bin/fundforge-snapshot || \
  sed -i 's#^chown fundforge:fundforge reports/\*.txt#journalctl -u fundforge-events -n 200 --no-pager > reports/events_log.txt 2>/dev/null\nchown fundforge:fundforge reports/*.txt#' /usr/local/bin/fundforge-snapshot
# Quick trader (pretend money, same-day buying and selling): test the rules once, then trade the best one live.
cat > /etc/systemd/system/fundforge-quick.service <<UNIT
[Unit]
Description=FundForge quick trader (pretend money)
After=network-online.target
[Service]
Type=simple
User=fundforge
WorkingDirectory=/opt/fundforge/app
ExecStart=/usr/bin/python3 fundforge/quick.py run
Restart=always
RestartSec=60
MemoryMax=260M
Environment=PYTHONUNBUFFERED=1
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
if ! grep -q "quick-lab v[34]" reports/quick_lab.txt 2>/dev/null && ! pgrep -f "[q]uick.py lab" >/dev/null; then
  cp reports/quick_lab.txt reports/quick_lab_v1.txt 2>/dev/null
  sudo -u fundforge nohup nice -n 10 bash -c 'python3 fundforge/quick.py lab; pkill -f "[q]uick.py run"' > reports/quick_lab_log.txt 2>&1 &
fi
grep -q "fast-lab v1" reports/quick_fast.txt 2>/dev/null || sudo -u fundforge timeout 120 python3 fundforge/quick.py fastlab > reports/quick_fast_log.txt 2>&1
systemctl enable fundforge-quick >/dev/null 2>&1; systemctl restart fundforge-quick
# Quick one-off: panic-dip study (uses cached prices, about a minute).
if ! grep -q "dip-study v1" reports/dip_study.txt 2>/dev/null; then
  sudo -u fundforge nohup .venv/bin/python -m fundforge -c config/paper_3day.yaml dip-study > reports/dip_study_log.txt 2>&1 &
fi
# Rule A/B test (spike block, industry cap, stops) after the research jobs.
if ! grep -q "ab-test v1" reports/ab_test.txt 2>/dev/null && ! pgrep -f "[r]un_ab.sh" >/dev/null; then
  nohup bash deploy/run_ab.sh >/dev/null 2>&1 &
fi
# Model lab: which version of the stock-ranking model tests best (runs once, low priority).
if ! grep -q "model-lab v1" reports/model_lab.txt 2>/dev/null && ! pgrep -f "[m] fundforge -c config/paper_3day.yaml model-lab" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG model-lab > reports/model_lab_log.txt 2>&1 &
fi
# Universe lab (NIFTY 200 vs the 60 big names) once, after the model lab, low priority.
if ! grep -q "universe-lab v1" reports/universe_lab.txt 2>/dev/null && ! pgrep -f "[u]niverse-lab" >/dev/null; then
  nohup bash -c 'while pgrep -f "[m] fundforge -c config/paper_3day.yaml model-lab" >/dev/null; do sleep 30; done; sudo -u fundforge nice -n 15 .venv/bin/python -m fundforge -c config/paper_3day.yaml universe-lab > reports/universe_lab_log.txt 2>&1' >/dev/null 2>&1 &
fi
# Pattern lab: published stock-market patterns tested on ~10 years (once per version, low priority).
PLV="pattern-lab v3"
if ! grep -q "$PLV" reports/pattern_lab.txt 2>/dev/null; then
  if ! grep -q "$PLV" reports/pattern_lab_running.txt 2>/dev/null; then
    pkill -f "fundforge.*[p]attern-lab" ; sleep 2          # an older version still running: replace it
    echo "$PLV started $(date)" > reports/pattern_lab_running.txt
    sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG pattern-lab > reports/pattern_lab_log.txt 2>&1 &
  elif ! pgrep -f "fundforge.*[p]attern-lab" >/dev/null; then
    sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG pattern-lab > reports/pattern_lab_log.txt 2>&1 &
  fi
fi
# Pattern miner: search ~1,200 new rules on 2016-21, test the best on 2022-26 (once, low priority).
if ! grep -q "pattern-miner v1" reports/pattern_miner.txt 2>/dev/null && ! pgrep -f "fundforge.*[p]attern-miner" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG pattern-miner > reports/pattern_miner_log.txt 2>&1 &
fi
# Luck check: which parts of daily moves repeat and which are chance (once, low priority).
if ! grep -q "luck-check v2" reports/luck_check.txt 2>/dev/null && ! pgrep -f "fundforge.*[l]uck-check" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG luck-check > reports/luck_check_log.txt 2>&1 &
fi
# Strategy lab: fair head-to-head of stock pickers and risk controls (once, low priority).
if ! grep -q "strategy-lab v1" reports/strategy_lab.txt 2>/dev/null && ! pgrep -f "fundforge.*[s]trategy-lab" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG strategy-lab > reports/strategy_lab_log.txt 2>&1 &
fi
# Once: re-value the saved days at real closing prices (stale-price bug found 22 Dec).
if ! grep -q "ledger-fix-1" reports/ledger_fix.txt 2>/dev/null; then
  sudo -u fundforge timeout 280 $PY -m fundforge -c $CFG remark --id ledger-fix-1 > reports/ledger_fix_log.txt 2>&1
fi
# Once, 29 Dec: read Hong Kong's close again (it was read before the closing auction was in).
if [ "$(date +%F)" = 2026-12-29 ] && [ ! -s reports/hk_again.txt ]; then
  sudo -u fundforge timeout 280 $PY -m fundforge -c $CFG daily -m HK > reports/hk_again.txt 2>&1
fi
# Reality lab: the bot's own trading code on the real small account, after every fee (once).
if ! grep -q "reality-lab v2" reports/reality_lab.txt 2>/dev/null && ! pgrep -f "fundforge.*[r]eality-lab" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG reality-lab > reports/reality_lab_log.txt 2>&1 &
fi
# Fund lab: a few broad funds against the index fund (once).
if ! grep -q "fund-lab v2" reports/fund_lab.txt 2>/dev/null; then
  [ -f reports/reality_lab.txt ] && ! [ -f reports/reality_lab_v1.txt ] && cp reports/reality_lab.txt reports/reality_lab_v1.txt
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG fund-lab > reports/fund_lab_log.txt 2>&1 &
fi
# World lab: patterns in 22 whole markets over decades, then real funds (once).
if ! grep -q "DECISION NSE" reports/world_lab.txt 2>/dev/null && ! pgrep -f "fundforge.*[w]orld-lab" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG world-lab > reports/world_lab_log.txt 2>&1 &
fi
# Why lab: eight questions on why traders lose, on real prices (once).
if ! grep -q "why-lab v1" reports/why_lab.txt 2>/dev/null && ! pgrep -f "fundforge.*[w]hy-lab" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG why-lab > reports/why_lab_log.txt 2>&1 &
fi
if ! grep -q "why-check v1" reports/why_check.txt 2>/dev/null && ! pgrep -f "fundforge.*[w]hy-" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG why-check > reports/why_check_log.txt 2>&1 &
fi
# IPO lab: worth of a small-investor IPO application (reads public pages slowly, once).
if ! grep -q "ipo-lab v4" reports/ipo_lab.txt 2>/dev/null; then
  pkill -f "fundforge.*[i]po-lab"; sleep 1               # an older version may still be asking the site: stop it
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG ipo-lab > reports/ipo_lab_log.txt 2>&1 &
fi
# IPO desk (paper): normally by cron at 4:05 pm; first run right after it is installed.
if [ ! -f reports/ipo_desk.txt ] || [ config/ipo_seen.json -nt reports/ipo_desk.txt ]; then
  sudo -u fundforge timeout 200 $PY -m fundforge -c $CFG ipo-desk > reports/ipo_desk_log.txt 2>&1
fi
# Loss lab: how often funds show a loss, by holding time (once).
if ! grep -q "loss-lab v1" reports/loss_lab.txt 2>/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG loss-lab > reports/loss_lab_log.txt 2>&1 &
fi
# One-off look at the funds' saved prices against a fresh download (22 Dec).
if [ ! -f reports/diag_funds.txt ]; then
  { for t in NIFTYBEES.NS JUNIORBEES.NS GOLDBEES.NS; do f=$(find . -name "$t.csv" -not -path "./.venv/*" | head -1); echo "== $f"; ls -la "$f"; tail -7 "$f"; done
    sudo -u fundforge timeout 90 $PY -c "import yfinance as y
for t in ['NIFTYBEES.NS','JUNIORBEES.NS','GOLDBEES.NS']:
    print(t); print(y.download(t, period='12d', auto_adjust=True, progress=False)['Close'].tail(8)); print(y.download(t, period='1d', interval='1m', auto_adjust=True, progress=False)['Close'].tail(2))"
  } > reports/diag_funds.txt 2>&1
fi
# Movers: shares that suddenly took off, whole market, watch only (by cron after each close; first run right away), and its one-time test.
if ! grep -q "looked at" reports/movers.txt 2>/dev/null || [ fundforge/movers.py -nt reports/movers.txt ]; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG movers > reports/movers_log.txt 2>&1 &
fi
if ! grep -q "^done" reports/movers_test.txt 2>/dev/null && ! pgrep -f "[m]overs-test" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG movers-test > reports/movers_test_log.txt 2>&1 &
fi
# Where the money went so far (uses saved orders only, no orders placed).
sudo -u fundforge timeout 60 $PY -m fundforge -c $CFG why > reports/why.txt 2>&1
# US pot at Alpaca (practice): the command for the keys, and the hourly run.
install -m 755 deploy/fundforge-keys /usr/local/bin/fundforge-keys
install -m 755 deploy/fundforge-foreign /usr/local/bin/fundforge-foreign
install -m 755 deploy/fundforge-real /usr/local/bin/fundforge-real
install -m 755 deploy/fundforge-zerodha /usr/local/bin/fundforge-zerodha
sudo -u fundforge timeout 90 python3 fundforge/zerodha_pot.py check >/dev/null 2>&1
sudo -u fundforge timeout 120 /usr/local/bin/fundforge-foreign >/dev/null 2>&1
# How far each pot is behind the index and why: idle money, costs, picks (reads saved numbers only).
sudo -u fundforge timeout 120 $PY -m fundforge -c $CFG mistakes > reports/mistakes.txt 2>&1
sudo -u fundforge timeout 120 $PY -m fundforge -c $CFG park-check > reports/park_check.txt 2>&1
# Real-money plan for Rs 10,000 at today's prices (places nothing).
sudo -u fundforge timeout 60 $PY -m fundforge -c $CFG real-plan > reports/real_plan_log.txt 2>&1
# Preview: what each market would buy now with the live settings (after every update, no orders).
if ! pgrep -f "fundforge.*[p]review" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG preview > reports/preview_log.txt 2>&1 &
fi
# Look-ahead check (idea from freqtrade's lookahead-analysis): once, low priority.
if ! grep -q "lookahead-check v1" reports/lookahead_check.txt 2>/dev/null && ! pgrep -f "[l]ookahead-check" >/dev/null; then
  sudo -u fundforge nohup nice -n 15 $PY -m fundforge -c $CFG lookahead-check > reports/lookahead_check_log.txt 2>&1 &
fi
# Research (source check, news-event study, news-reaction model): restart only when its version changes.
RV=$(cat deploy/research_version 2>/dev/null)
if [ ! -f /opt/fundforge/.research_version ] && pgrep -f "[r]un_research.sh" >/dev/null; then
  echo "$RV" > /opt/fundforge/.research_version      # first time: keep the run already in progress
fi
if [ "$RV" != "$(cat /opt/fundforge/.research_version 2>/dev/null)" ]; then
  pkill -f "[r]un_event_study.sh" 2>/dev/null
  pkill -f "[r]un_research.sh" 2>/dev/null
  pkill -f "[m] fundforge -c config/paper_3day.yaml event-study" 2>/dev/null
  pkill -f "[m] fundforge -c config/paper_3day.yaml news-model" 2>/dev/null
  echo "$RV" > /opt/fundforge/.research_version
  nohup bash deploy/run_research.sh >/dev/null 2>&1 &
elif ! pgrep -f "[r]un_research.sh" >/dev/null; then
  nohup bash deploy/run_research.sh >/dev/null 2>&1 &
fi
