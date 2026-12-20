#!/bin/bash
# One-time server setup for FundForge on a fresh Ubuntu 24.04 server (run as root).
# Usage: bash vultr_setup.sh <status-page-token>
TOKEN="${1:-status}"
exec >> /var/log/fundforge-setup.log 2>&1
set -x
export DEBIAN_FRONTEND=noninteractive
APP=/opt/fundforge/app
timedatectl set-timezone Asia/Kolkata
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
apt-get update -y
apt-get install -y git python3-venv python3-pip fail2ban
id fundforge || useradd -r -m -d /opt/fundforge -s /bin/bash fundforge
mkdir -p /opt/fundforge && chown fundforge:fundforge /opt/fundforge
if [ ! -d "$APP/.git" ]; then
  sudo -u fundforge git clone https://github.com/sahilshakoor786/fundforge "$APP"
fi
cd "$APP"
sudo -u fundforge mkdir -p data logs reports
echo "setup started $(date)" > reports/setup_status.txt
sudo -u fundforge python3 -m venv .venv
sudo -u fundforge .venv/bin/pip install --upgrade pip
sudo -u fundforge .venv/bin/pip install -r requirements.txt && echo "packages ok $(date)" >> reports/setup_status.txt

cat > /etc/systemd/system/fundforge.service <<UNIT
[Unit]
Description=FundForge paper trading engine
After=network-online.target
Wants=network-online.target
[Service]
Type=simple
User=fundforge
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/python -m fundforge -c config/paper_3day.yaml run
Restart=always
RestartSec=30
Environment=PYTHONUNBUFFERED=1
[Install]
WantedBy=multi-user.target
UNIT

mkdir -p /srv/www && echo ok > /srv/www/index.html
ln -sfn "$APP/reports" "/srv/www/$TOKEN"
cat > /etc/systemd/system/fundforge-web.service <<'UNIT'
[Unit]
Description=FundForge read-only report page
After=network-online.target
[Service]
Type=simple
User=fundforge
ExecStart=/usr/bin/python3 -m http.server 8080 --bind 0.0.0.0 --directory /srv/www
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT

cat > /usr/local/bin/fundforge-update <<'UPD'
#!/bin/bash
# Pulls new code from GitHub; restarts the engine only when something changed.
APP=/opt/fundforge/app
cd "$APP" || exit 0
OLD=$(sudo -u fundforge git rev-parse HEAD)
sudo -u fundforge git fetch -q origin main || exit 0
sudo -u fundforge git reset -q --hard origin/main
NEW=$(sudo -u fundforge git rev-parse HEAD)
if [ "$OLD" != "$NEW" ]; then
  sudo -u fundforge .venv/bin/pip install -q -r requirements.txt
  [ -f deploy/server_hook.sh ] && bash deploy/server_hook.sh
  systemctl restart fundforge
  echo "updated ${OLD:0:7} -> ${NEW:0:7} $(date)" >> reports/update_log.txt
  chown fundforge:fundforge reports/update_log.txt
fi
UPD
chmod +x /usr/local/bin/fundforge-update

cat > /usr/local/bin/fundforge-snapshot <<'SNAP'
#!/bin/bash
# Copies status, logs and setup progress into the reports folder for the status page.
APP=/opt/fundforge/app
cd "$APP" || exit 0
PY=.venv/bin/python
sudo -u fundforge $PY -m fundforge -c config/paper_3day.yaml status > reports/status.txt 2>&1
sudo -u fundforge $PY -m fundforge -c config/paper_3day.yaml report > /dev/null 2>&1
tail -n 300 logs/fundforge.log > reports/log_tail.txt 2>/dev/null
tail -n 80 /var/log/fundforge-setup.log > reports/setup_tail.txt 2>/dev/null
{ date; systemctl is-active fundforge; git rev-parse --short HEAD; uptime; free -m | head -2; } > reports/server.txt 2>&1
chown fundforge:fundforge reports/*.txt 2>/dev/null
SNAP
chmod +x /usr/local/bin/fundforge-snapshot

cat > /etc/cron.d/fundforge <<'CRON'
*/10 * * * * root /usr/local/bin/fundforge-snapshot
*/15 * * * * root /usr/local/bin/fundforge-update
CRON

ufw allow 8080/tcp || true
chown -R fundforge:fundforge "$APP"
systemctl daemon-reload
systemctl enable --now fundforge-web
systemctl enable --now fundforge
echo "engine started $(date)" >> reports/setup_status.txt
sudo -u fundforge nohup .venv/bin/python -m fundforge -c config/paper_3day.yaml backtest > reports/backtest_output.txt 2>&1 &
/usr/local/bin/fundforge-snapshot
echo "setup done $(date)" >> reports/setup_status.txt
chown -R fundforge:fundforge "$APP/reports"
