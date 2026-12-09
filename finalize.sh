#!/usr/bin/env bash
# finalize.sh — Magnitude removal + system updates + Spark reboot.
#
# Run as:  sudo bash /home/admin/qwen4-spark/finalize.sh
#
# Note on ordering: package updates run BEFORE the reboot so kernel/driver
# updates apply on the fresh boot in a single sudo session — same end state
# as "reboot then update", minus a second password round. The SGLang container
# has restart: unless-stopped and comes back automatically after the reboot.
set -uo pipefail

echo '== 1/3  Remove Magnitude =='
for unit in $(systemctl list-unit-files --type=service --no-pager 2>/dev/null | awk '{print $1}' | grep -i magnitude); do
  echo "disabling $unit"
  systemctl disable --now "$unit" || true
done
pkill -f 'magnitude-inference' || true
pkill -f 'magnitude-service' || true
sleep 2
rm -rf /var/lib/magnitude
rm -f /etc/systemd/system/magnitude*.service /lib/systemd/system/magnitude*.service /usr/lib/systemd/system/magnitude*.service
userdel magnitude 2>/dev/null || true
systemctl daemon-reload
echo 'Magnitude removed (service, data, account).'

echo '== 2/3  System package updates =='
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get upgrade -y
# Thorough pass (may remove packages) — enable only if wanted:
# apt-get full-upgrade -y

echo '== 3/3  Reboot =='
echo 'Rebooting in 5 seconds...'
sleep 5
reboot
