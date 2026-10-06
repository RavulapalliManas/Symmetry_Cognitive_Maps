#!/bin/bash
set -eu
# Independent of training: shut down (and so terminate) this instance 3 h after boot.
# On-demand g6e.xlarge in us-east-2 at $1.861/h (the rate round 3 used; AWS Pricing API, effective 2026-09-01):
# 3 h = $5.58. Round 3 used about $7.5 of the $30 cap for rounds 3-4.
cat > /etc/systemd/system/round4-budget.service <<'UNIT'
[Unit]
Description=Round 4 budget stop
[Service]
Type=oneshot
ExecStart=/sbin/shutdown -h now
UNIT
cat > /etc/systemd/system/round4-budget.timer <<'UNIT'
[Unit]
Description=Round 4 three-hour maximum lifetime
[Timer]
OnBootSec=3h
Unit=round4-budget.service
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now round4-budget.timer
P=s3://pythia-fork-experiments-434457397267/capstate/acq/round4
mkdir -p /opt/round4 && cd /opt/round4
aws s3 cp $P/source.tar source.tar --region us-east-1
aws s3 cp $P/data.tar data.tar --region us-east-1
aws s3 cp $P/run.sh run.sh --region us-east-1
tar -xf source.tar && tar -xf data.tar
command -v tmux >/dev/null || { apt-get update; apt-get install -y tmux; }
mkdir -p /opt/round4/artifacts
chown -R ubuntu:ubuntu /opt/round4
sudo -u ubuntu tmux new-session -d -s round4 'bash /opt/round4/run.sh > /opt/round4/artifacts/run.log 2>&1'
