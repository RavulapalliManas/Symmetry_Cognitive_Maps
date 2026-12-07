#!/bin/bash
set -eu
# Independent of training: shut down (and so terminate) this instance 3 h after boot.
# On-demand g6e.xlarge in us-east-2 at $1.861/h (the rate round 3 used): 3 h = $5.58 at most. The user approved
# about $5 for round 5 (2026-10-06); the expected run is about 2.1 h (about $4).
cat > /etc/systemd/system/round5-budget.service <<'UNIT'
[Unit]
Description=Round 5 budget stop
[Service]
Type=oneshot
ExecStart=/sbin/shutdown -h now
UNIT
cat > /etc/systemd/system/round5-budget.timer <<'UNIT'
[Unit]
Description=Round 5 three-hour maximum lifetime
[Timer]
OnBootSec=3h
Unit=round5-budget.service
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now round5-budget.timer
P=s3://pythia-fork-experiments-434457397267/capstate/acq/round5
mkdir -p /opt/round5 && cd /opt/round5
aws s3 cp $P/source.tar source.tar --region us-east-1
aws s3 cp $P/data.tar data.tar --region us-east-1
aws s3 cp $P/run.sh run.sh --region us-east-1
tar -xf source.tar && tar -xf data.tar
command -v tmux >/dev/null || { apt-get update; apt-get install -y tmux; }
mkdir -p /opt/round5/artifacts
chown -R ubuntu:ubuntu /opt/round5
sudo -u ubuntu tmux new-session -d -s round5 'bash /opt/round5/run.sh > /opt/round5/artifacts/run.log 2>&1'
