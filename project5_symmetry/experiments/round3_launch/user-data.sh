#!/bin/bash
set -eu
# Independent of training: shut down (and so terminate) this instance at the earlier of 8 h and the time at which
# on-demand g6e.xlarge in us-east-2 reaches $28: $1.861/h (AWS Pricing API, effective 2026-09-01) -> 15.05 h.
# The earlier is 8 h (8 x 1.861 = $14.89 of the $30 cap).
cat > /etc/systemd/system/round3-budget.service <<'UNIT'
[Unit]
Description=Round 3 budget stop
[Service]
Type=oneshot
ExecStart=/sbin/shutdown -h now
UNIT
cat > /etc/systemd/system/round3-budget.timer <<'UNIT'
[Unit]
Description=Round 3 eight-hour maximum lifetime
[Timer]
OnBootSec=8h
Unit=round3-budget.service
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now round3-budget.timer
P=s3://pythia-fork-experiments-434457397267/capstate/acq/round3
mkdir -p /opt/round3 && cd /opt/round3
aws s3 cp $P/source.tar source.tar --region us-east-1
aws s3 cp $P/data.tar data.tar --region us-east-1
aws s3 cp $P/run.sh run.sh --region us-east-1
tar -xf source.tar && tar -xf data.tar
command -v tmux >/dev/null || { apt-get update; apt-get install -y tmux; }
mkdir -p /opt/round3/artifacts
chown -R ubuntu:ubuntu /opt/round3
sudo -u ubuntu tmux new-session -d -s round3 'bash /opt/round3/run.sh > /opt/round3/artifacts/run.log 2>&1'
