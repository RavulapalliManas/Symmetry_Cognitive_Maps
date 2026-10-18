#!/usr/bin/env bash
# GCE startup script. The instance itself has an enforced 7200-second lifetime.
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
mkdir -p /var/lib/map-dynamics
exec > >(tee -a /var/log/map-dynamics-setup.log) 2>&1
if [[ -e /var/lib/map-dynamics/setup.started ]]; then exit 0; fi
date -u +%FT%TZ > /var/lib/map-dynamics/setup.started
if ! command -v gcloud >/dev/null; then
  curl -fsSL https://sdk.cloud.google.com | bash -s -- --disable-prompts
fi
apt-get update
apt-get install -y python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir /opt/map-dynamics
gcloud storage cp gs://perseus-swe-rl/scratch/map_dynamics/spatial_L4_pilot_20261017/source.tar.gz /var/lib/map-dynamics/source.tar.gz
tar -xzf /var/lib/map-dynamics/source.tar.gz -C /opt/map-dynamics
cd /opt/map-dynamics
uv sync --locked --extra science-gpu
nvidia-smi
gcloud storage cp /var/log/map-dynamics-setup.log gs://perseus-swe-rl/scratch/map_dynamics/spatial_L4_pilot_20261017/setup.log
systemd-run --unit=map-dynamics-pilot --collect \
  -p MemoryMax=8G -p CPUQuota=200% -p RuntimeMaxSec=5000 \
  /bin/bash /opt/map-dynamics/scripts/run_L4_pilot.sh
