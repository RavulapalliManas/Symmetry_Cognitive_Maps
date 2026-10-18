#!/usr/bin/env bash
# New series allocation. The GCE launch also enforces a 7200-second VM lifetime.
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
archive=gs://perseus-swe-rl/scratch/map_dynamics/approved_series_L4_20261017
mkdir -p /var/lib/map-dynamics-series
exec > >(tee -a /var/log/map-dynamics-series-setup.log) 2>&1
if [[ -e /var/lib/map-dynamics-series/setup.started ]]; then exit 0; fi
date -u +%FT%TZ > /var/lib/map-dynamics-series/setup.started
if ! command -v gcloud >/dev/null; then
  curl -fsSL https://sdk.cloud.google.com | bash -s -- --disable-prompts
fi
trap 'gcloud storage cp /var/log/map-dynamics-series-setup.log "$archive/setup.log"' EXIT
apt-get update
apt-get install -y python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir /opt/map-dynamics-series
gcloud storage cp "$archive/source.tar.gz" /var/lib/map-dynamics-series/source.tar.gz
tar -xzf /var/lib/map-dynamics-series/source.tar.gz -C /opt/map-dynamics-series
cd /opt/map-dynamics-series
uv sync --locked --extra science-gpu
nvidia-smi
systemd-run --unit=map-dynamics-series --collect \
  -p MemoryMax=8G -p CPUQuota=200% -p RuntimeMaxSec=5000 \
  /bin/bash /opt/map-dynamics-series/scripts/run_series_L4.sh
