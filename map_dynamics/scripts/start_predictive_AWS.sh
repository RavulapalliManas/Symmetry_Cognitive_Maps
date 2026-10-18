#!/usr/bin/env bash
# One development/training allocation. The independent scheduler owns expiry.
set -Eeuo pipefail
: "${MAP_DYNAMICS_ARCHIVE:?}" "${ALLOCATION_DEADLINE_UTC:?}"
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1 AWS_RETRY_MODE=standard
export PATH=/root/.local/bin:/usr/local/bin:$PATH
records=/var/lib/map-dynamics-predictive
mkdir -p "$records" /opt/map-dynamics-predictive
exec > >(tee -a "$records/bootstrap.log") 2>&1
remaining=$(( $(date -d "$ALLOCATION_DEADLINE_UTC" +%s) - $(date +%s) - 45 ))
systemd-run --unit=map-dynamics-predictive-budget --on-active="${remaining}s" /sbin/shutdown -h now
printf 'MAP_DYNAMICS_ARCHIVE=%s\nALLOCATION_DEADLINE_UTC=%s\n' "$MAP_DYNAMICS_ARCHIVE" "$ALLOCATION_DEADLINE_UTC" > "$records/deployment.env"
trap 'aws s3 cp "$records/bootstrap.log" "$MAP_DYNAMICS_ARCHIVE/bootstrap.log" --only-show-errors' EXIT
aws s3 cp "$MAP_DYNAMICS_ARCHIVE/source.tar.gz" "$records/source.tar.gz" --only-show-errors
tar -xzf "$records/source.tar.gz" -C /opt/map-dynamics-predictive
cd /opt/map-dynamics-predictive
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked --extra science-gpu --no-install-project
nvidia-smi
date -u +%FT%TZ > "$records/setup.ready"
aws s3 cp "$records/setup.ready" "$MAP_DYNAMICS_ARCHIVE/setup.ready" --only-show-errors
