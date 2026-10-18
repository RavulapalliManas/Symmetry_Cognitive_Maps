#!/usr/bin/env bash
# GCE independently deletes this allocation at its fixed termination timestamp.
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
archive=gs://perseus-swe-rl/scratch/map_dynamics/objective_comparison_L4_20261018
records=/var/lib/map-dynamics-objective
mkdir -p "$records"
exec > >(tee -a /var/log/map-dynamics-objective-setup.log) 2>&1
if [[ -e "$records/setup.started" ]]; then exit 0; fi
date -u +%FT%TZ > "$records/setup.started"
if ! command -v gcloud >/dev/null; then
  curl -fsSL https://sdk.cloud.google.com | bash -s -- --disable-prompts
fi
trap 'gcloud storage cp /var/log/map-dynamics-objective-setup.log "$archive/setup.log"' EXIT
curl -fsS -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/allocation-deadline \
  > "$records/allocation-deadline"
remaining=$(( $(date -d "$(cat "$records/allocation-deadline")" +%s) - $(date +%s) - 30 ))
if (( remaining <= 0 )); then exit 124; fi
mkdir /opt/map-dynamics-objective
gcloud storage cp "$archive/source.tar.gz" "$records/source.tar.gz"
tar -xzf "$records/source.tar.gz" -C /opt/map-dynamics-objective
systemd-run --unit=map-dynamics-objective --collect \
  -p MemoryMax=8G -p CPUQuota=200% -p RuntimeMaxSec="$remaining" \
  /bin/bash /opt/map-dynamics-objective/scripts/run_objective_L4.sh
