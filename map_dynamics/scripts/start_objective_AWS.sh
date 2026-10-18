#!/usr/bin/env bash
# Deployment variables are prepended by the authorized EC2 launch.
set -Eeuo pipefail
: "${MAP_DYNAMICS_ARCHIVE:?}" "${ALLOCATION_DEADLINE_UTC:?}"
export AWS_DEFAULT_REGION=us-east-1 AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1
export PATH="/root/.local/bin:/usr/local/bin:$PATH"
records=/var/lib/map-dynamics-objective
mkdir -p "$records"
exec > >(tee -a /var/log/map-dynamics-objective-setup.log) 2>&1
if [[ -e "$records/setup.started" ]]; then exit 0; fi
date -u +%FT%TZ > "$records/setup.started"
remaining=$(( $(date -d "$ALLOCATION_DEADLINE_UTC" +%s) - $(date +%s) - 30 ))
if (( remaining <= 0 )); then shutdown -h now; exit 124; fi
# Independent of the learner and managed job. EC2 shutdown behavior is terminate.
systemd-run --unit=map-dynamics-budget --on-active="${remaining}s" /sbin/shutdown -h now
printf 'MAP_DYNAMICS_ARCHIVE=%s\nALLOCATION_DEADLINE_UTC=%s\nAWS_DEFAULT_REGION=us-east-1\n' \
  "$MAP_DYNAMICS_ARCHIVE" "$ALLOCATION_DEADLINE_UTC" > "$records/deployment.env"
trap 'timeout 30 aws s3 cp /var/log/map-dynamics-objective-setup.log "$MAP_DYNAMICS_ARCHIVE/bootstrap.log" --only-show-errors' EXIT
mkdir /opt/map-dynamics-objective
aws s3 cp "$MAP_DYNAMICS_ARCHIVE/source.tar.gz" "$records/source.tar.gz" --only-show-errors
tar -xzf "$records/source.tar.gz" -C /opt/map-dynamics-objective
remaining=$(( $(date -d "$ALLOCATION_DEADLINE_UTC" +%s) - $(date +%s) - 45 ))
if (( remaining <= 0 )); then shutdown -h now; exit 124; fi
systemd-run --unit=map-dynamics-objective --collect \
  -p MemoryMax=8G -p CPUQuota=200% -p RuntimeMaxSec="$remaining" \
  -p EnvironmentFile="$records/deployment.env" \
  /bin/bash /opt/map-dynamics-objective/scripts/run_objective_AWS.sh
