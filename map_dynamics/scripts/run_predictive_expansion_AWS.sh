#!/usr/bin/env bash
# One dedicated A10G, host12GiB/CUDA8GiB, original eight-hour deadline.
set -uo pipefail
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1 AWS_RETRY_MODE=standard
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PRNN_HOIST_INPUT_PROJ=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/opt/map-dynamics-expansion/src
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics-expansion/legacy_reference
records=/var/lib/map-dynamics-expansion
source "$records/deployment.env"
cd /opt/map-dynamics-expansion || exit 1
uploader=
finish() {
  status=$?
  trap - EXIT
  if [[ -n "$uploader" ]]; then kill "$uploader"; wait "$uploader" 2>/dev/null; fi
  printf '%s\n' "$status" > "$records/worker.exit"
  timeout 120 aws s3 sync "$records/campaign" "$MAP_DYNAMICS_ARCHIVE/campaign" --exclude archive.log --only-show-errors
  archival=$?
  for name in worker.exit training.exit recount.exit campaign.log recount.log tests.log profile.log; do
    if [[ -f "$records/$name" ]]; then
      timeout 30 aws s3 cp "$records/$name" "$MAP_DYNAMICS_ARCHIVE/$name" --only-show-errors
      if (( $? != 0 )); then archival=1; fi
    fi
  done
  printf '%s\n' "$archival" > "$records/archive.exit"
  timeout 30 aws s3 cp "$records/archive.exit" "$MAP_DYNAMICS_ARCHIVE/archive.exit" --only-show-errors
  shutdown -h now
  if (( status == 0 && archival != 0 )); then status=1; fi
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM
(
  while sleep 60; do
    timeout 30 aws s3 cp "$records/campaign.log" "$MAP_DYNAMICS_ARCHIVE/campaign.log" --only-show-errors || exit 1
  done
) &
uploader=$!
.venv/bin/python scripts/run_predictive_expansion.py --root . \
  --config configs/protocols/predictive_expansion_A10G.yaml --output "$records/campaign" \
  --preparation "$records/resolved_preparation" --deadline-utc "$ALLOCATION_DEADLINE_UTC" \
  --archive-root "$MAP_DYNAMICS_ARCHIVE/campaign" > "$records/campaign.log" 2>&1
training=$?
printf '%s\n' "$training" > "$records/training.exit"
.venv/bin/python scripts/recount_predictive_expansion.py "$records/campaign" > "$records/recount.log" 2>&1
analysis=$?
printf '%s\n' "$analysis" > "$records/recount.exit"
if (( training != 0 )); then exit "$training"; fi
exit "$analysis"
