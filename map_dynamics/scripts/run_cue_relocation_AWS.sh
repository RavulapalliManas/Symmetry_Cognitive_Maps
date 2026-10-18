#!/usr/bin/env bash
# Managed worker for this dedicated USD20 allocation. No retries or continuation.
set -uo pipefail
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1 AWS_RETRY_MODE=standard
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PRNN_HOIST_INPUT_PROJ=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/opt/map-dynamics-cue/src
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics-cue/legacy_reference
records=/var/lib/map-dynamics-cue
source "$records/deployment.env"
cd /opt/map-dynamics-cue || exit 1
finish() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$records/worker.exit"
  timeout 120 aws s3 sync "$records" "$MAP_DYNAMICS_ARCHIVE" --exclude archive.log --exclude source.tar.gz --only-show-errors
  archival=$?
  printf '%s\n' "$archival" > "$records/archive.exit"
  timeout 30 aws s3 cp "$records/archive.exit" "$MAP_DYNAMICS_ARCHIVE/archive.exit" --only-show-errors
  shutdown -h now
  if (( status == 0 && archival != 0 )); then status=1; fi
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM
.venv/bin/python -m map_dynamics.cue_relocation run --root . \
  --output "$records/campaign" --preparation "$records/preparation_resolved" \
  --deadline-utc "$ALLOCATION_DEADLINE_UTC" --archive "$MAP_DYNAMICS_ARCHIVE/campaign" \
  > "$records/training.log" 2>&1
training=$?
printf '%s\n' "$training" > "$records/training.exit"
.venv/bin/python -m map_dynamics.cue_relocation recount --output "$records/campaign" \
  --preparation "$records/preparation_resolved" > "$records/recount.log" 2>&1
analysis=$?
printf '%s\n' "$analysis" > "$records/recount.exit"
if (( training != 0 )); then exit "$training"; fi
exit "$analysis"
