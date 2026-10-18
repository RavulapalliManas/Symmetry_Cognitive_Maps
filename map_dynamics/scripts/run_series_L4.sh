#!/usr/bin/env bash
set -uo pipefail
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics-series/legacy_reference
cd /opt/map-dynamics-series || exit 1
archive=gs://perseus-swe-rl/scratch/map_dynamics/approved_series_L4_20261017
records=/var/lib/map-dynamics-series
uv run --locked --extra science-gpu pytest -q \
  'tests/test_series.py::test_active_update_and_checkpoint_restore_actual_policy[cuda]' \
  > "$records/gpu-smoke.log" 2>&1
smoke_status=$?
printf '%s\n' "$smoke_status" > "$records/gpu-smoke.exit"
pilot_status=$smoke_status
if [[ "$smoke_status" == 0 ]]; then
  timeout --signal=TERM 4200 uv run --locked --extra science-gpu map-dynamics --root . series \
    --config configs/protocols/series_L4_pilot.yaml \
    --output "$records/pilot" --archive-root "$archive/pilot" \
    > "$records/pilot.log" 2>&1
  pilot_status=$?
fi
printf '%s\n' "$pilot_status" > "$records/pilot.exit"
gcloud storage cp "$records/gpu-smoke.log" "$records/gpu-smoke.exit" \
  "$records/pilot.exit" "$archive/"
archive_status=$?
if [[ -f "$records/pilot.log" ]]; then
  gcloud storage cp "$records/pilot.log" "$archive/pilot.log"
  archive_status=$((archive_status + $?))
fi
printf '%s\n' "$archive_status" > "$records/archive.exit"
if [[ "$pilot_status" != 0 ]]; then exit "$pilot_status"; fi
exit "$archive_status"
