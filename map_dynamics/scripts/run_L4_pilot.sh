#!/usr/bin/env bash
set -uo pipefail
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics/legacy_reference
cd /opt/map-dynamics || exit 1
archive=gs://perseus-swe-rl/scratch/map_dynamics/spatial_L4_pilot_20261017
uv run --locked --extra science-gpu pytest -q \
  tests/test_x1.py::test_spatial_cue_field_is_symmetric_and_observer_uses_site_reliability \
  tests/test_x1.py::test_encoder_checkpoint_continuation_restores_exact_updates \
  > /var/lib/map-dynamics/gpu-smoke.log 2>&1
smoke_status=$?
printf '%s\n' "$smoke_status" > /var/lib/map-dynamics/gpu-smoke.exit
pilot_status=$smoke_status
if [[ "$smoke_status" == 0 ]]; then
  timeout --signal=TERM 4200 uv run --locked --extra science-gpu map-dynamics --root . pilot-x1 \
    --config configs/protocols/X1_spatial_L4_pilot.yaml \
    --output /var/lib/map-dynamics/pilot --archive-root "$archive/pilot" \
    > /var/lib/map-dynamics/pilot.log 2>&1
  pilot_status=$?
fi
printf '%s\n' "$pilot_status" > /var/lib/map-dynamics/pilot.exit
gcloud storage cp /var/lib/map-dynamics/gpu-smoke.log /var/lib/map-dynamics/gpu-smoke.exit \
  /var/lib/map-dynamics/pilot.exit "$archive/"
archive_status=$?
if [[ -f /var/lib/map-dynamics/pilot.log ]]; then
  gcloud storage cp /var/lib/map-dynamics/pilot.log "$archive/pilot.log"
  archive_status=$((archive_status + $?))
fi
printf '%s\n' "$archive_status" > /var/lib/map-dynamics/archive.exit
if [[ "$pilot_status" != 0 ]]; then exit "$pilot_status"; fi
exit "$archive_status"
