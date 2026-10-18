#!/usr/bin/env bash
# Graph plan: 64*32*65*(500+157)*4 bytes + 32*P + 2GiB reserve.
# Host MemoryMax8GiB, CUDA allocator4GiB; one network at a time.
set -uo pipefail
export PATH="/root/.local/bin:/usr/local/bin:$PATH"
export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics-objective/legacy_reference
export PYTHONPATH=/opt/map-dynamics-objective/src
: "${MAP_DYNAMICS_ARCHIVE:?}" "${ALLOCATION_DEADLINE_UTC:?}"
records=/var/lib/map-dynamics-objective
cd /opt/map-dynamics-objective || exit 1
finish() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$records/job.exit"
  timeout 30 aws s3 cp "$records/job.exit" "$MAP_DYNAMICS_ARCHIVE/job.exit" --only-show-errors
  upload=$?
  for name in setup gpu-smoke campaign; do
    if [[ -f "$records/$name.log" ]]; then
      timeout 30 aws s3 cp "$records/$name.log" "$MAP_DYNAMICS_ARCHIVE/$name.log" --only-show-errors
      if (( $? != 0 )); then upload=1; fi
    fi
  done
  if (( status == 0 && upload != 0 )); then status=1; fi
  printf '%s\n' "$upload" > "$records/archive.exit"
  timeout 20 aws s3 cp "$records/archive.exit" "$MAP_DYNAMICS_ARCHIVE/archive.exit" --only-show-errors
  shutdown -h now
  exit "$status"
}
trap finish EXIT
timeout --signal=TERM 600 bash -ec '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y python3-venv
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv sync --locked --extra science-gpu
' > "$records/setup.log" 2>&1
status=$?
if (( status != 0 )); then exit "$status"; fi
# Training waits for the independent AWS Scheduler termination record.
timeout 120 bash -c 'until aws s3 cp "$MAP_DYNAMICS_ARCHIVE/budget-armed.json" /var/lib/map-dynamics-objective/budget-armed.json --only-show-errors; do sleep 5; done'
status=$?
if (( status != 0 )); then exit "$status"; fi
nvidia-smi > "$records/gpu-smoke.log" 2>&1
timeout --signal=TERM 120 .venv/bin/python scripts/check_objective_cuda.py >> "$records/gpu-smoke.log" 2>&1
status=$?
printf '%s\n' "$status" > "$records/gpu-smoke.exit"
aws s3 cp "$records/gpu-smoke.log" "$MAP_DYNAMICS_ARCHIVE/gpu-smoke.log" --only-show-errors
aws s3 cp "$records/gpu-smoke.exit" "$MAP_DYNAMICS_ARCHIVE/gpu-smoke.exit" --only-show-errors
if (( status != 0 )); then exit "$status"; fi
.venv/bin/python scripts/run_objective_comparison.py --root . \
  --config configs/protocols/X1_objective_comparison.yaml \
  --output "$records/campaign" --device cuda --max-wall-seconds 6915 \
  --archive-root "$MAP_DYNAMICS_ARCHIVE/campaign" \
  --allocation-deadline-utc "$ALLOCATION_DEADLINE_UTC" > "$records/campaign.log" 2>&1
exit $?
