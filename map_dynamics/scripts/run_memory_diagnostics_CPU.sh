#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/symm/results/map_dynamics/memory_diagnostics_20261017/source_repair1"
task_python="$HOME/symm/results/map_dynamics/gpu_preparation_20261017/source/.venv/bin/python"
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MAP_DYNAMICS_LEGACY_ROOT="$PWD/legacy_reference"
printf '| %s | cpu-angad | memory-diagnostics-20261017 | map-dynamics-memory-diagnostics-20261017 / memory-diagnostics-20261017 | %s | running |\n' \
  "$(date -u +%FT%TZ)" "$PWD/../" >> "$HOME/fleet/RUNS.md"
test "$(cat ../frozen_readouts.exit)" = 0
set +e
timeout 1080 "$task_python" scripts/run_memory_diagnostics.py --root . \
  --config configs/protocols/memory_diagnostics_CPU.yaml --output ../training_repair1 > ../training_repair1.log 2>&1
task_exit=$?
echo "$task_exit" > ../training_repair1.exit
printf '| %s | cpu-angad | memory-diagnostics-20261017 | map-dynamics-memory-diagnostics-20261017 / memory-diagnostics-20261017 | %s | exit=%s |\n' \
  "$(date -u +%FT%TZ)" "$PWD/../" "$task_exit" >> "$HOME/fleet/RUNS.md"
exit "$task_exit"
