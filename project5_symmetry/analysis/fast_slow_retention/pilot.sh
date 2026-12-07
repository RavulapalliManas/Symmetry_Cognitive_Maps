#!/usr/bin/env bash
# Explicit runner for the one-seed feasibility pilot on an already-approved rental.
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
    echo "Usage: bash pilot.sh VOLUME_MOUNT RUN_NAME" >&2
    exit 2
fi
volume_mount="$(realpath -- "$1")"
run_name="$2"
if [[ ! "$run_name" =~ ^[a-zA-Z0-9_]+$ ]]; then
    echo "RUN_NAME must contain only letters, digits, and underscores." >&2
    exit 2
fi
if ! mountpoint -q -- "$volume_mount"; then
    echo "The run directory must be on the attached pilot volume." >&2
    exit 2
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "$repo"
out="$volume_mount/$run_name"
if [[ -L "$out" ]]; then
    echo "Refusing to use a symlink as the run directory." >&2
    exit 2
fi
mkdir -p "$out"
exec 9>"$out/.pilot.lock"
if ! flock -n 9; then
    echo "A pilot writer is already using this run directory." >&2
    exit 2
fi
# Completion is separate from cleanup of the rental by the operator.
if [[ -e "$out/pilot.sha256" ]]; then
    echo "This pilot was already completed."
    exit 0
fi

export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

# One seed, the existing RNN and one setting from each longer-memory family.
# 4 arms × 120 optimizer steps. Max 32 paired paths per BPTT chunk in the runner.
# At 16 pairs, shaped 32 × 96 × 128, one float32 state stack is 1.5 MiB.
# 2 GiB cap on measured PyTorch allocations, as configured in the runner.
launch=(python -m project5_symmetry.analysis.fast_slow_retention.experiment --out "$out")
settings=(--phase development --arms current uniform_0p25 heterogeneous_0p25 split_0p25
          --seeds 16311 --steps 120 --batch-pairs 16 --save-every 30
          --gpu-memory-mib 2048 --repeats 8)
deadline=$(( SECONDS + 75*60 ))
run_stage() {
    local stage="$1"
    shift
    local remaining=$((deadline - SECONDS))
    if (( remaining <= 0 )); then
        echo "Pilot runtime allowance reached before $stage." >&2
        return 124
    fi
    (
        date -u '+%FT%TZ'
        TIMEFORMAT="wall time %3R seconds"
        time timeout --signal=TERM --kill-after=15s "${remaining}s" "$@"
    ) 2>&1 | tee -a "$out/$stage.log"
}

run_stage environment python -c 'import torch; assert torch.cuda.device_count() == 1, "expected one visible GPU"; free, total = torch.cuda.mem_get_info(); assert free >= 3 * 2**30, "less than 3 GiB GPU memory free"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), free, total)'
run_stage check "${launch[@]}" --device cpu check
run_stage train "${launch[@]}" --device cuda train "${settings[@]}"
if [[ ! -e "$out/development/retention.json" ]]; then
    run_stage assess "${launch[@]}" --device cuda assess "${settings[@]}"
fi
(
    cd "$out"
    sha256sum environment.log check.log train.log assess.log development/retention.json
    find development -name '*.pt' -type f -print0 | sort -z | xargs -0 sha256sum
) > "$out/pilot.sha256.partial"
mv -- "$out/pilot.sha256.partial" "$out/pilot.sha256"
