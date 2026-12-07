#!/usr/bin/env bash
# Execute from the extracted source bundle on the specifically approved Vast rental.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'Usage: run_reference_frame_confirmation.sh smoke|confirmation RUN_DIRECTORY SECONDS' >&2
    exit 2
fi
mode="$1"
output="$2"
budget="$3"
[[ "$budget" =~ ^[1-9][0-9]*$ ]]
case "$mode" in
    smoke|confirmation) ;;
    *) exit 2 ;;
esac
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$here"
root=project5_symmetry/analysis/sensory_correspondence
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
if [[ -e "$output" || -e "$output.log" ]]; then
    echo 'Use a fresh run path.' >&2
    exit 2
fi
timeout --signal=TERM --kill-after=20s "${budget}s" bash -s -- "$mode" "$output" <<'REMOTE' 2>&1 | tee "$output.log"
set -euo pipefail
mode="$1"
output="$2"
root=project5_symmetry/analysis/sensory_correspondence
python -m pip install --disable-pip-version-check --no-input -r requirements-reference-frame.txt
python "$root/reference_frame_confirmation.py" "$PWD" "--$mode" --out "$output"
if [[ "$mode" == confirmation ]]; then
    python "$root/recount_reference_frame.py" --confirmation "$output/scoring"
fi
REMOTE
cp "$output.log" "$output/run.log"
python -m pip freeze > "$output/environment_packages.txt"
(
    cd "$output"
    find checkpoints -name '*.pt' -type f -print0 | sort -z | xargs -0 sha256sum > checkpoint_manifest.sha256
    find . -type f -not -path './checkpoints/*.pt' -not -name 'result_manifest.sha256' -print0 |
        sort -z | xargs -0 sha256sum > result_manifest.sha256
    sha256sum -c checkpoint_manifest.sha256
    sha256sum -c result_manifest.sha256
)
