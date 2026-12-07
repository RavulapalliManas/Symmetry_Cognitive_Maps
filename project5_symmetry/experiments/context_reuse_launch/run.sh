#!/bin/bash
# One managed worker. Configuration comes from the parent, never inferred prices.
# Train owns checkpoints; this script uploads them and records transport failures.
set -Eeuo pipefail
umask 077
ROOT=/opt/context-reuse
CONFIG=${1:?Usage: run.sh /opt/context-reuse/run-config.json}
cd "$ROOT"
mkdir -p artifacts
exec >> artifacts/worker.log 2>&1
export AWS_MAX_ATTEMPTS=1 AWS_PAGER='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ROOT/src:$ROOT/src/map_dynamics/src" MPLBACKEND=Agg PYTHONUNBUFFERED=1
prefix=''
region=''
child_pid=''
sync_failed=0
monitor_pid=''

sync_results() {
    timeout 45s aws s3 sync "$ROOT/artifacts" "$prefix/artifacts" --region "$region" \
        --only-show-errors --no-follow-symlinks --exclude '*.tmp'
}

stop_child() {
    if [[ -n "$child_pid" ]]; then
        # Each stage has its own setsid process group. Never use pkill/killall.
        if kill -0 "$child_pid" 2>/dev/null; then
            kill -TERM -- "-$child_pid"
            for (( grace=0; grace<10; grace++ )); do
                if ! kill -0 "$child_pid" 2>/dev/null; then break; fi
                sleep 1
            done
            if kill -0 "$child_pid" 2>/dev/null; then kill -KILL -- "-$child_pid"; fi
        fi
        if wait "$child_pid"; then :; else printf 'Stage interrupted during cleanup\n'; fi
        child_pid=''
    fi
}

finish() {
    local original=$? final_sync=0 final_status
    trap - EXIT TERM INT
    set +e
    stop_child
    if [[ -n "$monitor_pid" ]]; then
        if kill -0 "$monitor_pid" 2>/dev/null; then kill -TERM "$monitor_pid"; fi
        wait "$monitor_pid"
    fi
    printf '%s\n' "$original" > artifacts/original_exit_code
    printf '%s\n' "$sync_failed" > artifacts/periodic_sync_failed
    if [[ -n "$prefix" && -n "$region" ]]; then
        sync_results
        final_sync=$?
    else
        final_sync=64
    fi
    printf '%s\n' "$final_sync" > artifacts/final_sync_exit_code
    final_status=$original
    if (( final_status == 0 && (final_sync != 0 || sync_failed != 0) )); then final_status=74; fi
    printf '%s\n' "$final_status" > artifacts/exit_code
    # Publish terminal transport status after the final bulk upload. Failure is
    # visible locally and in the service exit; it must never become success.
    if [[ -n "$prefix" && -n "$region" ]]; then
        for file in original_exit_code periodic_sync_failed final_sync_exit_code exit_code; do
            if ! timeout 5s aws s3 cp "artifacts/$file" "$prefix/artifacts/$file" \
                --region "$region" --only-show-errors; then
                printf 'Terminal status upload failed: %s\n' "$file" >&2
                if (( final_status == 0 )); then final_status=74; fi
                printf '%s\n' "$final_status" > artifacts/exit_code
            fi
        done
    fi
    printf 'Worker exit %s; original %s; final sync %s\n' "$final_status" "$original" "$final_sync"
    /sbin/shutdown -h now
    exit "$final_status"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

python3 - "$CONFIG" "$ROOT" <<'PY'
import json, math, pathlib, re, sys, time
c = json.load(open(sys.argv[1]))
root = pathlib.Path(sys.argv[2])
budget, rate = float(c['approved_budget_usd']), float(c['conservative_hourly_usd'])
storage_reserve = float(c['storage_reserve_usd'])
if not all(math.isfinite(x) and x > 0 for x in (budget, rate)):
    raise ValueError('Approved budget and conservative hourly rate required')
start, stop, reserve = c['budget_start_epoch'], c['stop_epoch'], c['shutdown_reserve_seconds']
if not all(type(x) is int for x in (start, stop, reserve)) or reserve < 90:
    raise ValueError('Integer deadline epochs and at least 90 seconds of shutdown reserve required')
if not math.isfinite(storage_reserve) or not 0 <= storage_reserve < budget:
    raise ValueError('Explicit storage reserve within the approved budget required')
if ((stop - start) * rate / 3600 + storage_reserve > budget
        or stop - start > 16 * 3600 or not start <= time.time() < stop - reserve):
    raise ValueError('Deadline is expired or exceeds approved budget')
if not re.fullmatch(r's3://[a-z0-9.-]+/[A-Za-z0-9_./-]+', c['s3_prefix']):
    raise ValueError('Explicit S3 run prefix required')
if not re.fullmatch(r'[a-z]{2}-[a-z]+-[0-9]+', c['aws_region']):
    raise ValueError('Explicit AWS region required')
py = c['cuda_python']
if not isinstance(py, str) or not py.startswith('/') or any(ch.isspace() for ch in py):
    raise ValueError('Explicit AMI CUDA Python path required')
training_module = c.get('training_module', 'project5_symmetry.experiments.train_context_reuse')
if not isinstance(training_module, str) or training_module not in {
        'project5_symmetry.experiments.train_context_reuse', 'map_dynamics.symmetry_campaign'}:
    raise ValueError('Only the declared training modules are allowed')
args = c['training_args']
reserved = {'--out', '--device', '--seeds', '--max-seconds', '--deadline-utc'}
if not isinstance(args, list) or any(not isinstance(x, str) or '\0' in x for x in args):
    raise ValueError('training_args must be a JSON argv array')
if any(x.split('=')[0] in reserved for x in args):
    raise ValueError('Runner owns --out, --device, --seeds, --max-seconds, --deadline-utc')
deps = c['dependencies']
if not isinstance(deps, list) or any(not re.fullmatch(r'[A-Za-z0-9_.-]+(?:==[A-Za-z0-9_.+-]+)?', x) for x in deps):
    raise ValueError('dependencies must contain package names or exact pins')
if any(x.split('==')[0].lower() in {'torch', 'torchvision', 'torchaudio'} for x in deps):
    raise ValueError('Use the AMI CUDA framework; do not replace it')
commands = c.get('evaluation_commands', [])
if not isinstance(commands, list):
    raise ValueError('evaluation_commands must be an array')
allowed_modules = {'project5_symmetry.analysis.context_replay_decode',
                   'project5_symmetry.experiments.train_context_reuse',
                   'project5_symmetry.experiments.context_reuse',
                   'project5_symmetry.experiments.symmetry_compression',
                   'map_dynamics.symmetry_campaign'}
for i, command in enumerate(commands):
    if not command or command[0] not in allowed_modules:
        raise ValueError('Only the declared training exports and evaluators are allowed')
    if any(not isinstance(x, str) or '\0' in x for x in command):
        raise ValueError('Evaluation commands must be JSON argv arrays')
    if command[0] in {'project5_symmetry.experiments.train_context_reuse',
                      'project5_symmetry.experiments.context_reuse'}:
        if len(command) < 2 or command[1] != 'evaluate':
            raise ValueError('Evaluation commands cannot start another trainer')
    if command[0] == 'map_dynamics.symmetry_campaign':
        if len(command) < 2 or command[1] != 'analyze':
            raise ValueError('Campaign evaluation commands must use analyze')
    (root / f'evaluation-{i}.argv').write_bytes(b'\0'.join(x.encode() for x in command) + b'\0')
for name, values in (('training', args), ('dependencies', deps)):
    (root / f'{name}.argv').write_bytes(b'\0'.join(x.encode() for x in values) + (b'\0' if values else b''))
(root / 'worker-fields').write_text('\n'.join(map(str, (
    c['s3_prefix'].rstrip('/'), c['aws_region'], py, stop, reserve, len(commands), training_module))) + '\n')
PY
mapfile -t fields < worker-fields
prefix=${fields[0]}
region=${fields[1]}
py=${fields[2]}
stop_epoch=${fields[3]}
reserve=${fields[4]}
n_evaluations=${fields[5]}
training_module=${fields[6]}
mapfile -d '' -t train_args < training.argv
mapfile -d '' -t dependencies < dependencies.argv
cp "$CONFIG" artifacts/run-config.json

remaining_seconds() {
    local remaining=$(( stop_epoch - reserve - $(date +%s) ))
    (( remaining > 0 )) || return 124
    printf '%s\n' "$remaining"
}

run_stage() {
    local stage=$1 remaining last_sync result=0
    shift
    remaining=$(remaining_seconds)
    setsid timeout --signal=TERM --kill-after=10s "${remaining}s" "$@" \
        > "artifacts/$stage.log" 2>&1 &
    child_pid=$!
    last_sync=$(date +%s)
    while kill -0 "$child_pid" 2>/dev/null; do
        if (( $(date +%s) - last_sync >= 60 )); then
            if ! sync_results; then
                sync_failed=1
                printf 'Periodic S3 sync failed; stopping stage %s\n' "$stage" >&2
                stop_child
                return 74
            fi
            last_sync=$(date +%s)
        fi
        sleep 1
    done
    wait "$child_pid" || result=$?
    child_pid=''
    printf '%s\n' "$result" > "artifacts/$stage.exit_code"
    return "$result"
}

# GPU identity is recorded here. The trainer checks CUDA/L4 on its actual training path.
# Its initialization checkpoint and finite first batch are the focused GPU check.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > artifacts/gpu.txt
if [[ "$training_module" == 'map_dynamics.symmetry_campaign' ]]; then
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,power.draw \
        --format=csv --loop=1 > artifacts/gpu-utilization.csv 2> artifacts/gpu-monitor.log &
    monitor_pid=$!
fi
sync_results
run_stage install_uv "$py" -m pip install uv
if (( ${#dependencies[@]} > 0 )); then
    run_stage install_dependencies "$py" -m uv pip install --python "$py" "${dependencies[@]}"
fi
remaining=$(remaining_seconds)
run_stage train "$py" -m "$training_module" train \
    "${train_args[@]}" --device cuda --seeds 0 1 2 --out "$ROOT/artifacts/train" --max-seconds "$remaining"
sync_results
for (( evaluation=0; evaluation<n_evaluations; evaluation++ )); do
    mapfile -d '' -t evaluation_args < "evaluation-$evaluation.argv"
    run_stage "evaluation-$evaluation" "$py" -m "${evaluation_args[@]}"
    sync_results
done
