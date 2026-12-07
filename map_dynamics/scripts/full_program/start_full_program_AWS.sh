#!/bin/bash
# New campaign only. The independent Scheduler stop remains armed after exit.
set -Eeuo pipefail
umask 077
ROOT=/opt/map-program
mkdir -p "$ROOT/artifacts" "$ROOT/src"
exec >> "$ROOT/artifacts/bootstrap.log" 2>&1
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1 AWS_PAGER=''
prefix=__ARCHIVE__
stop=__STOP_EPOCH__
child=''
monitor=''
sync_failed=0

sync_results() {
    timeout 45s aws s3 sync "$ROOT/artifacts" "$prefix/artifacts" \
        --only-show-errors --no-follow-symlinks --exclude '*.partial'
}

finish() {
    original=$?
    trap - EXIT TERM INT
    set +e
    if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
        kill -TERM -- "-$child"
        sleep 5
        if kill -0 "$child" 2>/dev/null; then kill -KILL -- "-$child"; fi
        wait "$child"
    fi
    if [[ -n "$monitor" ]]; then kill "$monitor"; wait "$monitor"; fi
    printf '%s\n' "$original" > "$ROOT/artifacts/original_exit_code"
    printf '%s\n' "$sync_failed" > "$ROOT/artifacts/periodic_sync_failed"
    sync_results
    transport=$?
    printf '%s\n' "$transport" > "$ROOT/artifacts/final_sync_exit_code"
    result=$original
    if (( result == 0 && (transport != 0 || sync_failed != 0) )); then result=74; fi
    printf '%s\n' "$result" > "$ROOT/artifacts/exit_code"
    for name in original_exit_code periodic_sync_failed final_sync_exit_code exit_code; do
        if ! timeout 8s aws s3 cp "$ROOT/artifacts/$name" "$prefix/artifacts/$name" --only-show-errors; then
            result=74
            printf '%s\n' "$result" > "$ROOT/artifacts/exit_code"
        fi
    done
    /sbin/shutdown -h now
    exit "$result"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Arm the guest stop before downloads. Shutdown terminates this dedicated VM.
remaining=$(( stop - $(date +%s) ))
(( remaining > 300 && remaining <= 57600 ))
systemd-run --unit=map-program-budget --on-active="${remaining}s" /sbin/shutdown -h now
timeout 60s aws s3 cp "$prefix/source.tgz" "$ROOT/source.tgz" --only-show-errors
tar -xzf "$ROOT/source.tgz" -C "$ROOT/src"
timeout 30s aws s3 cp "$prefix/deployment.json" "$ROOT/artifacts/deployment.json" --only-show-errors
py=/opt/pytorch/bin/python
test -x "$py"
timeout 180s "$py" -m pip install uv
timeout 300s "$py" -m uv pip install --python "$py" \
    numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 ripser==0.6.15 \
    PyYAML==6.0.2 minigrid==3.1.0 gymnasium==1.3.0 pytest==8.4.2
export PYTHONPATH="$ROOT/src/map_dynamics/src"
export MAP_DYNAMICS_LEGACY_ROOT="$ROOT/src/map_dynamics/legacy_reference"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PRNN_HOIST_INPUT_PROJ=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$ROOT/artifacts/gpu.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv --loop=5 > "$ROOT/artifacts/gpu-utilization.csv" 2> "$ROOT/artifacts/gpu-monitor.log" &
monitor=$!
sync_results

remaining=$(( stop - $(date +%s) - 300 ))
(( remaining > 0 ))
cat > /etc/systemd/system/map-program.service <<UNIT
[Unit]
Description=Single writer X0-X5 experiment campaign
[Service]
Type=exec
WorkingDirectory=$ROOT/src/map_dynamics
ExecStart=$py -m map_dynamics.full_program --root $ROOT/src/map_dynamics --config configs/protocols/X0_X5_campaign.yaml --out $ROOT/artifacts/results --device cuda --stop-epoch $((stop-300))
Environment=PYTHONPATH=$PYTHONPATH MAP_DYNAMICS_LEGACY_ROOT=$MAP_DYNAMICS_LEGACY_ROOT OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PRNN_HOIST_INPUT_PROJ=1
MemoryMax=16G
MemorySwapMax=0
CPUQuota=700%
RuntimeMaxSec=$remaining
TimeoutStopSec=20
KillMode=control-group
Restart=no
StandardOutput=append:$ROOT/artifacts/train.log
StandardError=append:$ROOT/artifacts/train.log
UNIT
systemctl daemon-reload
systemctl start map-program.service
while [[ "$(systemctl show map-program.service -p ActiveState --value)" =~ ^(active|activating|deactivating)$ ]]; do
    if ! sync_results; then
        sync_failed=1
        systemctl stop map-program.service
        exit 74
    fi
    bytes=$(du -sb "$ROOT/artifacts" | cut -f1)
    if (( bytes > 17179869184 )); then
        printf 'Artifact cap exceeded: %s bytes\n' "$bytes"
        systemctl stop map-program.service
        exit 75
    fi
    sleep 45
done
systemctl show map-program.service -p Result -p SubState -p ExecMainStatus \
    > "$ROOT/artifacts/service-terminal.txt"
code=$(systemctl show map-program.service -p ExecMainStatus --value)
printf '%s\n' "$code" > "$ROOT/artifacts/train_exit_code"
exit "$code"
