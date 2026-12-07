#!/bin/bash
# Parent replaces this marker with base64 JSON before launch. No credential material.
# Requires a CUDA PyTorch DLAMI, AWS CLI, Python 3, systemd, and shutdown=terminate.
set -Eeuo pipefail
trap 'result=$?; if (( result != 0 )); then /sbin/shutdown -h now; fi' EXIT
umask 077
RUN_CONFIG_B64='__RUN_CONFIG_B64__'
ROOT=/opt/context-reuse
prefix=''
region=''
mkdir -p "$ROOT/artifacts" "$ROOT/src"
exec > "$ROOT/artifacts/bootstrap.log" 2>&1
bootstrap_finish() {
    local result=$?
    trap - EXIT
    if (( result != 0 )); then
        printf '%s\n' "$result" > "$ROOT/artifacts/bootstrap_exit_code"
        if [[ -n "$prefix" && -n "$region" ]]; then
            if ! timeout 20s aws s3 sync "$ROOT/artifacts" "$prefix/artifacts" \
                --region "$region" --only-show-errors --no-follow-symlinks; then
                printf 'Bootstrap artifact upload failed\n' >&2
            fi
        fi
        /sbin/shutdown -h now
    fi
    exit "$result"
}
trap bootstrap_finish EXIT
export AWS_MAX_ATTEMPTS=1 AWS_PAGER=''

# Arm the independent hard stop before downloads, package installation, or training.
printf '%s' "$RUN_CONFIG_B64" | base64 --decode > "$ROOT/run-config.json"
stop_epoch=$(python3 - "$ROOT/run-config.json" <<'PY'
import json, math, sys, time
c = json.load(open(sys.argv[1]))
budget = float(c['approved_budget_usd'])
rate = float(c['conservative_hourly_usd'])
storage_reserve = float(c['storage_reserve_usd'])
start, stop = c['budget_start_epoch'], c['stop_epoch']
if not all(math.isfinite(x) and x > 0 for x in (budget, rate)):
    raise ValueError('Explicit positive approved budget and current conservative hourly rate required')
if type(start) is not int or type(stop) is not int or not start <= time.time() < stop:
    raise ValueError('Explicit launch epoch and future stop epoch required')
if not math.isfinite(storage_reserve) or not 0 <= storage_reserve < budget:
    raise ValueError('Explicit storage reserve within the approved budget required')
if (stop - start) * rate / 3600 + storage_reserve > budget or stop - start > 16 * 3600:
    raise ValueError('Stop epoch exceeds the approved compute and EBS budget')
print(stop)
PY
)
deadline=$(date -u -d "@$stop_epoch" '+%Y-%m-%d %H:%M:%S UTC')
cat > /etc/systemd/system/context-reuse-budget.service <<'UNIT'
[Unit]
Description=Context reuse absolute budget stop
[Service]
Type=oneshot
ExecStart=/sbin/shutdown -h now
UNIT
cat > /etc/systemd/system/context-reuse-budget.timer <<UNIT
[Unit]
Description=Context reuse absolute budget deadline
[Timer]
OnCalendar=$deadline
AccuracySec=1s
RandomizedDelaySec=0
Persistent=true
Unit=context-reuse-budget.service
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now context-reuse-budget.timer

python3 - "$ROOT/run-config.json" > "$ROOT/bootstrap-fields" <<'PY'
import json, re, sys
c = json.load(open(sys.argv[1]))
prefix, key, region = c['s3_prefix'], c['source_archive_key'], c['aws_region']
config_key = c.get('run_config_key', '')
if not re.fullmatch(r's3://[a-z0-9.-]+/[A-Za-z0-9_./-]+', prefix):
    raise ValueError('s3_prefix must identify the parent-approved run prefix')
if not re.fullmatch(r'[A-Za-z0-9_./-]+', key) or key.startswith('/') or '..' in key.split('/'):
    raise ValueError('source_archive_key must be relative to s3_prefix')
if config_key and (not re.fullmatch(r'[A-Za-z0-9_./-]+', config_key)
                   or config_key.startswith('/') or '..' in config_key.split('/')):
    raise ValueError('run_config_key must be relative to s3_prefix')
if not re.fullmatch(r'[a-z]{2}-[a-z]+-[0-9]+', region):
    raise ValueError('Explicit AWS region required')
for field in ('memory_max_bytes', 'cpu_quota_percent', 'shutdown_reserve_seconds'):
    if type(c[field]) is not int or c[field] <= 0:
        raise ValueError(f'Positive integer {field} required')
for value in (prefix.rstrip('/'), key, region, c['memory_max_bytes'], c['cpu_quota_percent'], config_key):
    print(value)
PY
mapfile -t fields < "$ROOT/bootstrap-fields"
prefix=${fields[0]}
source_key=${fields[1]}
region=${fields[2]}
memory_max=${fields[3]}
cpu_quota=${fields[4]}
config_key=${fields[5]}
if [[ -n "$config_key" ]]; then
    timeout 60s aws s3 cp "$prefix/$config_key" "$ROOT/full-run-config.json" \
        --region "$region" --only-show-errors
    cp "$ROOT/full-run-config.json" "$ROOT/run-config.json"
fi
timeout 60s aws s3 cp "$prefix/$source_key" "$ROOT/source.tar.gz" \
    --region "$region" --only-show-errors
python3 - "$ROOT" <<'PY'
import pathlib, sys, tarfile
root = pathlib.Path(sys.argv[1])
with tarfile.open(root / 'source.tar.gz') as archive:
    for member in archive.getmembers():
        path = pathlib.PurePosixPath(member.name)
        if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
            raise ValueError('Source archive contains an escaping path or non-regular member')
    archive.extractall(root / 'src', filter='data')
PY
cp "$ROOT/src/project5_symmetry/experiments/context_reuse_launch/run.sh" "$ROOT/run.sh"
cp "$ROOT/run-config.json" "$ROOT/artifacts/run-config.json"
remaining=$(( stop_epoch - $(date +%s) ))
(( remaining > 0 ))
cat > /etc/systemd/system/context-reuse.service <<UNIT
[Unit]
Description=Single context reuse GPU worker
After=network-online.target
Wants=network-online.target
[Service]
Type=exec
WorkingDirectory=$ROOT
ExecStart=/bin/bash $ROOT/run.sh $ROOT/run-config.json
MemoryMax=$memory_max
MemorySwapMax=0
CPUQuota=$cpu_quota%
RuntimeMaxSec=$remaining
TimeoutStopSec=70
KillMode=mixed
Restart=no
StandardOutput=append:$ROOT/artifacts/service.log
StandardError=append:$ROOT/artifacts/service.log
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now context-reuse.service
