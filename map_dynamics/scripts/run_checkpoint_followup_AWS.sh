#!/usr/bin/env bash
# One authorized CPU worker. No model training; immutable source and inputs.
set -Eeuo pipefail
export PATH=/root/.local/bin:/usr/local/bin:$PATH
export AWS_DEFAULT_REGION=us-east-1 AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
records=/var/lib/map-dynamics-followup
mkdir -p "$records/result"
exec > >(tee -a "$records/worker.log") 2>&1
finish() {
 code=$?
 trap - EXIT
 set +e
 printf '%s\n' "$code" > "$records/worker.exit"
 archive_code=0
 timeout 60 aws s3 sync "$records/result" "$archive/result" --only-show-errors --no-progress || archive_code=$?
 for file in worker.log worker.exit tests.log tests.exit diagnose_saved.log diagnose_saved.exit compatibility.log compatibility.exit recover.log recover.exit diagnose_new.log diagnose_new.exit summarize.log summarize.exit commands.log environment.txt run-summary.json; do
  if [[ -f "$records/$file" ]]; then timeout 10 aws s3 cp "$records/$file" "$archive/$file" --only-show-errors || archive_code=$?; fi
 done
 printf '%s\n' "$archive_code" > "$records/archive.exit"
 timeout 10 aws s3 cp "$records/archive.exit" "$archive/archive.exit" --only-show-errors
 shutdown -h now
 if (( code != 0 )); then exit "$code"; fi
 exit "$archive_code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
remaining=$(( $(date -d "$deadline" +%s) - $(date +%s) - 90 ))
test "$remaining" -gt 180
systemd-run --unit=map-dynamics-followup-budget --on-active="${remaining}s" /sbin/shutdown -h now
timeout 120 bash -c 'until aws s3 cp "$archive/budget-armed.json" "$records/budget-armed.json" --only-show-errors; do sleep 3; done'
aws s3 cp "$archive/followup.tar.gz" "$records/followup.tar.gz" --only-show-errors
mkdir "$records/followup"
tar -xzf "$records/followup.tar.gz" -C "$records/followup"
export records campaign archive deadline
# Progress archival stops with this allocation. Final archival runs in finish.
(
 while sleep 60; do
  for file in worker.log tests.log tests.exit diagnose_saved.log diagnose_saved.exit compatibility.log compatibility.exit recover.log recover.exit diagnose_new.log diagnose_new.exit summarize.log summarize.exit commands.log; do
   if [[ -f "$records/$file" ]]; then timeout 10 aws s3 cp "$records/$file" "$archive/$file" --only-show-errors; fi
  done
 done
) &
cat > "$records/work.sh" <<'WORK'
set -Eeuo pipefail
export PATH=/root/.local/bin:/usr/local/bin:$PATH
mkdir -p "$records/campaign" "$records/archived"
aws s3 sync "$campaign" "$records/campaign" --exclude '*' --include config.json --include source.tar.gz --include source_manifest.json --include '*/checkpoint_000000.pt' --include '*/checkpoint_001200.pt' --include '*/final_testing/summary.json' --include '*/final_testing/bank_age_*.npz' --include '*/final_testing/population_age_*.npz' --only-show-errors --no-progress
tar -xzf "$records/campaign/source.tar.gz" -C "$records/archived"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PYTHONPATH="$records/archived/src"
cd "$records/archived"
printf '%s\n' 'uv sync --locked --extra science --no-install-project' >> "$records/commands.log"
uv sync --locked --extra science --no-install-project
uv pip freeze > "$records/environment.txt"
set +e
printf '%s\n' "PYTHONPATH=$PYTHONPATH uv run --project $records/archived --no-sync pytest -q $records/followup/tests/test_checkpoint_followup.py" >> "$records/commands.log"
uv run --project "$records/archived" --no-sync pytest -q "$records/followup/tests/test_checkpoint_followup.py" > "$records/tests.log" 2>&1
code=$?
set -e
cat "$records/tests.log"
printf '%s\n' "$code" > "$records/tests.exit"
aws s3 cp "$records/tests.log" "$archive/tests.log" --only-show-errors
aws s3 cp "$records/tests.exit" "$archive/tests.exit" --only-show-errors
overall=0
if (( code != 0 )); then overall=1; fi
run_stage() {
 label=$1 mode=$2 cap=$3
 shift 3
 remaining=$(( $(date -d "$deadline" +%s) - $(date +%s) - 300 ))
 if (( remaining < cap )); then cap=$remaining; fi
 if (( cap <= 0 )); then
  stage_code=124
  printf '%s\n' 'Stage did not run: original allocation deadline leaves no analysis time.' > "$records/$label.log"
 else
  printf '%q ' "$records/archived/.venv/bin/python" "$records/followup/scripts/analyze_checkpoint_followup.py" --root "$records/archived" --campaign "$records/campaign" --output "$records/result" --mode "$mode" --max-wall-seconds "$cap" --archive-root "$archive/result" --job "$@" >> "$records/commands.log"
  printf '\n' >> "$records/commands.log"
  set +e
  "$records/archived/.venv/bin/python" "$records/followup/scripts/analyze_checkpoint_followup.py" --root "$records/archived" --campaign "$records/campaign" --output "$records/result" --mode "$mode" --max-wall-seconds "$cap" --archive-root "$archive/result" --job "$@" > "$records/$label.log" 2>&1
  stage_code=$?
  set -e
 fi
 cat "$records/$label.log"
 printf '%s\n' "$stage_code" > "$records/$label.exit"
 if (( stage_code != 0 )); then overall=1; fi
 if ! aws s3 cp "$records/$label.log" "$archive/$label.log" --only-show-errors; then overall=1; fi
 if ! aws s3 cp "$records/$label.exit" "$archive/$label.exit" --only-show-errors; then overall=1; fi
}
if (( code == 0 )); then
 saved_jobs=()
 for seed in 21 22 23; do
  for arm in predictive joint_shared joint_context task_shared task_context context_supervised; do
   name="${arm}__seed${seed}"
   if [[ "$name" != task_context__seed23 && "$name" != context_supervised__seed23 ]]; then saved_jobs+=("$name"); fi
  done
 done
 new_jobs=(task_context__seed23 context_supervised__seed23 initial_baseline_seed21 initial_baseline_seed22 initial_baseline_seed23)
 run_stage diagnose_saved diagnose 1800 "${saved_jobs[@]}"
 run_stage compatibility compatibility 300 predictive__seed21
 if (( stage_code == 0 )); then
  run_stage recover recover 1800 "${new_jobs[@]}"
  available_jobs=()
  for name in "${new_jobs[@]}"; do
   if [[ -f "$records/result/recovered/$name/recovery_receipt.json" ]]; then available_jobs+=("$name"); fi
  done
  if (( ${#available_jobs[@]} > 0 )); then run_stage diagnose_new diagnose 3600 "${available_jobs[@]}"; fi
 fi
fi
printf '%q ' "$records/archived/.venv/bin/python" "$records/followup/scripts/summarize_checkpoint_followup.py" --campaign "$records/campaign" --result "$records/result" --output "$records/result/followup-summary.json" >> "$records/commands.log"
printf '\n' >> "$records/commands.log"
set +e
"$records/archived/.venv/bin/python" "$records/followup/scripts/summarize_checkpoint_followup.py" --campaign "$records/campaign" --result "$records/result" --output "$records/result/followup-summary.json" > "$records/summarize.log" 2>&1
code=$?
set -e
cat "$records/summarize.log"
printf '%s\n' "$code" > "$records/summarize.exit"
if (( code != 0 )); then overall=1; fi
python3 - <<'PY'
import json, os
from pathlib import Path
p=Path(os.environ['records'])
r=p/'result'
summary={'recovery_complete': sorted(x.parent.name for x in r.glob('recovered/*/recovery_receipt.json')), 'diagnostics_complete': sorted(x.parent.name for x in r.glob('diagnostics/*/receipt.json')), 'stage_exits':{x.stem:int(x.read_text()) for x in p.glob('*.exit')}, 'missing_stages':[x for x in ('tests','diagnose_saved','compatibility','recover','diagnose_new','summarize') if not (p/(x+'.exit')).is_file()]}
(p/'run-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
PY
exit "$overall"
WORK
remaining=$(( $(date -d "$deadline" +%s) - $(date +%s) - 210 ))
systemd-run --wait --pipe --unit=map-dynamics-checkpoint-followup -p MemoryMax=4G -p CPUQuota=200% -p RuntimeMaxSec="$remaining" -p Environment=OPENBLAS_NUM_THREADS=1 -p Environment=OMP_NUM_THREADS=1 -p Environment=MKL_NUM_THREADS=1 -p "Environment=records=$records" -p "Environment=campaign=$campaign" -p "Environment=archive=$archive" -p "Environment=deadline=$deadline" /bin/bash "$records/work.sh"
