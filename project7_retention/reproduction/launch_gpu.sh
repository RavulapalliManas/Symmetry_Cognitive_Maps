#!/usr/bin/env bash
# X0.1 launch script: one detached training process for one training config and one seed.
#
#   bash project7_retention/reproduction/launch_gpu.sh T_j3 20          # start, detached
#   bash project7_retention/reproduction/launch_gpu.sh T_j3 20 --print  # print the command only
#
# Runs from the repository root that holds the synced copy of ~/symm/repo (on the GPU instance:
# /workspace/x0/repo). Configs: project7_retention/reproduction/configs/train/<id>.json.
# Output: $RUNS/<config-hash>/<seed>/ with command.txt, config.json, source.sha256, train.log,
# EXIT (exit code) and DONE. config-hash = first 12 hex digits of the sha256 of the canonical JSON
# of the config file. An existing run directory is never reused (one writer per output).
# Environment: PY (default /venv/main/bin/python), DATA (default /workspace/x0/data),
# RUNS (default /workspace/phase1/runs/X0.1), RETRY (default empty; RETRY=r2 writes <seed>_r2/ for a rerun
# after a stopped attempt, whose directory stays as it is). Threads: 4 per process (BLAS and torch).
set -euo pipefail
CFG_ID=$1; SEED=$2; MODE=${3:-run}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-/venv/main/bin/python}
DATA=${DATA:-/workspace/x0/data}
RUNS=${RUNS:-/workspace/phase1/runs/X0.1}
CFG=$REPO/project7_retention/reproduction/configs/train/$CFG_ID.json
cd "$REPO"

read -r HASH CMD < <("$PY" - "$CFG" "$SEED" "$PY" "$DATA" <<'PY'
import hashlib, json, shlex, sys
cfg_path, seed, py, data = sys.argv[1:]
cfg = json.load(open(cfg_path))
assert int(seed) in cfg['seeds'], f'seed {seed} not in {cfg["seeds"]}'
h = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
argv = [a.replace('{PY}', py).replace('{DATA}', data).replace('{SEED}', seed) for a in cfg['argv']]
print(h, ' '.join(shlex.quote(a) for a in argv))
PY
)
DIR=$RUNS/$HASH/$SEED${RETRY:+_$RETRY}
CMD=${CMD//\{OUT\}/$DIR/out}
if [ "$MODE" = --print ]; then echo "$DIR"; echo "$CMD"; exit 0; fi
if [ -e "$DIR" ]; then echo "refusing: $DIR exists" >&2; exit 1; fi
mkdir -p "$DIR"
cp "$CFG" "$DIR/config.json"
echo "$CMD" > "$DIR/command.txt"
find project5_symmetry utils project7_retention/reproduction -name '*.py' -o -name '*.json' -o -name '*.sh' \
  | grep -v __pycache__ | sort | xargs sha256sum > "$DIR/source.sha256"
cat > "$DIR/run.sh" <<EOF
#!/usr/bin/env bash
cd "$REPO"
export PYTHONPATH="$REPO" MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
date -u +%FT%TZ > "$DIR/START"
$CMD > "$DIR/train.log" 2>&1
echo \$? > "$DIR/EXIT"
date -u +%FT%TZ > "$DIR/DONE"
EOF
chmod +x "$DIR/run.sh"
nohup setsid "$DIR/run.sh" > /dev/null 2>&1 < /dev/null &
echo "started $CFG_ID seed $SEED -> $DIR"
