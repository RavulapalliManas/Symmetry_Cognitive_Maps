#!/usr/bin/env bash
# Phase 0 job queue on cpu-angad (no training). One process per job, 4 jobs at a time, each with
# 4 BLAS/OMP/torch threads and nice 19 (16 threads in total). Peak ~1.3 GB per job (measured on the
# seed-20 validation run), so < 6 GB in total. A job whose summary exists is skipped; every job
# writes only its own prefix.
#   41: 8 networks x 9 path sets (shared probe + 8 scripted policies) x 2 clocks = 144 jobs
#   43: 8 networks x 3 room sides (9, 12, 18) x 2 clocks = 48 jobs
#   42: one job, no network
# usage: bash configs/phase0_queue.sh 41|42|43
set -u
cd ~/symm/repo
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
R=~/symm/results/project7/phase0
P=~/symm/results/project7/pathsets
J=~/symm/runs_l40s/j3_comp/compartment/translation
PY=~/symm/venv/bin/python
mkdir -p $R/logs
jobs() {
  case $1 in
  41) for s in 20 21 22 23 24 25 26 27; do for ps in probe home_base_A_beta0.25 wall_follow_right alternate_T5 alternate_T10 \
        alternate_T15 alternate_T30 alternate_T60 long_A60_short_B5; do for c in junction entry; do
        echo "41 $J/seed_$s/ckpt_80000.pt $P/${ps}_side6.npz $c 41_${ps}_${c}_s$s"; done; done; done ;;
  43) for s in 20 21 22 23 24 25 26 27; do for side in 9 12 18; do for c in junction entry; do
        echo "43 $J/seed_$s/ckpt_80000.pt $P/probe_side${side}.npz $c 43_side${side}_${c}_s$s"; done; done; done ;;
  esac
}
run() {  # part checkpoint pathset clock tag
  [ -f "$R/$1/$5_summary.csv" ] && return 0
  mkdir -p "$R/$1"
  nice -n 19 /usr/bin/time -v $PY project7_retention/analysis/retention.py --checkpoint "$2" --pathset "$3" \
    --clock "$4" --out-prefix "$R/$1/$5" --cache-dir "$R/$1/cache" > "$R/logs/$5.log" 2>&1
  rc=$?   # read before any other command; the first queue read $? after $(date) and logged 0 for all
  echo "$(date -u +%FT%T) exit $rc $5" >> "$R/logs/queue_$1.log"
}
export -f run; export R PY
if [ "$1" = 42 ]; then
  nice -n 19 /usr/bin/time -v $PY project7_retention/analysis/stays.py \
    --retention-csv $R/input/stage2_retention_networks.csv --out-dir $R/42 > $R/logs/42_stays.log 2>&1
  rc=$?
  echo "$(date -u +%FT%T) exit $rc 42_stays" >> $R/logs/queue_42.log
else
  jobs $1 | xargs -P 4 -L 1 bash -c 'run "$@"' _
  echo "$(date -u +%FT%T) DONE $1" >> $R/logs/queue_$1.log
fi
