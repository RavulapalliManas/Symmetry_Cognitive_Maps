#!/usr/bin/env bash
# Retention queue (one process at a time): validation V1 (main-text store, baseline tables, 8 main-text
# networks), the 12 pilot networks (Maze-generated 200-step paths), validation V2 (Maze-generated baseline
# paths, 8 main-text networks). Each job: nice 19, 4 BLAS/OMP/torch threads, /usr/bin/time -v. Peak < 1 GB.
set -u
R=$HOME/symm/results/cosyne_pilot_v1
PY=$HOME/symm/venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$R"
run() {  # tag condition source checkpoint
  [ -f "parts/$1_summary.csv" ] && return
  echo "$(date -u +%FT%T) start $1" >> logs/retention_queue.log
  nice -n 19 /usr/bin/time -v "$PY" pilot_retention.py --checkpoint "$4" --condition "$2" --source "$3" \
    --out-prefix "parts/$1" --cache-dir "$R/cache_ret" > "logs/$1.log" 2>&1
  echo "$(date -u +%FT%T) exit $? $1 $(grep 'Maximum resident' logs/$1.log)" >> logs/retention_queue.log
}
J=$HOME/symm/runs_l40s/j3_comp/compartment/translation
for s in 20 21 22 23 24 25 26 27; do run "v1store_baseline_s$s" baseline store "$J/seed_$s/ckpt_80000.pt"; done
for c in landmark_wall_c0.1 landmark_centre_c0.25 landmark_corner_c1; do
  for s in 00 01 02 03; do run "pilot_${c}_s$s" "$c" maze "$R/checkpoints/$c/seed_$s/ckpt_80000.pt"; done
done
for s in 20 21 22 23 24 25 26 27; do run "v2maze_baseline_s$s" baseline maze "$J/seed_$s/ckpt_80000.pt"; done
echo "$(date -u +%FT%T) DONE" >> logs/retention_queue.log
