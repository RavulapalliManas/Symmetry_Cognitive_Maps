#!/usr/bin/env bash
# Sensitivity (not main-text): pilot networks with the baseline lag clock (--clock baseline). Same job rules.
set -u
R=$HOME/symm/results/cosyne_pilot_v1
PY=$HOME/symm/venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$R"
for c in landmark_wall_c0.1 landmark_centre_c0.25 landmark_corner_c1; do
  for s in 00 01 02 03; do
    t="sens_clockbase_${c}_s$s"
    [ -f "parts/${t}_summary.csv" ] && continue
    echo "$(date -u +%FT%T) start $t" >> logs/sensitivity_queue.log
    nice -n 19 /usr/bin/time -v "$PY" pilot_retention.py --checkpoint "$R/checkpoints/$c/seed_$s/ckpt_80000.pt" \
      --condition "$c" --source maze --clock baseline --out-prefix "parts/$t" --cache-dir "$R/cache_sens" > "logs/$t.log" 2>&1
    echo "$(date -u +%FT%T) exit $? $t $(grep 'Maximum resident' logs/$t.log)" >> logs/sensitivity_queue.log
  done
done
echo "$(date -u +%FT%T) DONE" >> logs/sensitivity_queue.log
