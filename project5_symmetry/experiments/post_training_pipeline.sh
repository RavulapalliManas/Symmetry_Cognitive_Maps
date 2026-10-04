#!/bin/bash
# Post-training analyses for one L40S job, run on cpu-angad.
#   usage: post_training_pipeline.sh <job>      job in j1_main j4_a2 j5_d1 j5_d3 j2_learned j3_comp
# Expects the job's runs at ~/symm/runs_l40s/<job> (streamed from the L40S through the Mac, which
# stores nothing). Every command writes its own CSV and log (one writer per file). Commands run
# NPROC at a time (default 8) with 4 BLAS threads each: 32 of cpu-angad's 56 cores.
# Peak memory: each analysis is under 1 GB (see each script's docstring); 8 at once < 8 GB.
set -u
JOB=$1
P=~/symm/venv/bin/python
A=project5_symmetry/analysis
R=${RUNS:-~/symm/runs_l40s/$JOB}       # RUNS / OUT override for testing
D=~/symm/data/symmetry
DC=~/symm/data/compartment
O=${OUT:-~/symm/results/$JOB}
mkdir -p "$O"
cd ~/symm/repo || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
L=$O/commands.txt
: > "$L"
add() { echo "$1 > $2.log 2>&1 || echo \"FAILED $2\" >> $O/failed.txt" >> "$L"; }   # command, output stem

case $JOB in
  j1_main)
    mkdir -p "$O/e1" "$O/c1"
    for c in s1 s2 s4; do
      add "$P $A/phase_decoding_block.py --runs $R/$c --data-root $D --out $O/phase_block_$c.csv" "$O/phase_block_$c"
      add "$P $A/run_map_quality.py --runs $R/$c --data-root $D --out $O/map_quality_$c.csv" "$O/map_quality_$c"
      for h in full axis parity const; do
        add "$P $A/a2_spatial_info_shuffle.py --runs $R/$c/$h --data-root $D --out $O/a2_${c}_$h.csv" "$O/a2_${c}_$h"
      done
    done
    for h in full axis parity const; do
      for ck in "$R"/s2/$h/seed_*/ckpt_final.pt; do
        s=$(basename "$(dirname "$ck")")
        add "$P $A/e1_mirror_test.py --checkpoint $ck --hd-mode $h --cond s2 --seed ${s#seed_} --out $O/e1/${h}_$s.csv" "$O/e1/${h}_$s"
        add "$P $A/c1_transfer_probe.py --code network --checkpoint $ck --hd-mode $h --data-dir $D/s2 --out $O/c1/net_${h}_$s.csv" "$O/c1/net_${h}_$s"
      done
      for s in 0 1 2; do
        add "$P $A/c1_transfer_probe.py --code untrained --hd-mode $h --seed $s --out $O/c1/untrained_${h}_$s.csv" "$O/c1/untrained_${h}_$s"
        add "$P $A/c1_transfer_probe.py --code views --hd-mode $h --seed $s --out $O/c1/views_${h}_$s.csv" "$O/c1/views_${h}_$s"
      done
    done
    for s in 0 1 2; do
      for k in ideal ideal_folded; do
        add "$P $A/c1_transfer_probe.py --code $k --seed $s --out $O/c1/${k}_$s.csv" "$O/c1/${k}_$s"
      done
    done
    add "$P $A/e4_anchoring.py --runs $R/s2 --data-root $D --out $O/e4_reference.csv" "$O/e4_reference"
    ;;
  j4_a2)
    for h in full axis parity const; do
      add "$P $A/b1_winding.py --runs $R/a2/$h --data-dir $D/a2 --out $O/b1_$h.csv" "$O/b1_$h"
    done
    ;;
  j5_d1|j5_d3)
    # E3 gate: map formation first. If sRSA sits at the untrained level (0.24-0.26, A1), there is no
    # map to fold, and "no axis/parity split" says nothing about the objective.
    for h in full axis parity const; do
      add "$P $A/run_map_quality.py --runs $R/s2/$h --data-root $D --out $O/map_quality_$h.csv" "$O/map_quality_$h"
      add "$P $A/phase_decoding_block.py --runs $R/s2/$h --data-root $D --out $O/phase_block_$h.csv" "$O/phase_block_$h"
    done
    ;;
  j2_learned)
    add "$P $A/run_map_quality.py --runs $R --data-root $D --out $O/map_quality.csv" "$O/map_quality"
    add "$P $A/phase_decoding_block.py --runs $R --data-root $D --out $O/phase_block.csv" "$O/phase_block"
    add "$P $A/e4_anchoring.py --runs $R --data-root $D --out $O/e4.csv" "$O/e4"
    ;;
  j3_comp)
    mkdir -p "$O/c2"
    add "$P $A/run_compartments.py --runs $R --data-root $DC --out $O/compartments.csv" "$O/compartments"
    first=""
    for ck in "$R"/compartment/*/seed_*/ckpt_final.pt; do
      m=$(basename "$(dirname "$(dirname "$ck")")"); s=$(basename "$(dirname "$ck")")
      first=${first:-$ck}
      add "$P $A/c2_td_discrimination.py --code network --checkpoint $ck --data-root $DC --out $O/c2/net_${m}_$s.csv" "$O/c2/net_${m}_$s"
    done
    for m in translation rotation; do
      for s in 0 1 2; do
        add "$P $A/c2_td_discrimination.py --code untrained --checkpoint $first --mode $m --seed $s --data-root $DC --out $O/c2/untrained_${m}_$s.csv" "$O/c2/untrained_${m}_$s"
      done
    done
    ;;
  *) echo "unknown job $JOB"; exit 1 ;;
esac

[ -n "${DRY:-}" ] && { cat "$L"; exit 0; }                     # DRY=1: list commands only
echo "$(wc -l < "$L") commands for $JOB, start $(date -u +%H:%M:%S)" | tee "$O/status.txt"
nice -n 10 xargs -P "${NPROC:-8}" -d '\n' -I{} bash -c '{}' < "$L"
echo "done $(date -u +%H:%M:%S); failed: $(cat "$O/failed.txt" 2>/dev/null | wc -l)" | tee -a "$O/status.txt"
