#!/bin/bash
# L1 analyses on cpu-angad: phase_block, c1 goal leak (c2), e1 mirror test, for every trained network and
# for the untrained baseline (seeds 20, 21), all through analysis/l1_adapter_run.py.
# At most 4 processes (xargs -P 4); each loads the s2 TrajectoryDataset (~1.2 GB) at most, under 2 GB.
# One output file per (analysis, network); a command is skipped when its CSV already exists.
# Usage: l1_cpu_pipeline.sh [arch ...]     (default: gru lstm transformer)
set -u
RES=$HOME/symm/results/checks/L1
RUNS=$HOME/symm/runs_l40s
DATA=$HOME/symm/data/symmetry
PY="env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE nice -n 10 $HOME/symm/venv/bin/python project5_symmetry/analysis/l1_adapter_run.py"
ARCHS=${*:-gru lstm transformer}
mkdir -p $RES/pb $RES/c1 $RES/e1
CMDS=$RES/commands_$(date -u +%Y%m%dT%H%M%SZ).txt
: > $CMDS
for A in $ARCHS; do
  for TR in trained untrained; do
    if [ $TR = trained ]; then ROOT=$RUNS/L1_$A; SEEDS="20 21 22 23 24"; else ROOT=$RUNS/L1_${A}_init; SEEDS="20 21"; fi
    for HD in full parity axis const; do
      for S in $SEEDS; do
        D=$ROOT/s2/$HD/seed_$S; CK=$D/ckpt_final.pt; TAG=${A}_${TR}_${HD}_seed_$S
        [ -f $CK ] || { echo "missing $CK" >&2; continue; }
        [ -f $RES/pb/$TAG.csv ] || echo "$PY phase_decoding_block --runs $D --data-root $DATA --out $RES/pb/$TAG.csv > $RES/pb/$TAG.log 2>&1" >> $CMDS
        [ -f $RES/c1/$TAG.csv ] || echo "$PY c1_group_transfer --checkpoint $CK --data-root $DATA --group c2 --out $RES/c1/$TAG.csv > $RES/c1/$TAG.log 2>&1" >> $CMDS
        [ -f $RES/e1/$TAG.csv ] || echo "$PY e1_mirror_test --checkpoint $CK --hd-mode $HD --cond s2 --seed $S --out $RES/e1/$TAG.csv > $RES/e1/$TAG.log 2>&1" >> $CMDS
      done
    done
  done
done
echo "$(wc -l < $CMDS) commands -> $CMDS  start $(date -u +%H:%M:%S)"
cd $HOME/symm/repo && xargs -P 4 -d "\n" -I{} bash -c "{}" < $CMDS
echo "done $(date -u +%H:%M:%S)"
