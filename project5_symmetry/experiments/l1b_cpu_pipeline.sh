#!/bin/bash
# L1b analyses on cpu-angad: phase_block, c1 goal leak (c2) and e1 mirror test for the 20 GRU-k5 networks,
# through analysis/l1_adapter_run.py. At most 4 processes; OMP_NUM_THREADS=4, nice 10.
# Output: ~/symm/results/checks/L1/L1b/{pb,c1,e1}/gruk5_trained_<hd>_seed_<NN>.csv (skipped when present).
set -u
RES=$HOME/symm/results/checks/L1/L1b
ROOT=$HOME/symm/runs_l40s/L1b_gruk5
DATA=$HOME/symm/data/symmetry
PY="env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE nice -n 10 $HOME/symm/venv/bin/python project5_symmetry/analysis/l1_adapter_run.py"
mkdir -p $RES/pb $RES/c1 $RES/e1
CMDS=$RES/commands_$(date -u +%Y%m%dT%H%M%SZ).txt
: > $CMDS
for HD in full parity axis const; do
  for S in 20 21 22 23 24; do
    D=$ROOT/s2/$HD/seed_$S; CK=$D/ckpt_final.pt; TAG=gruk5_trained_${HD}_seed_$S
    [ -f $CK ] || { echo "missing $CK" >&2; continue; }
    [ -f $RES/pb/$TAG.csv ] || echo "$PY phase_decoding_block --runs $D --data-root $DATA --out $RES/pb/$TAG.csv > $RES/pb/$TAG.log 2>&1" >> $CMDS
    [ -f $RES/c1/$TAG.csv ] || echo "$PY c1_group_transfer --checkpoint $CK --data-root $DATA --group c2 --out $RES/c1/$TAG.csv > $RES/c1/$TAG.log 2>&1" >> $CMDS
    [ -f $RES/e1/$TAG.csv ] || echo "$PY e1_mirror_test --checkpoint $CK --hd-mode $HD --cond s2 --seed $S --out $RES/e1/$TAG.csv > $RES/e1/$TAG.log 2>&1" >> $CMDS
  done
done
echo "$(wc -l < $CMDS) commands -> $CMDS  start $(date -u +%H:%M:%S)"
cd $HOME/symm/repo && xargs -P 4 -d "\n" -I{} bash -c "{}" < $CMDS
echo "done $(date -u +%H:%M:%S)"
