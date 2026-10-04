#!/bin/bash
# L1 EXPLORATORY: phase_block and c1 (c2) on the transformer residual stream after each block (1-4),
# through l1_adapter_run.py --tf-layer K. Trained full/parity (seeds 20-24) and axis seed 20 (control),
# phase_block and c1; untrained full/parity seeds 20-21, phase_block only.
# At most 4 processes; one output file per (analysis, network, layer); existing CSVs are skipped.
set -u
RES=$HOME/symm/results/checks/L1/layers
RUNS=$HOME/symm/runs_l40s
DATA=$HOME/symm/data/symmetry
PY="env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE nice -n 10 $HOME/symm/venv/bin/python project5_symmetry/analysis/l1_adapter_run.py"
mkdir -p $RES/pb $RES/c1
CMDS=$RES/commands_$(date -u +%Y%m%dT%H%M%SZ).txt
: > $CMDS
add() {  # trained|untrained hd seed with_c1
  local TR=$1 HD=$2 S=$3 C1=$4 ROOT
  [ $TR = trained ] && ROOT=$RUNS/L1_transformer || ROOT=$RUNS/L1_transformer_init
  local D=$ROOT/s2/$HD/seed_$S
  for K in 1 2 3 4; do
    local TAG=transformer_${TR}_${HD}_seed_${S}_L$K
    [ -f $RES/pb/$TAG.csv ] || echo "$PY --tf-layer $K phase_decoding_block --runs $D --data-root $DATA --out $RES/pb/$TAG.csv > $RES/pb/$TAG.log 2>&1" >> $CMDS
    [ $C1 = 1 ] && { [ -f $RES/c1/$TAG.csv ] || echo "$PY --tf-layer $K c1_group_transfer --checkpoint $D/ckpt_final.pt --data-root $DATA --group c2 --out $RES/c1/$TAG.csv > $RES/c1/$TAG.log 2>&1" >> $CMDS; }
  done
}
for HD in full parity; do for S in 20 21 22 23 24; do add trained $HD $S 1; done; done
add trained axis 20 1
for HD in full parity; do for S in 20 21; do add untrained $HD $S 0; done; done
echo "$(wc -l < $CMDS) commands -> $CMDS  start $(date -u +%H:%M:%S)"
cd $HOME/symm/repo && xargs -P 4 -d "\n" -I{} bash -c "{}" < $CMDS
echo "done $(date -u +%H:%M:%S)"
