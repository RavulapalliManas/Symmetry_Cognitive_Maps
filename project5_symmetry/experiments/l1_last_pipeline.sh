#!/bin/bash
# L1 sensitivity: phase_block and c1 (c2) on the LAST-step weights (30,000 steps, ckpt_last.pt, copied as
# runs_l40s/L1_last/<arch>/s2/<hd>/seed_NN/ckpt_final.pt) instead of the early-stopped selection, for
# GRU/LSTM/transformer parity and transformer full. Waits for the layer-wise pipeline to finish so that
# at most 4 processes run. Existing CSVs are skipped.
set -u
RES=$HOME/symm/results/checks/L1/last
RUNS=$HOME/symm/runs_l40s/L1_last
DATA=$HOME/symm/data/symmetry
PY="env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE nice -n 10 $HOME/symm/venv/bin/python project5_symmetry/analysis/l1_adapter_run.py"
until grep -q "^done" $HOME/symm/results/checks/L1/pipeline_layers.log 2>/dev/null; do sleep 30; done
mkdir -p $RES/pb $RES/c1
CMDS=$RES/commands_$(date -u +%Y%m%dT%H%M%SZ).txt
: > $CMDS
for AH in gru/parity lstm/parity transformer/parity transformer/full; do
  A=${AH%/*}; HD=${AH#*/}
  for S in 20 21 22 23 24; do
    D=$RUNS/$A/s2/$HD/seed_$S; TAG=${A}_last_${HD}_seed_$S
    [ -f $RES/pb/$TAG.csv ] || echo "$PY phase_decoding_block --runs $D --data-root $DATA --out $RES/pb/$TAG.csv > $RES/pb/$TAG.log 2>&1" >> $CMDS
    [ -f $RES/c1/$TAG.csv ] || echo "$PY c1_group_transfer --checkpoint $D/ckpt_final.pt --data-root $DATA --group c2 --out $RES/c1/$TAG.csv > $RES/c1/$TAG.log 2>&1" >> $CMDS
  done
done
echo "$(wc -l < $CMDS) commands -> $CMDS  start $(date -u +%H:%M:%S)"
cd $HOME/symm/repo && xargs -P 4 -d "\n" -I{} bash -c "{}" < $CMDS
echo "done $(date -u +%H:%M:%S)"
