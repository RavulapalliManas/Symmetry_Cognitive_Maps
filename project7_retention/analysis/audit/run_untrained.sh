#!/bin/bash
# Task 3 step-0 jobs on cpu-angad, queued behind the repchange lanes so at most 2 audit jobs run at once.
#   run_untrained.sh C   waits for repchange lane A, then: M5 step-0 checkpoints, causal_geometry network on each
#                        (seeds 20-27, one at a time), causal_geometry aggregate.
#   run_untrained.sh D   waits for repchange lane B, then: geometry_g3 fig5_worlds, fig5 --step 0, fig5_summary.
#   run_untrained.sh E   waits for lane C, then the task 4 input audit (input_audit.py).
# Every job under guarded_run.sh (1,900 MB cap, nice 19, shell exit + signal line + marker). 4 BLAS threads.
set -u
A=$HOME/symm/results/project7/audit_20261121
RC=$A/repchange
G=project7_retention/analysis/guarded_run.sh
PY=$HOME/symm/venv/bin/python
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $HOME/symm/repo
if [ "$1" = C ]; then
  until grep -q "lane A done" $RC/status_A.txt 2>/dev/null; do sleep 30; done
  O=$A/untrained/m5_step0; mkdir -p $O/logs; S=$O/status.txt
  bash $G m5_ckpts $O/logs/m5_ckpts.log $S $O/ckpts/m5_ckpts.json -- $PY project7_retention/analysis/audit/untrained.py m5_ckpts --out $O/ckpts || exit 1
  for s in 20 21 22 23 24 25 26 27; do
    bash $G network_s$s $O/logs/network_s$s.log $S $O/parts/s${s}_provenance.json -- $PY project7_retention/analysis/causal_geometry.py network \
      --out $O --oracle-dir $A/../causal_rooms_20261120 --checkpoint $O/ckpts/seed_$s/ckpt_0.pt --chunk 100
  done
  bash $G aggregate $O/logs/aggregate.log $S $O/causal_summary.json -- $PY project7_retention/analysis/causal_geometry.py aggregate --out $O
  echo "$(date -u +%FT%TZ) lane C done" >> $S
fi
if [ "$1" = D ]; then
  until grep -q "lane B done" $RC/status_B.txt 2>/dev/null; do sleep 30; done
  O=$A/untrained/fig5_step0; mkdir -p $O; S=$O/status.txt
  R="$HOME/symm/results/project7/gpu_mirror_*/runs/*"
  P="project7_retention/predictions/G1.json project7_retention/predictions/G4.json"
  bash $G fig5_worlds $O/fig5_worlds.log $S $O/DONE_fig5_worlds -- $PY project7_retention/analysis/geometry_g3.py fig5_worlds --runs "$R" --predictions $P --seeds 20-24 --step 0 --out $O && \
  bash $G fig5 $O/fig5_lane0.log $S $O/DONE_fig5_lane0 -- $PY project7_retention/analysis/geometry_g3.py fig5 --runs "$R" --predictions $P --seeds 20-24 --step 0 --out $O --lane 0 --lanes 1 && \
  bash $G fig5_summary $O/fig5_summary.log $S $O/fig5_summary.json -- $PY project7_retention/analysis/geometry_g3.py fig5_summary --out $O
  echo "$(date -u +%FT%TZ) lane D done" >> $S
fi
if [ "$1" = E ]; then              # task 4 input audit, after lane C (keeps the 2-job limit)
  until grep -q "lane C done" $A/untrained/m5_step0/status.txt 2>/dev/null; do sleep 30; done
  O=$A/input_audit; mkdir -p $O
  bash $G input_audit $O/input_audit.log $O/status.txt $O/y3_inputs.json -- $PY project7_retention/analysis/audit/input_audit.py --repo . --out $O/y3_inputs.json
fi
