#!/bin/bash
# Round 6 evaluation, run from the Mac after training ends (Mac = transport only; all compute on cpu-angad).
# 1. S3 -> Mac temp -> cpu-angad ~/symm/runs_round6/gpu/runs (ckpt_final, ckpt_0, training_log only), checked by count.
# 2. Retention: r3_eval_worker.py jobs (stage2_retention.py --knn) for all 60 networks, 3 workers x 4 threads, nice 19,
#    output ~/symm/results/round6_review/eval (one writer per file: one cache dir per worker).
# 3. Door decode for R4: bisimulation_k.py --part decode --max-elig 120000 on k1_base (6) and base_tr (6), 1 worker.
set -euo pipefail
K=$HOME/.ssh/google_compute_engine; H=manasvenkatasairavulapalli@34.44.183.8
S3=s3://pythia-fork-experiments-434457397267/capstate/acq/round6/artifacts
T=$(mktemp -d /tmp/r6art.XXXX)
aws s3 sync --quiet $S3/runs/ $T/runs/ --exclude "*" --include "*/ckpt_final.pt" --include "*/ckpt_0.pt" --include "*/training_log.json"
for f in train_k5.log train_k1.log run.log exit_code; do aws s3 cp --quiet $S3/$f $T/ || true; done
n=$(find $T/runs -name ckpt_final.pt | wc -l | tr -d ' '); echo "final checkpoints: $n"; [ "$n" = 60 ]
ssh -i $K $H 'test ! -e ~/symm/runs_round6 && mkdir -p ~/symm/runs_round6/gpu'
scp -q -r -i $K $T/runs $T/*.log $T/exit_code "${H}:symm/runs_round6/gpu/"
rm -rf $T
scp -q -i $K "$(dirname "$0")/../../analysis/r3_eval_worker.py" "${H}:symm/results/round6_review/r3_eval_worker.py"
ssh -i $K $H 'set -e; n=$(find ~/symm/runs_round6/gpu/runs -name ckpt_final.pt | wc -l); echo "on cpu-angad: $n"; test $n = 60
E=$HOME/symm/results/round6_review/eval; mkdir -p $E; : > $E/all.txt
for d in ~/symm/runs_round6/gpu/runs/*/seed_*; do a=$(basename $(dirname $d)); s=${d##*seed_}; echo "retention ${a}_s${s#0}_final $d/ckpt_final.pt" >> $E/all.txt; done
wc -l < $E/all.txt
for w in 0 1 2; do awk -v w=$w "NR%3==w" $E/all.txt > $E/jobs_w$w; tmux new-session -d -s r6eval_w$w "nice -n 19 $HOME/symm/venv/bin/python $HOME/symm/results/round6_review/r3_eval_worker.py --jobs $E/jobs_w$w --worker $w --out $E > $E/worker_$w.out 2>&1"; done
D=$HOME/symm/results/round6_review/door_r6; mkdir -p $D; : > $D/jobs.txt
for a in k1_base base_tr; do for s in 20 21 22 23 24 25; do echo "${a}_s$s $HOME/symm/runs_round6/gpu/runs/$a/seed_$s/ckpt_final.pt" >> $D/jobs.txt; done; done
tmux new-session -d -s r6door "cd ~/symm/repo && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 /usr/bin/time -v ~/symm/venv/bin/python project5_symmetry/analysis/bisimulation_k.py --part decode --out $D --max-elig 120000 --threads 4 --ckpts $D/jobs.txt > $D/decode.log 2>&1"
tmux ls | grep r6'
