#!/usr/bin/env bash
# X0.1 analyses on cpu-angad: every Part 2.2 readout, from the existing analysis scripts, unchanged.
#
#   bash project7_retention/reproduction/analyze_cpu.sh RES STEP [STEP ...]
#
# RES = ~/symm/results/project7/X0.1_<YYYYMMDD>. Training outputs are read from the GPU mirror
# $RUNS/<config-hash>/<seed>/out/ (default ~/symm/results/project7/gpu_mirror_61130084/phase1/runs/X0.1,
# copied by project7_retention/training/pull_gpu.sh; nothing is written there). This script builds
# RES/merged/<config-id>/ (hard links, the layout each analysis script expects), writes
# RES/out/<step>/ and RES/logs/<step>.log, and an EXIT file per step.
# Run from ~/symm/repo. Threads 4, nice 19, one step at a time per invocation (bound < 2 GB per
# step; the stated peak of each script is in its own docstring).
# Data: $DATA (default ~/symm/scratch/p7_x0/data/data, the archived stores of data.tar.zst).
# stage2_retention.py reads ~/symm/data/<store> (a constant in the script); it runs with
# HOME=RES/home, where RES/home/symm/data links to $DATA. No analysis code is changed.
set -uo pipefail
RES=$(readlink -f "$1"); shift
DATA=${DATA:-$HOME/symm/scratch/p7_x0/data/data}
RUNS=${RUNS:-$HOME/symm/results/project7/gpu_mirror_61130084/phase1/runs/X0.1}
PY=${PY:-$HOME/symm/venv/bin/python}
REPO=$(pwd)
export PYTHONPATH=$REPO MPLBACKEND=Agg OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
hash_of() { "$PY" -c "import hashlib,json,sys;print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12])" \
            "$REPO/project7_retention/reproduction/configs/train/$1.json"; }
mkdir -p "$RES/out" "$RES/logs" "$RES/merged"

merge() {   # merged/<cfg>/... = union of runs/<hash>/<seed>/out/ (hard links); arm names renamed for T_j3
    local cfg=$1 h; h=$(hash_of "$cfg")
    [ -d "$RES/merged/$cfg" ] && return 0
    mkdir -p "$RES/merged/$cfg"
    for d in "$RUNS/$h"/*/out; do
        [ -f "$(dirname "$d")/EXIT" ] && [ "$(cat "$(dirname "$d")/EXIT")" = 0 ] || { echo "skip unfinished $d"; continue; }
        cp -al "$d"/. "$RES/merged/$cfg/"
    done
    if [ "$cfg" = T_j3 ]; then
        mv "$RES/merged/T_j3/base_tr" "$RES/merged/T_j3/translation"
        mv "$RES/merged/T_j3/base_rot" "$RES/merged/T_j3/rotation"
    fi
}

run() {     # run STEP command...
    local step=$1; shift
    [ -f "$RES/out/$step/EXIT" ] && { echo "$step already done"; return 0; }
    mkdir -p "$RES/out/$step"
    echo "$(date -u +%FT%TZ) $*" > "$RES/out/$step/command.txt"
    /usr/bin/time -v nice -n 19 "$@" > "$RES/logs/$step.log" 2>&1
    echo $? > "$RES/out/$step/EXIT"
    echo "$step exit $(cat "$RES/out/$step/EXIT")"
}

A=project5_symmetry/analysis
for STEP in "$@"; do case $STEP in
  # R1 (and R4): leak-free orbit-phase decoding, C2 and C4
  phase_block_k5) merge T_k5; run $STEP "$PY" $A/phase_decoding_block.py --runs "$RES/merged/T_k5" \
      --data-root "$DATA/symmetry" --threads 4 --out "$RES/out/$STEP/phase_block.csv" ;;
  # R2: isotypic RA (run_spectrum); SCI, legacy RA, corrected RA and PAA (ra_sci.py, position means)
  spectrum_k5) merge T_k5; run $STEP "$PY" $A/run_spectrum.py --runs "$RES/merged/T_k5" \
      --data-root "$DATA/symmetry" --threads 4 --out "$RES/out/$STEP/spectrum.csv" ;;
  sci_k5) merge T_k5; run $STEP "$PY" -m project7_retention.reproduction.ra_sci --runs "$RES/merged/T_k5" \
      --data-root "$DATA/symmetry" --threads 4 --out "$RES/out/$STEP/ra_sci" ;;
  # R3 (and R4): replay and orbit-phase decoding at k = 0, 1, 5
  replay_k0|replay_k1|replay_k5) K=${STEP#replay_k}; merge T_k$K; run $STEP "$PY" $A/run_replay.py \
      --runs "$RES/merged/T_k$K" --data-root "$DATA/symmetry" --threads 4 --out "$RES/out/$STEP/replay.csv" ;;
  phase_k0|phase_k1) K=${STEP#phase_k}; merge T_k$K; run $STEP "$PY" $A/run_phase_decoding.py \
      --runs "$RES/merged/T_k$K" --data-root "$DATA/symmetry" --group c2 --threads 4 --out "$RES/out/$STEP/phase.csv" ;;
  # R5: graded-cue sweep
  weakbreak) merge T_wb; run $STEP "$PY" $A/run_weakbreak_snr.py --runs "$RES/merged/T_wb" --data-root "$DATA" \
      --threads 4 --out "$RES/out/$STEP/weakbreak_snr.csv" ;;
  # R6 and R8: retention (secondary clock) per network; translation at step 80000, roomaux final
  retention_*) merge T_j3; ARM_SEED=${STEP#retention_}; ARM=${ARM_SEED%_*}; SEED=${ARM_SEED##*_}
      CK=ckpt_80000.pt; [ "$ARM" = roomaux ] && CK=ckpt_final.pt
      mkdir -p "$RES/home/symm"; [ -e "$RES/home/symm/data" ] || ln -s "$DATA" "$RES/home/symm/data"
      run $STEP env HOME="$RES/home" "$PY" $A/stage2_retention.py --checkpoint "$RES/merged/T_j3/$ARM/seed_$SEED/$CK" \
      --out-prefix "$RES/out/$STEP/$ARM_SEED" --cache-dir "$RES/out/$STEP/cache" --knn --threads 4 ;;
  # R7: converged loss of the networks (lref), the oracle worth and payoff ratio (no network; L_ref is
  # left out of worth_room, so payoff_ratio.txt prints nan for V / L_ref), the contrast rows
  lref) merge T_j3; run $STEP "$PY" $A/worth_exact.py --part lref --runs "$RES/merged/T_j3/translation" \
      --out "$RES/out/$STEP" ;;
  worth_room) run $STEP "$PY" $A/worth_exact.py --part room --workers 4 \
      --out "$RES/out/$STEP" ;;
  payoff) run $STEP "$PY" $A/payoff_ratio.py --worth "$RES/out/worth_room/worth_summary.csv" \
      --data "$DATA/compartment/translation" --out "$RES/out/$STEP/payoff_ratio.txt" ;;
  contrast_c5|contrast_c80) C=${STEP#contrast_c}   # the call of oracle_tables_20261118/queue_tables.sh, lane 1
      run $STEP "$PY" project7_retention/analysis/pomdp_quantities.py --factory project7_retention.pomdp.layouts:make \
      --param family=rooms_contrast --param side=6 --param stub=22 --param link=23 --param contrast=$C \
      --n 500 --T 200 --seed 0 --ks 1 2 4 5 8 16 --payoff-k 5 --lag-from room=side \
      --out "$RES/out/$STEP" --tag contrast_corrected_c$C ;;
  # R8: memory subspace W and position R^2 with W ablated
  memory) merge T_j3; run $STEP "$PY" $A/r3_memory_ablation.py --runs "$RES/merged/T_j3" --data "$DATA/compartment" \
      --seeds 20 21 22 --threads 4 --out "$RES/out/$STEP" ;;
  # R9: fixed points and Jacobian spectra, translation and rotation
  dynamics) merge T_j3; run $STEP "$PY" $A/dynamics_jacobian.py --runs "$RES/merged/T_j3" --data "$DATA/compartment" \
      --seeds 20 21 22 --parts validate translation rotation aggregate --threads 4 --out "$RES/out/$STEP" ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac; done
