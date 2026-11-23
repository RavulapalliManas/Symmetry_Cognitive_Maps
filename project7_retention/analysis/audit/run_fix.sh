#!/bin/bash
# Re-measure pass after the jackknife fix (21 November 2026): every network whose first-pass row had fewer than 10
# jackknife replicates or no kept class (M6, y3_selfmotion, A2 odour rodent worlds, S2 with the global grouping,
# and any figure-5 world found below), into repchange_<figs>_fix.jsonl. Queued after the supplementary fig1 pass
# (slot 2), so the 2-job limit holds.
set -u
A=$HOME/symm/results/project7/audit_20261121
cd $HOME/symm/repo
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
until [ -s $A/repchange/status_supp.txt ]; do sleep 30; done
W=$(python3 - <<PY
import json, glob
w = {'matched_', 'y3_selfmotion', 'odour_identity_rodent', 'odour_shared_rodent', 's2_'}
for l in open('$A/repchange/repchange_fig5.jsonl'):
    r = json.loads(l)
    for k, v in r.items():
        if isinstance(v, dict) and v.get('n_classes', 0) >= 2 and v.get('n_jack', 10) < 10:
            w.add(r['world'])
print(' '.join(sorted(w)))
PY
)
echo "$(date -u +%FT%TZ) fix worlds: $W" >> $A/repchange/status_fix.txt
bash project7_retention/analysis/guarded_run.sh repchange_fix $A/repchange/repchange_fix.log $A/repchange/status_fix.txt \
  $A/repchange/DONE_repchange_fig2_fig4_fig5_fig6_fix -- $HOME/symm/venv/bin/python project7_retention/analysis/audit/repchange.py measure \
  --manifest $A/manifest/manifest.csv --figure fig2 fig4 fig5 fig6 --worlds $W --suffix _fix --repo . --out $A/repchange
