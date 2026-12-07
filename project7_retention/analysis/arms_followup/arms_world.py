#!/usr/bin/env python3
"""Twin-swap hold stages (latch.py, latch_planted.py, planted_hold.py) on the worlds of the M-arms (ledger section 40,
workstream M). Runs the three scripts unchanged (their recorded hashes stay valid) with run-time patches, the way
weights/m6_ideal.py does for the M6 series:

  world_of  'contrast_corrected_c5|c40|c144' (predictions/M7.json, latent 'side') and 'l4_cue_lag_refractory_L8'
            (predictions/M3.json, latent 'last_room') build the world with bridge.world_from_entry; every other tag goes
            to the previous world_of (rooms_translation and the M6 tags keep their original route).
  OracleCore  m6_ideal.NoisyOracleCore (Gaussian likelihood of a float column with sigma > 0, as the cue channel of the
            cue-lag worlds has). planted_hold.py validate is the gate: posterior difference <= 1e-6 against oracle.run.

usage: arms_world.py {latch|latch_planted|planted_hold} ARGS...   (ARGS as the wrapped script)
Peak memory: as the wrapped stage. Contrast worlds N = 616; l4_cue_lag_refractory_L8 N = 1,440 (dense transitions
A x 1441^2 x 8 B = 66 MB per action set); l4_cue_lag_refractory_L32 has N = 22,340 and is not run (dense transitions
4 x 22,341^2 x 8 B = 16 GB, over the 2 GB cap).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import latch as lt  # noqa: E402
from project7_retention.analysis.weights import latch_planted as lp  # noqa: E402
from project7_retention.analysis.weights import m6_ideal as m6  # noqa: E402
from project7_retention.analysis.weights import planted_hold as ph  # noqa: E402

PRED = Path(__file__).resolve().parents[2] / 'predictions'
# tag -> (predictions file, latent)
TAGS = {'contrast_corrected_c5': ('M7.json', 'side'), 'contrast_corrected_c40': ('M7.json', 'side'),
        'contrast_corrected_c144': ('M7.json', 'side'), 'l4_cue_lag_refractory_L8': ('M3.json', 'last_room')}


def arm_world(tag):
    from project7_retention.training import bridge
    f, latent = TAGS[tag]
    d = json.loads((PRED / f).read_text())
    w = bridge.world_from_entry(d['entries'][tag]['document'])
    return w, w, latent, bridge.layout(w), f.split('.')[0]


def _wrap(orig):
    def world_of(tag):
        return arm_world(tag) if tag in TAGS else orig(tag)
    return world_of


def load_any_arm(orig):
    """latch.load for rooms_translation refuses every checkpoint that is not the matched arm (hidden 500, k 5, loss weight 0,
    80,000 updates): causal_geometry.load_network. M7 trains 250 and 1,000 units and report weight 1, so those checkpoints go
    through the route every other world uses (symmetry_part1.load_network on the run folder, spec hash checked). The matched
    arm keeps the original route, so its results equal the hold table's code path (checked: tests and the s20 reproduction)."""
    def load(tag, ck):
        try:
            return orig(tag, ck)
        except SystemExit as e:
            if tag != 'rooms_translation' or 'not the matched arm' not in str(e):
                raise
        from project7_retention.analysis import symmetry_part1 as sp
        tw = lt.world_of(tag)[0]
        rd, step = Path(ck).parent, Path(ck).stem.split('_', 1)[1]
        core, cfg = sp.load_network(rd, step)
        if cfg['spec_hash'] != tw.spec_hash():
            raise SystemExit('checkpoint of another world')
        return core, int(cfg['seed']), float(core.rnn.hidden_init_sigma)
    return load


def patch():
    m6.patch()                                   # NoisyOracleCore and the M6 world route
    lt.load = load_any_arm(lt.load)
    lt.world_of = _wrap(lt.world_of)
    lp.world_of = _wrap(lp.world_of)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    mod = dict(latch=lt, latch_planted=lp, planted_hold=ph)[argv[0]]
    patch()
    mod.main(argv[1:])


if __name__ == '__main__':
    main()
