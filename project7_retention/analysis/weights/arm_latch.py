#!/usr/bin/env python3
"""GRU control and Y3 loss arms on the ideal-referenced hold measure (parent task, 22 Nov 2026; exploratory secondary;
registration latch/arms/arms_registration.json, written before any arm measurement).

Runs latch.py, latch_planted.py or planted_hold.py unchanged (their recorded hashes stay valid) with run-time patches:
  loader   symmetry_part1.load_network builds the net with config['cell'] (train.build_net(..., cell=...)), so
           layernorm_gru checkpoints (T_gru_control) load; layernorm_rnn configs build exactly as before.
  --arm-e  installs the V3y r2 bridge (senses_retention_gain.install_bridge, sha256 checked) before anything imports the
           bridge. world_of builds the training world from Y3_loss_arms_E_entries.json (the document keeps
           column_gain; its spec hash must equal the original entry's) and the layout from it, so the wall column is
           encoded (sample + offset) * gain as in training. latch.predicted_O and latch_planted.predicted_O multiply
           each column by its gain (the network's target is the gained encoding); the planted filter's float view
           tables are multiplied by the gain (a one-hot column's gain scales every state's likelihood alike).
           Arm L changes only the loss, so its worlds, oracles and ideals are the original Y3 ones (no patch).

usage: arm_latch.py [--arm-e] {latch|latch_planted|planted_hold} ARGS...
Peak memory: as the wrapped stage (Y3 worlds, N <= 1,570).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

E_FILE = Path(__file__).resolve().parents[2] / 'predictions' / 'Y3_loss_arms_E_entries.json'


def load_network(run_dir: Path, step='final'):
    """symmetry_part1.load_network with the config's cell."""
    import torch
    from project7_retention.training import train
    cfg = json.load(open(run_dir / 'config.json'))
    lay = cfg['layout']
    obs_dim = sum(c['width'] for c in lay['obs'])
    act_dim = sum(c['width'] for c in lay['act'])
    net = train.build_net(obs_dim, act_dim, cfg['k'], cfg['hidden'], 0, cell=cfg.get('cell', train.DEFAULT_CELL))
    ck = torch.load(run_dir / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
    net.core.load_state_dict(ck['model']) if hasattr(net, 'core') else net.load_state_dict(ck['model'])
    core = net.core if hasattr(net, 'core') else net
    core.eval()
    return core, cfg


def _patch_manifest():
    """provenance.manifest records module paths relative to the repository and fails on the V3y bridge, which lives
    outside it (the first arm E oracle ran 54 min and then failed here). Modules outside the repository are hidden from
    the original manifest and recorded by absolute path and sha256 instead."""
    from project7_retention import provenance as pv
    orig, root = pv.manifest, Path(pv.__file__).resolve().parents[1]

    def manifest(args=None):
        out = {}
        for name, mod in list(sys.modules.items()):
            f = getattr(mod, '__file__', None)
            if f and name.split('.')[0] in pv.PACKAGES and f.endswith('.py') and not Path(f).resolve().is_relative_to(root):
                out[name] = (mod, str(Path(f).resolve()))
        for name in out:
            del sys.modules[name]
        try:
            m = orig(args)
        finally:
            for name, (mod, _) in out.items():
                sys.modules[name] = mod
        m['modules_outside_repository'] = {f: pv._sha(f) for _, f in out.values()}
        return m
    pv.manifest = manifest


def patch(arm_e=False):
    if arm_e:
        from project7_retention.analysis import senses_retention_gain as sg
        sg.install_bridge()
        _patch_manifest()
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.analysis.weights import latch_planted as lp
    from project7_retention.analysis.weights import planted_hold as ph
    sp.load_network = load_network
    if not arm_e:
        return lt, lp, ph
    import numpy as np
    entries = json.loads(E_FILE.read_text())['entries']

    def wrap_world(orig):
        def world_of(tag):
            tw0, w0, lat, lay0, exp = orig(tag)
            if tag not in entries:
                raise SystemExit(f'{tag}: not an arm E world')
            from project7_retention.training import bridge
            wE = bridge.world_from_entry(entries[tag]['document'])
            if wE.spec_hash() != tw0.spec_hash():
                raise SystemExit(f'{tag}: arm E world spec hash differs from the original')
            lay = bridge.layout(wE)
            if not any(getattr(c, 'gain', 1.0) != 1.0 for c in lay.obs):
                raise SystemExit(f'{tag}: arm E layout carries no gain')
            return wE, w0, lat, lay, 'Y3E'
        return world_of

    def wrap_O(orig):
        def predicted_O(world, lay):
            O = orig(world, lay)
            g = np.concatenate([np.full(c.width, float(getattr(c, 'gain', 1.0))) for c in lay.obs])
            return O * g[None]
        return predicted_O

    class GainOracleCore(ph.OracleCore):
        def __init__(self, world, lay, latent, eps):
            super().__init__(world, lay, latent, eps)      # self.O comes from the patched lt.predicted_O
            self.obs_cols = [(k, off, w, tab * float(getattr(c, 'gain', 1.0)) if k == 'float' else tab)
                             for (k, off, w, tab), c in zip(self.obs_cols, lay.obs)]

    lt.world_of, lp.world_of = wrap_world(lt.world_of), wrap_world(lp.world_of)
    lt.predicted_O, lp.predicted_O = wrap_O(lt.predicted_O), wrap_O(lp.predicted_O)
    ph.OracleCore = GainOracleCore
    return lt, lp, ph


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    arm_e = argv[0] == '--arm-e'
    argv = argv[1:] if arm_e else argv
    lt, lp, ph = patch(arm_e)
    dict(latch=lt, latch_planted=lp, planted_hold=ph)[argv[0]].main(argv[1:])


if __name__ == '__main__':
    main()
