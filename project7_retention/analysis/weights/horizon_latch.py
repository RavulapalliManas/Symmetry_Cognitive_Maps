#!/usr/bin/env python3
"""latch.py, latch_planted.py and planted_hold.py at prediction horizon k (T_horizon.json and amendment 1; request of
the cross-figure audit session, 23 Nov 2026). The three files are run unchanged (their recorded hashes stay valid) with
run-time patches, applied to latch and latch_planted alike:
  K_H = k, T_READ = T1 - k   module constants read at call time (oracle anchors, required lag, rollout checks, F's
                             k-step rollout seq = act[t .. t + k])
  oracle_predictions_O       its bound defaults (horizon, n_anchor) set to (k, T1 - k): the oracle's q, q_reset, q_twin
                             at horizon k, so V (anchors, required lag) and dq are at horizon k
  load                       a trained network must have k == horizon (its own rollout length, from config k)
  planted_hold.OracleCore    rollout length self.k = k (the planted ideal's F at horizon k)
At k = 5 every patch sets the value the files already hold, so the outputs must equal the stored ones (check stage).

usage: horizon_latch.py --horizon K {latch|latch_planted|planted_hold} ARGS...
       horizon_latch.py check --new DIR --old-table DIR --old-ideal DIR --tags T [T ...]   (compares outputs)
Peak memory: as the wrapped stage; at k = 20 the oracle predictions are 4 x larger per anchor than at k = 5
(3 x 40 x 180 x 20 x D x 8 B, D <= 160: 0.55 GB at chunk 40; use --chunk 20 for k = 20).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def patch(k):
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.analysis.weights import latch_planted as lp
    from project7_retention.analysis.weights import planted_hold as ph
    for m in (lt, lp):
        m.K_H, m.T_READ = k, m.T1 - k
        m.oracle_predictions_O.__defaults__ = (k, m.T1 - k)

        def load(tag, ck, *rest, _orig=m.load):
            core, seed, sig = _orig(tag, ck, *rest)
            kk = getattr(core, 'k', None)
            if kk is not None and int(kk) != k:
                raise SystemExit(f'network rollout length {kk} differs from --horizon {k}')
            return core, seed, sig
        m.load = load

    class HorizonOracleCore(ph.OracleCore):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.k = k
    ph.OracleCore = HorizonOracleCore
    return lt, lp, ph


SKIP = {'seconds', 'manifest', 'peak_rss_mb', 'script_sha256', 'latch_sha256', 'checkpoint', 'out', 'file', 'chunk'}


def _diff(a, b, path=''):
    """Largest absolute numeric difference between two JSON values and the paths that differ in kind."""
    if isinstance(a, dict) and isinstance(b, dict):
        md, bad = 0.0, []
        for key in set(a) | set(b):
            if key in SKIP:
                continue
            if key not in a or key not in b:
                bad.append(f'{path}/{key} missing')
                continue
            m, bb = _diff(a[key], b[key], f'{path}/{key}')
            md, bad = max(md, m), bad + bb
        return md, bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0.0, [f'{path} length {len(a)} != {len(b)}']
        md, bad = 0.0, []
        for i, (x, y) in enumerate(zip(a, b)):
            m, bb = _diff(x, y, f'{path}[{i}]')
            md, bad = max(md, m), bad + bb
        return md, bad
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if np.isnan(a) and np.isnan(b):
            return 0.0, []
        if np.isinf(a) or np.isinf(b):
            return (0.0, []) if a == b else (0.0, [f'{path} {a} != {b}'])
        return abs(float(a) - float(b)), []
    return (0.0, []) if a == b else (0.0, [f'{path} {a!r} != {b!r}'])


def check(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', required=True)
    ap.add_argument('--old-table', required=True)
    ap.add_argument('--old-ideal', required=True)
    ap.add_argument('--tags', nargs='+', required=True)
    a = ap.parse_args(argv)
    new, ot, oi = Path(a.new), Path(a.old_table), Path(a.old_ideal)
    rep = {}
    for t in a.tags:
        zn, zo = np.load(new / f'oracle_all_{t}.npz'), np.load(ot / f'oracle_all_{t}.npz')
        rep[f'oracle_all_{t}.npz'] = dict(same_keys=sorted(zn.files) == sorted(zo.files),
                                         identical=all(np.array_equal(zn[k], zo[k]) for k in zo.files if k in zn.files))
        md, bad = _diff(json.loads((new / f'oracle_all_{t}.json').read_text()), json.loads((ot / f'oracle_all_{t}.json').read_text()))
        rep[f'oracle_all_{t}.json'] = dict(max_abs=md, differ=bad)
        for p in sorted((new / 'parts_all').glob(f'{t}_s*_c*.json')):
            old = (oi if p.name.endswith('_s9000_cTinf.json') else ot) / 'parts_all' / p.name
            md, bad = _diff(json.loads(p.read_text()), json.loads(old.read_text()))
            rep[p.name] = dict(max_abs=md, differ=bad)
    ok = all((r.get('identical', True) and r.get('same_keys', True) and r.get('max_abs', 0) <= 1e-12 and not r.get('differ'))
             for r in rep.values())
    doc = dict(passed=ok, bar='npz arrays identical; every JSON number within 1e-12 (timing, manifest, hashes, paths skipped)',
               files=rep)
    print(json.dumps(doc, indent=1, default=str))
    return 0 if ok else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == 'check':
        raise SystemExit(check(argv[1:]))
    if argv[0] != '--horizon':
        raise SystemExit('usage: horizon_latch.py --horizon K {latch|latch_planted|planted_hold} ARGS...')
    k = int(argv[1])
    lt, lp, ph = patch(k)
    dict(latch=lt, latch_planted=lp, planted_hold=ph)[argv[2]].main(argv[3:])


if __name__ == '__main__':
    main()
