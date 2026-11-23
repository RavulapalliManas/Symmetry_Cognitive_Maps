#!/usr/bin/env python3
"""Gain-aware scorer for the Y3 loss arm E (Y3_loss_arms_amendment1, amendment 4 bridge r2, amendment 5 check (c)).
senses_retention.py (the code of record) is not edited. This module:
  1. installs the V3y r2 bridge (sha256 BRIDGE_SHA, checked) as project7_retention.training.bridge before anything
     imports the repository bridge; the two bridges differ only in the column gain, and every module the bridge
     imports is byte-identical in the two trees (checked 21 November 2026);
  2. builds collect_gain from the source of senses_retention.collect with one expression changed: the input-oracle
     consistency check compares the encoded column with (o + col.offset) * col.gain instead of (o + col.offset)
     (tests: the only difference); under the r2 bridge, layout(world) takes the gain from the world document
     (world_from_entry keeps document.params.column_gain on the world), so training and scoring encode alike;
  3. before scoring, runs the registered checks on every arm E network config (and on the world for untrained
     baselines): (a) layout.obs[].gain equals the registered gain within 1e-6; (b) the rebuilt layout equals the
     recorded layout exactly; (c) on 2,000 random-walk paths x 200 steps, stream 0x1A55, the variance of the gained
     wall column over the ungained variance equals float32(g)^2 to relative 1e-9 (the float64 figure is reported
     beside it); a failed check stops the run;
  4. scores through senses_retention.main with senses_retention.collect replaced by collect_gain (output format,
     decoder, scored steps and count rules unchanged).
Peak memory: the checks encode 400,000 steps x 150 columns in float64, two copies (about 1 GB), released before
scoring; scoring as senses_retention.py (measured 1.6-1.8 GB at 1,000 paths and 5 networks).

CLI: senses_retention_gain.py check --predictions FILE --tag TAG [--config FILE] --out FILE.json
     senses_retention_gain.py score <senses_retention.py score arguments>   (checks first, then scores)
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

BRIDGE_PATH = Path(os.environ.get('V3Y_BRIDGE', '~/symm/scratch/trees/V3y/project7_retention/training/bridge.py')).expanduser()
BRIDGE_SHA = '34f8dda5e92d86b4fb8be76d26fc3b4f5b793865e3da0501b81798cd57567663'
GAINS = {'n1_r1': 0.346585, 'n1_r2': 0.309157, 'n2_r1': 0.280417, 'n2_r2': 0.251851}
LOSS_NORM_PATHS, LOSS_NORM_STREAM = 2000, 0x1A55   # the check paths of amendments 1 and 5 (V3y train.py constants;
                                                  # the repository train.py does not define them)
CHECK_OLD = '(o + col.offset)).max() > 1e-5'
CHECK_NEW = '(o + col.offset) * col.gain).max() > 1e-5'


def install_bridge():
    """The V3y r2 bridge as project7_retention.training.bridge (hash checked); idempotent."""
    mod = sys.modules.get('project7_retention.training.bridge')
    if mod is not None and getattr(mod, '__file__', None) == str(BRIDGE_PATH):
        return mod
    if mod is not None:
        raise SystemExit('the repository bridge was imported before the V3y bridge could be installed')
    if hashlib.sha256(BRIDGE_PATH.read_bytes()).hexdigest() != BRIDGE_SHA:
        raise SystemExit(f'{BRIDGE_PATH}: sha256 differs from the registered r2 bridge {BRIDGE_SHA[:12]}')
    import project7_retention.training as tr
    spec = importlib.util.spec_from_file_location('project7_retention.training.bridge', BRIDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['project7_retention.training.bridge'] = mod
    spec.loader.exec_module(mod)
    tr.bridge = mod
    return mod


bridge = install_bridge()
from project7_retention.analysis import senses_retention as sr  # noqa: E402  (after the bridge swap)


def make_collect_gain():
    src = inspect.getsource(sr.collect)
    if src.count(CHECK_OLD) != 1:
        raise SystemExit('senses_retention.collect: the input check expression was not found exactly once')
    src = src.replace(CHECK_OLD, CHECK_NEW).replace('def collect(', 'def collect_gain(', 1)
    ns = {}
    exec(compile(src, f'<collect_gain from {sr.__file__}>', 'exec'), sr.__dict__, ns)
    return ns['collect_gain'], src


collect_gain, COLLECT_GAIN_SOURCE = make_collect_gain()


def level_of(tag: str) -> str:
    return tag.split('_', 2)[2]


def check(world, tag: str, config: dict | None = None) -> dict:
    """Checks (a), (b), (c) of the amendments for one arm E world (and one network config when given)."""
    g = GAINS[level_of(tag)]
    lay = bridge.layout(world)
    gw = {c.name: c.gain for c in lay.obs if c.gain != 1.0}
    out = dict(tag=tag, registered_gain=g, world_gains=gw, bridge_sha256=BRIDGE_SHA)
    a = gw == {'wall': gw.get('wall')} and abs(gw.get('wall', 0) - g) <= 1e-6
    if config is not None:
        cg = {c['name']: c['gain'] for c in config['layout']['obs'] if 'gain' in c}
        a = a and set(cg) == {'wall'} and abs(cg['wall'] - g) <= 1e-6
        out['config_gains'] = cg
        out['b_layout_equals_recorded'] = lay.describe() == config['layout']
        out['spec_hash_equal'] = world.spec_hash() == config['spec_hash']
    out['a_gain'] = bool(a)
    st, ac = bridge.paths(world, LOSS_NORM_PATHS, 200, (LOSS_NORM_STREAM,))
    lay0 = bridge.layout(world, gains={})               # r2: an explicit empty dict gives the ungained encoding
    if any(c.gain != 1.0 for c in lay0.obs):
        raise SystemExit('layout(world, gains={}) still carries a gain')

    def wall(l):
        e = bridge.encode(world, l, st, ac, LOSS_NORM_STREAM)
        j = 0
        for c in l.obs:
            if c.kind == 'u8':
                continue
            if c.name == 'wall':
                return e['extra'][..., j:j + c.width].reshape(-1, c.width)
            j += c.width
        raise SystemExit('no wall column')
    x1, x0 = wall(lay), wall(lay0)
    v1, v0 = x1.astype(np.float64).var(0), x0.astype(np.float64).var(0)
    g32 = float(np.float32(g))
    out.update(wall_var_gained=v1.tolist(), wall_var_ungained=v0.tolist(),
               rel_err_float64_g2=float((np.abs(v1 - g ** 2 * v0) / (g ** 2 * v0)).max()),
               rel_err_float32_g2=float((np.abs(v1 - g32 ** 2 * v0) / (g32 ** 2 * v0)).max()),
               elementwise_equal_float32=bool(np.array_equal(x1, (x0.astype(np.float64) * g).astype(np.float32))))
    out['c_variance'] = out['rel_err_float32_g2'] < 1e-9
    out['PASS'] = bool(out['a_gain'] and out['c_variance'] and out.get('b_layout_equals_recorded', True)
                       and out.get('spec_hash_equal', True))
    del x1, x0
    return out


def checks_for_score(argv) -> list:
    import argparse
    import glob
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--exp')
    ap.add_argument('--tag')
    ap.add_argument('--predictions')
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--init-seeds', nargs='*', type=int, default=None)
    k, _ = ap.parse_known_args(argv)
    tw, _, _, _ = sr.world_of(k.exp, k.tag, k.predictions)
    res = []
    if k.init_seeds:
        res.append(check(tw, k.tag))
    for root in k.runs:
        for cfg in glob.glob(str(Path(root).expanduser() / '**' / 'config.json'), recursive=True):
            c = json.load(open(cfg))
            if c.get('spec_hash') == tw.spec_hash():
                r = check(tw, k.tag, c)
                r['config'] = cfg
                res.append(r)
    if not res:
        raise SystemExit('no arm E network or world to check')
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'check':
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('stage')
        ap.add_argument('--predictions', required=True)
        ap.add_argument('--tag', required=True)
        ap.add_argument('--config')
        ap.add_argument('--out', required=True)
        a = ap.parse_args(argv)
        if Path(a.out).exists():
            raise FileExistsError(a.out)
        tw, _, _, _ = sr.world_of('Y3', a.tag, a.predictions)
        r = check(tw, a.tag, json.load(open(a.config)) if a.config else None)
        Path(a.out).write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if not k.startswith('wall_var')}))
        return
    if argv and argv[0] == 'score':
        res = checks_for_score(argv[1:])
        bad = [r for r in res if not r['PASS']]
        if bad:
            raise SystemExit(f'arm E check failed on {len(bad)} of {len(res)}: {json.dumps(bad)[:2000]}')
        print(f'arm E checks passed on {len(res)}')
        sr.collect = collect_gain
        return sr.main(argv)
    raise SystemExit('usage: senses_retention_gain.py check ... | score ...')


if __name__ == '__main__':
    main()
