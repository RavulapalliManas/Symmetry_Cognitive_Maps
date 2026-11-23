#!/usr/bin/env python3
"""Stage the cohort A networks of figure 3 (seeds 25-29; predictions/cohortA_fig3.json) for retention_l4.py drive:
one folder of links <config_hash>/seed_<s> -> the run folder, chosen by the content of each run's config.json, so
the command does not depend on which instance or mirror folder a network landed in.

Selection, over <mirror-root>/gpu_mirror_*/runs/**/seed_*/config.json at any depth (the originals sit in
runs/<experiment>/<config_hash>/, cohort A in runs/cohortA/<experiment>/<config_hash>/; trainer, 21 November 2026):
  seed by --seeds: 'cohortA' (default) takes 26-30 for the contrast family (contrast_corrected_*: seed 25 would
  duplicate the A7 pilot's c0, c5, c144 networks) and 25-29 for every other world; a range (20-24: the originals)
  applies to every world; n_steps 320,000; source 'online'; room_weight (report weight) 0; spec_hash one of the set's worlds;
  at least one ckpt_*.pt; not under runs/L4_pilot (the A7 pilot networks also carry seed 25).
Sets: fig3_L4   every world of predictions/L4.json
      fig3_L4x  the six worlds of predictions/L4x.json and L4's l4_cue_lag_refractory_L8, _L16, _L32 with their
                value-zero controls (section 10 of the analysis, L4x_amendment1)
Two runs of the same world and seed stop the script (no silent choice). A run's world is its own config 'world'
name when that is a tag of the set, else the tag of its spec hash (arena_s4_hd_harmonic1 and l4_arena_s4_hd_staged
share a spec hash; both are structural arena worlds).
Writes <out>/<config_hash>/seed_<s> links and <out>/manifest.json (each run: tag, seed, source path, config sha256,
checkpoints) and prints the (world, seed) pairs that are missing.

    python project7_retention/analysis/cohort_stage.py --set fig3_L4 --mirror-root ~/symm/results/project7 --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SEEDS = (25, 26, 27, 28, 29)
CONTRAST_SEEDS = (26, 27, 28, 29, 30)


def seeds_for(tag, rule):
    """Seeds of a world. rule 'cohortA': the contrast family (contrast_corrected_*) takes 26-30, because seed 25 would
    duplicate the A7 pilot's c0, c5 and c144 networks (identical configs, result already seen; parent, 21 November
    2026); every other world takes 25-29. Otherwise rule is a tuple of seeds for every world (20-24: originals)."""
    if rule == 'cohortA':
        return CONTRAST_SEEDS if tag.startswith('contrast_corrected') else SEEDS
    return tuple(rule)
N_STEPS = 320_000
PRED = Path(__file__).resolve().parents[1] / 'predictions'


def world_hashes(which):
    """{spec_hash: tag} of a set."""
    from project7_retention.training import bridge
    l4 = json.loads((PRED / 'L4.json').read_text())['entries']
    h4 = {e['document'].get('spec_hash') or bridge.world_from_entry(e['document']).spec_hash(): t for t, e in l4.items()}
    if which == 'fig3_L4':
        return h4
    if which == 'fig3_L4x':
        lx = json.loads((PRED / 'L4x.json').read_text())['entries']
        out = {e['document']['spec_hash']: t for t, e in lx.items()}
        keep = {f'l4_{k}_L{x}' for k in ('cue_lag_refractory', 'value_zero') for x in (8, 16, 32)}
        out |= {h: t for h, t in h4.items() if t in keep}
        return out
    raise ValueError(which)


def select(mirror_root, hashes, seeds='cohortA'):
    """[(tag, seed, run_dir, config)] of the runs that pass the selection; raises on a duplicate (tag, seed). The tag
    is the run's own world name when that is a tag of the set (arena_s4_hd_harmonic1 and l4_arena_s4_hd_staged
    share one spec hash), else the tag of its spec hash."""
    found = {}
    # every registered tag of L4 and L4x (the hash map keeps one tag per hash, so it cannot name both of a pair)
    tags = set(json.loads((PRED / 'L4.json').read_text())['entries']) | set(json.loads((PRED / 'L4x.json').read_text())['entries'])
    for cfg in sorted(Path(mirror_root).glob('gpu_mirror_*/runs/**/seed_*/config.json')):
        if '/L4_pilot/' in str(cfg):
            continue
        c = json.loads(cfg.read_text())
        if (c.get('n_steps') != N_STEPS or c.get('source') != 'online'
                or float(c.get('room_weight', 0) or 0) != 0.0 or c.get('spec_hash') not in hashes
                or not list(cfg.parent.glob('ckpt_*.pt'))):
            continue
        key = (c['world'] if c.get('world') in tags else hashes[c['spec_hash']], int(c['seed']))
        if key[1] not in seeds_for(key[0], seeds):
            continue
        if key in found:
            raise SystemExit(f'two runs for {key}: {found[key][2]} and {cfg.parent}')
        found[key] = (key[0], key[1], cfg.parent, c)
    return [found[k] for k in sorted(found)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=('fig3_L4', 'fig3_L4x'))
    ap.add_argument('--mirror-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='cohortA',
                    help="'cohortA' (contrast family 26-30, the rest 25-29) or a range for every world, e.g. 20-24")
    a = ap.parse_args(argv)
    if a.seeds == 'cohortA':
        seeds = 'cohortA'
    else:
        lo, hi = (int(x) for x in a.seeds.split('-'))
        seeds = tuple(range(lo, hi + 1))
    out = Path(a.out).expanduser()
    if out.exists():
        raise FileExistsError(out)
    hashes = world_hashes(a.set)
    runs = select(Path(a.mirror_root).expanduser(), hashes, seeds)
    out.mkdir(parents=True)
    man = []
    for tag, seed, run, c in runs:
        link = out / c['config_hash'] / f'seed_{seed:02d}'
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(run.resolve(), target_is_directory=True)
        man.append(dict(tag=tag, seed=seed, source=str(run), config_hash=c['config_hash'],
                        config_sha256=hashlib.sha256((run / 'config.json').read_bytes()).hexdigest(),
                        checkpoints=sorted(p.name for p in run.glob('ckpt_*.pt'))))
    have = {(m['tag'], m['seed']) for m in man}
    missing = sorted((t, s) for t in sorted(set(hashes.values())) for s in seeds_for(t, seeds) if (t, s) not in have)
    (out / 'manifest.json').write_text(json.dumps(dict(set=a.set, seeds=seeds, runs=man, missing=missing), indent=1))
    print(f'{len(man)} runs staged in {out}; {len(missing)} (world, seed) pairs missing')
    for t, s in missing:
        print('missing', t, s)


if __name__ == '__main__':
    main()
