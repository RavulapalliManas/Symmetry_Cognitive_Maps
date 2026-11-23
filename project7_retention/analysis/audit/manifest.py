#!/usr/bin/env python3
"""Task 1 of the cross-figure audit: one manifest row per network of the main figures 1, 2, 4, 5 and 6
(original seeds; cohort A excluded), checked against the registered design.

Per network: figure, experiment, world, seed, config hash, spec-hash match with the registered world document,
n_steps, checkpoint steps on disk, completion evidence and whether the figure's existing scorer wrote an output
for the final checkpoint and for step 0. Per (experiment, world): registered seeds against found seeds, with
missing, extra and duplicate (same world and seed in two run folders) networks listed.

registered_seed: the network's seed is one of its world's registered seeds (prediction file entries); original-seed
analyses keep only these rows (21 November 2026: cohort-A seeds 25-29 of Y3b2 sit in the original layout).

Exit codes: the mirrors hold no per-job exit status. Completion evidence is (a) ckpt_final.pt present, (b) the
step stored in ckpt_final.pt equals config n_steps, (c) the last training_log step equals n_steps, (d) a DONE
marker in the experiment folder. A network passes only when (a), (b) and (c) hold.

Peak memory: one checkpoint at a time (3.2 MB) plus one world object (largest registered world, under 0.3 GB);
measured peak is written to the summary. Run with 4 BLAS threads and nice 19.

CLI: manifest.py --root ~/symm/results/project7 --repo ~/symm/repo --out DIR
writes DIR/manifest.csv (one row per network), DIR/manifest_counts.csv (one row per experiment and world),
DIR/manifest_summary.json. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import resource
from pathlib import Path

FIGURES = {
    'fig1': ['Y1', 'Y2'],
    'fig2': ['M5', 'M6'],
    'fig4': ['Y3', 'Y3b2', 'S2'],
    'fig5': ['G3', 'G1', 'G4'],
    'fig6': ['A1', 'A2', 'A3', 'A4'],
}
# M5's translated-room networks (L_causal_rooms.json "networks"); the same 8 carry L3's clock.
M5_ROOT = '~/symm/scratch/p7_side_inputs/runs_l40s/j3_comp/compartment/translation'
M5_SEEDS = list(range(20, 28))


def registered(pred_dir: Path, exp: str) -> dict:
    """world -> registered seeds, from the prediction file's entries."""
    if exp == 'M5':
        return {'rooms_translation': M5_SEEDS}
    d = json.load(open(pred_dir / f'{exp}.json'))
    return {w: list(e['training']['seeds']) for w, e in d.get('entries', {}).items()}


def ckpt_steps(run: Path) -> list:
    out = []
    for f in os.listdir(run):
        if f.startswith('ckpt_') and f.endswith('.pt'):
            s = f[5:-3]
            out.append(s if s == 'final' else int(s))
    return sorted(out, key=lambda s: (isinstance(s, str), s if isinstance(s, int) else 0))


def find_networks(root: Path, exp: str) -> list:
    """Run folders (holding config.json) of experiment exp in every gpu mirror, any depth, cohort A excluded."""
    if exp == 'M5':
        base = Path(os.path.expanduser(M5_ROOT))
        return [base / f'seed_{s}' for s in M5_SEEDS if (base / f'seed_{s}').is_dir()]
    out = []
    for d in sorted(glob.glob(str(root / 'gpu_mirror_*' / 'runs' / exp))):
        for c in Path(d).rglob('config.json'):
            if '/cohortA/' not in str(c):
                out.append(c.parent)
    return sorted(out)


def scored_sets(root: Path) -> dict:
    """exp -> {'final': set of (world, seed), '0': set of (world, seed)} written by each figure's existing scorer."""
    S = {}

    def add(exp, step, world, seed):
        S.setdefault(exp, {'final': set(), '0': set()})[step].add((world, int(seed)))

    for step, fn in (('final', 'Y1_final.jsonl'), ('0', 'Y1_0.jsonl')):
        p = root / 'part1_20261120' / 'networks' / fn
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                add('Y1', step, r['tag'], r['seed'])
    for step, fn in (('final', 'Y2_final.jsonl'), ('0', 'Y2_0.jsonl')):
        p = root / 'part1_20261120' / 'networks_y2' / fn
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                add('Y2', step, r['tag'], r['seed'])
    p = root / 'causal_rooms_20261120' / 'causal_per_network.csv'
    if p.exists():
        for r in csv.DictReader(open(p)):
            add('M5', 'final', 'rooms_translation', r['seed'].lstrip('s'))
    for f in glob.glob(str(root / 'senses_fig4_20261120' / 'scores' / '*.json')):
        d = json.load(open(f))
        step = '0' if d.get('untrained') else 'final'
        for s in d.get('seeds', {}):
            add(d['exp'], step, d['tag'], s)
    for f in glob.glob(str(root / 'fig5_original_20261121b' / 'parts' / '*.json')):
        exp, world, seed, _ = Path(f).stem.split('__')
        add(exp, 'final', world, seed.replace('seed', ''))
    for sub in ('networks_trained', 'networks_A3'):
        for f in glob.glob(str(root / 'fig6_20261120' / sub / '*.json')):
            stem = Path(f).stem
            exp, rest = stem.split('_', 1)
            world_seed, step = rest.rsplit('_', 1)
            world, seed = world_seed.rsplit('_seed', 1)
            add(exp, step, world, seed)
    return S


def network_row(fig, exp, run: Path, worlds_doc: dict, spec_cache: dict) -> dict:
    import torch
    from project7_retention.training import bridge
    cfg_path = run / 'config.json'
    if cfg_path.exists():
        cfg = json.load(open(cfg_path))
        world, seed, n_steps = cfg['world'], int(cfg['seed']), int(cfg['n_steps'])
        chash, shash = cfg.get('config_hash', ''), cfg.get('spec_hash', '')
    else:                                       # M5 networks: training_log meta only
        meta = json.load(open(run / 'training_log.json'))['meta']
        world, seed, n_steps = 'rooms_translation', int(meta['seed']), int(meta['n_steps'])
        chash, shash = 'j3_comp/compartment/translation', ''
    steps = ckpt_steps(run)
    final_name = 'ckpt_final.pt' if 'final' in steps else (f'ckpt_{n_steps}.pt' if n_steps in steps else None)
    final_step = None
    if final_name:
        final_step = torch.load(run / final_name, map_location='cpu', weights_only=False).get('step', -1)
        # some trainers store the string 'final'; the step is then taken from ckpt_<n_steps>.pt being present
        final_step = int(final_step) if str(final_step).lstrip('-').isdigit() else (n_steps if n_steps in steps else str(final_step))
    log = json.load(open(run / 'training_log.json')) if (run / 'training_log.json').exists() else {}
    last_log = int(log['steps'][-1]) if log.get('steps') else None
    spec_match = ''
    if world in worlds_doc and shash:
        if world not in spec_cache:
            spec_cache[world] = bridge.world_from_entry(worlds_doc[world]['document']).spec_hash()
        spec_match = spec_cache[world] == shash
    exp_dir = next((p for p in run.parents if p.name == exp), None)
    done_marker = bool(exp_dir and (exp_dir / 'DONE').exists())
    complete = bool(final_name) and final_step == n_steps and last_log == n_steps
    return dict(figure=fig, experiment=exp, world=world, seed=seed, config_hash=chash, spec_match=spec_match,
                n_steps=n_steps, final_ckpt=final_name or '', final_step=final_step, last_log_step=last_log,
                done_marker=done_marker, complete=complete, has_ckpt0=0 in steps, n_ckpts=len(steps),
                ckpt_steps=' '.join(str(s) for s in steps), run=str(run))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    targets = [a.out / n for n in ('manifest.csv', 'manifest_counts.csv', 'manifest_summary.json')]
    if any(t.exists() for t in targets):
        raise FileExistsError(f'refusing to overwrite {[str(t) for t in targets if t.exists()]}')
    pred = a.repo / 'project7_retention' / 'predictions'
    scored = scored_sets(a.root)
    rows, counts = [], []
    for fig, exps in FIGURES.items():
        for exp in exps:
            reg = registered(pred, exp)
            docs = json.load(open(pred / f'{exp}.json')).get('entries', {}) if exp != 'M5' else {}
            spec_cache = {}
            found = [network_row(fig, exp, r, docs, spec_cache) for r in find_networks(a.root, exp)]
            sc = scored.get(exp, {'final': set(), '0': set()})
            for r in found:
                # registered seeds only for original-seed analyses: Y3b2 holds cohort-A seeds 25-29 in the original
                # layout (gpu_mirror_61781421/runs/Y3b2/Y3b/); every original-seed analysis filters on this column
                r['registered_seed'] = r['seed'] in reg.get(r['world'], [])
                r['scored_final'] = (r['world'], r['seed']) in sc['final']
                r['scored_step0'] = (r['world'], r['seed']) in sc['0']
            rows += found
            for world in sorted(set(reg) | {r['world'] for r in found}):
                seeds_reg = sorted(reg.get(world, []))
                fw = [r for r in found if r['world'] == world]
                seeds_found = sorted(r['seed'] for r in fw)
                dup = sorted({s for s in seeds_found if seeds_found.count(s) > 1})
                counts.append(dict(
                    figure=fig, experiment=exp, world=world, n_registered=len(seeds_reg), n_found=len(fw),
                    n_complete=sum(r['complete'] for r in fw), n_spec_mismatch=sum(r['spec_match'] is False for r in fw),
                    n_with_ckpt0=sum(r['has_ckpt0'] for r in fw),
                    n_scored_final=len({r['seed'] for r in fw if r['scored_final']}),
                    n_scored_step0=len({r['seed'] for r in fw if r['scored_step0']}),
                    missing=' '.join(map(str, sorted(set(seeds_reg) - set(seeds_found)))),
                    extra=' '.join(map(str, sorted(set(seeds_found) - set(seeds_reg)))),
                    duplicate=' '.join(map(str, dup)),
                    ckpt_counts=' '.join(sorted({str(r['n_ckpts']) for r in fw}))))
    with open(targets[0], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(targets[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    summ = dict(n_networks=len(rows), n_conditions=len(counts),
                peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
    json.dump(summ, open(targets[2], 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
