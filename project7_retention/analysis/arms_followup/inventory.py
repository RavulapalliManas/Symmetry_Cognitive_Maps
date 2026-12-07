#!/usr/bin/env python3
"""Inventory of the unscored mechanism arms M1, M3, M7, N2, N2b, N2c (ledger section 40, workstream M).

Reads only config.json files and checkpoint names. Every arm attribute comes from the network's own config, never
from a folder name: world (config 'world' and 'spec_hash'), hidden size, backpropagation window (config 'tbptt' and
'path_len'), loss weight (config 'room_weight'), policy (config 'policy'), seed (config 'seed').
The mean reach of an M1 window is the registered table of predictions/M1.json, looked up by (path_len, tbptt).

Step-0 networks are grouped by the tensor hash of ckpt_0.pt, so one step-0 network scores once per distinct
initial weights (init 'seed' and 'j3_comp' give equal initial weights across arms that share seed, hidden and world).

usage: inventory.py --runs-glob '~/symm/results/project7/gpu_mirror_*/runs' --out DIR
Peak memory: one checkpoint at a time (under 0.1 GB). Writes DIR/inventory.json and DIR/inventory.csv; refuses to
overwrite.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

EXPERIMENTS = ('M1', 'M3', 'M7', 'N2', 'N2b', 'N2c')
EXPECTED = {'M1': 90, 'M3': 40, 'M7': 120, 'N2': 60, 'N2b': 15, 'N2c': 30}
# predictions/M1.json 'reach' table, mean steps of gradient reach, keyed by (path_len, tbptt) (tbptt None = full path)
REACH = {(200, 50): 23.9, (200, 100): 48.3, (200, None): 97.0, (400, None): 197.0, (800, None): 397.0,
         (400, 200): 98.3, (800, 200): 98.9}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tensor_hash(p) -> str:
    """Hash of the model tensors of a checkpoint (names sorted, float32 bytes); equal initial weights give equal hashes."""
    import torch
    ck = torch.load(p, map_location='cpu', weights_only=False)
    sd = ck['model']
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def arm_of(exp: str, c: dict) -> str:
    """Arm label built from config values only."""
    tb, pl = c.get('tbptt'), int(c['path_len'])
    if exp == 'M1':
        return f'path{pl}_window{"full" if tb is None else tb}'
    if exp == 'M3':
        return f'aux_w{c["room_weight"]:g}'
    if exp == 'M7':
        return f'h{c["hidden"]}_report_w{c["room_weight"]:g}'
    return f'policy_{c["policy"]}'


def build(runs_glob: str, with_hash: bool = True):
    rows = []
    for exp in EXPERIMENTS:
        for cfgp in sorted(glob.glob(str(Path(runs_glob).expanduser() / exp / '*' / 'seed_*' / 'config.json'))):
            c = json.loads(Path(cfgp).read_text())
            d = Path(cfgp).parent
            key = (int(c['path_len']), c.get('tbptt'))
            if exp == 'M1' and key not in REACH:
                raise SystemExit(f'{cfgp}: window {key} is not in the registered reach table')
            ck0, ckf = d / 'ckpt_0.pt', d / f'ckpt_{int(c["n_steps"])}.pt'
            if not ck0.exists() or not ckf.exists():
                raise SystemExit(f'{d}: missing ckpt_0 or ckpt_{c["n_steps"]}')
            rows.append(dict(
                experiment=exp, arm=arm_of(exp, c), world=c['world'], spec_hash=c['spec_hash'], seed=int(c['seed']),
                hidden=int(c['hidden']), path_len=int(c['path_len']), tbptt=c.get('tbptt'),
                mean_reach=REACH.get(key) if exp == 'M1' else None, loss_weight=float(c['room_weight']),
                has_report_head=bool(c.get('report')), policy=c['policy'], n_steps=int(c['n_steps']),
                batch_size=int(c['batch_size']), anchors=int(c['anchors']), init=c['init'], config_hash=c['config_hash'],
                run_dir=str(d), ckpt_final=str(ckf), ckpt_0=str(ck0),
                ckpt_final_sha256=sha256_file(ckf) if with_hash else None,
                ckpt_0_tensor_sha256=tensor_hash(ck0) if with_hash else None))
    return rows


def counts(rows):
    out = {}
    for e in EXPERIMENTS:
        out[e] = sum(r['experiment'] == e for r in rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs-glob', default='~/symm/results/project7/gpu_mirror_*/runs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fj, fc = out / 'inventory.json', out / 'inventory.csv'
    for f in (fj, fc):
        if f.exists():
            raise FileExistsError(f)
    rows = build(a.runs_glob)
    cnt = counts(rows)
    if cnt != EXPECTED:
        raise SystemExit(f'counted {cnt}, expected {EXPECTED}')
    groups = {}
    for r in rows:
        groups.setdefault(r['ckpt_0_tensor_sha256'], []).append(f'{r["experiment"]}:{r["config_hash"]}:s{r["seed"]}')
    with open(fj, 'x') as f:
        json.dump(dict(counts=cnt, n_networks=len(rows), n_distinct_step0=len(groups), rows=rows,
                       step0_groups=groups, script_sha256=sha256_file(__file__)), f, indent=1)
    with open(fc, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(counts=cnt, n_networks=len(rows), n_distinct_step0=len(groups))))


if __name__ == '__main__':
    main()
