#!/usr/bin/env python3
"""Non-composing controls for edit (c) of the restoration test (registered: weights_20261121/restore_nc_registration.json,
2026-11-21T21:10:56Z, before this code was written). One job per (tag, seed), after that network's restore record exists.

  nc1  write along d0, hold along u (u random unit, orthogonal to d0): W_ih[:, sense] += c_in d0 w0^T, W_hh += c_rec u u^T
  nc2  write along u, hold along d0
  references recomputed in the same pass: trained, c_both and c_rand (restore.py's u). Amendment 1
  (restore_nc_amendment1.json): collect draws initial states from the global torch generator in variant order, so the
  references reproduce the restore record only approximately; |dq| <= 0.01 is reported, comparisons are within this pass.
Coefficients c_in, c_rec: the restore record's. d0: erasure.analyse as restore.py calls it, checked against the record.
Output: DIR/restore_nc/<tag>_s<seed>.json.
Peak memory: as restore.py with 4 variants in the collect pass (about 1.3 GB; the 8-variant pass measured 1.72 GB).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import erasure as er  # noqa: E402
from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import restore as rs  # noqa: E402


def edited2(core, cols, d_write, w0, c_in, d_hold, c_rec):
    """A copy of core with W_ih[:, cols] += c_in d_write w0^T and W_hh += c_rec d_hold d_hold^T."""
    import torch
    e = copy.deepcopy(core)
    with torch.no_grad():
        dt = e.rnn.cell.weight_ih.dtype
        dw, dh = torch.from_numpy(d_write).to(dt), torch.from_numpy(d_hold).to(dt)
        e.rnn.cell.weight_ih[:, cols] += c_in * torch.outer(dw, torch.from_numpy(w0).to(dt))
        e.rnn.cell.weight_hh += c_rec * torch.outer(dh, dh)
    e.eval()
    return e


def orth_unit(rng, d):
    u = rng.standard_normal(len(d))
    u -= (u @ d) * d
    return u / np.linalg.norm(u)


def main(argv=None):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', choices=er.TAGS, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out) / 'restore_nc'
    out.mkdir(parents=True, exist_ok=True)
    fo = out / f'{a.tag}_s{a.seed}.json'
    if fo.exists():
        raise FileExistsError(f'{fo} exists; a result is never overwritten')
    rec = json.loads((Path(a.out) / 'restore' / f'{a.tag}_s{a.seed}.json').read_text())
    args = rec['manifest']['args']
    T, cal_paths, loss_paths = int(args['T']), int(args['cal_paths']), int(args['loss_paths'])
    t0 = time.time()
    train_world, world, latent, orc = sr.world_of('S2', a.tag)
    train_world._tag = a.tag
    lay = bridge.layout(train_world)
    rd = Path(rec['checkpoint_dir'])
    coreT, _ = sp.load_network(rd, 'final')
    core0, _ = sp.load_network(rd, '0')
    cols = er.sense_columns(lay, rec['sense'])
    r0, d0 = er.analyse(core0, train_world, lay, rec['sense'], cal_paths, a.seed, T)
    stored = rec['step0_erasure_row']
    bad = [k for k, v in r0.items() if isinstance(v, float) and stored.get(k) is not None and v != stored[k]]
    if bad:
        raise SystemExit(f'd0 differs from the restore record (keys {bad})')
    d0 = d0.astype(np.float64)
    w0 = core0.rnn.cell.weight_ih.detach().double().numpy()[:, cols].T @ d0
    c_in, c_rec = float(rec['calibration']['c_in']), float(rec['calibration']['c_rec'])
    u = orth_unit(np.random.default_rng([a.seed, er.TAGS.index(a.tag), 0x0C0E]), d0)
    rr = np.random.default_rng([a.seed, er.TAGS.index(a.tag), 0x5E57])              # restore.py's c_rand direction
    ur = rr.standard_normal(len(d0)); ur /= np.linalg.norm(ur)
    variants = {'trained': coreT, 'c_both': rs.edited(coreT, cols, d0, w0, c_in=c_in, c_rec=c_rec),
                'c_rand': rs.edited(coreT, cols, ur, w0, c_in=c_in, c_rec=c_rec),
                'nc1_write_d0_hold_u': edited2(coreT, cols, d0, w0, c_in, u, c_rec),
                'nc2_write_u_hold_d0': edited2(coreT, cols, u, w0, c_in, d0, c_rec)}
    meta = rs.cue_meta(train_world, lay, cal_paths, T)
    res = {nm: dict(along_d0=rs.measure_along(core, train_world, lay, meta, d0, T, a.seed),
                    loss=rs.next_step_loss(core, train_world, lay, loss_paths, T)) for nm, core in variants.items()}
    arr, Hd = sr.collect(train_world, world, latent, 'S2', variants)
    for nm in variants:
        s_ = sr.score_network(arr, Hd[nm], a.seed, sr.K_CLASSES['S2'])
        res[nm]['q'], res[nm]['score_at_scored'] = s_['at_scored']['q'], s_['at_scored']
    del Hd, arr
    repro = {nm: abs(res[nm]['q'] - rec['variants'][nm]['q']) for nm in ('trained', 'c_both', 'c_rand')}
    repro_loss = {nm: abs(res[nm]['loss'] - rec['variants'][nm]['loss']) for nm in ('trained', 'c_both', 'c_rand')}
    doc = dict(tag=a.tag, seed=a.seed, cos_u_d0=float(u @ d0), c_in=c_in, c_rec=c_rec, variants=res,
               reproduction_q_absdiff=repro, reproduction_loss_absdiff=repro_loss,
               reproduced=bool(max(repro.values()) <= 0.01), cos_u_rand_d0=float(ur @ d0), restore_record=str(Path(a.out) / 'restore' / f'{a.tag}_s{a.seed}.json'),
               seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=jr._sha(__file__), manifest=provenance.manifest(vars(a)))
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({nm: dict(q=v['q'], loss=v['loss']) for nm, v in res.items()} | dict(
        repro=repro, peak_rss_mb=doc['peak_rss_mb'], seconds=doc['seconds'])), indent=0), flush=True)


if __name__ == '__main__':
    main()
