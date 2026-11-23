#!/usr/bin/env python3
"""Does training pull the network's code toward a code driven by the current input? Descriptive, per checkpoint
(decision of 21 Nov 2026, after the competitor comparison: the networks' between-room r rose from about 0.58 to
0.98, the input's own r is 0.98 to 1.00).

Per network and checkpoint, on held-out paths (rc.run_paths, key (HELDOUT_STREAM,), N_PATHS x 200 steps):
  H        hidden states (rc.hidden_many, torch seed 0), aligned with states st[:, :Tl] as carpenter_twin aligns them
  phi      the current input at the same step: the 147 view values and the heading block (run.heldout)
  H_in     the linear readout of the current input: ridge regression of H on [phi, 1], fitted on the even paths and
           applied to the odd paths, and the reverse (cross-fitted); RIDGE x the mean diagonal of phi^T phi
  measures r_H, r_in, r_res: between-room r (carpenter_twin.population_value, place=False, median_r_active) of H,
           H_in and H - H_in; cka_H_phi = linear CKA(H, phi), cka_H_in = linear CKA(H, H_in) (rc.linear_cka);
           r2_in = 1 - sum (H - H_in)^2 / sum (H - mean H)^2 over all units (cross-fitted)
The input-only r of each world is the `input_phi` row of sr/static_<world>.jsonl (computed on 400 paths).

Known answers (tests): a population that is a linear function of phi gives cka_H_in and r2_in near 1 and r_in = r_H;
a population independent of phi gives r2_in near 0.

Peak memory per job (stated before launch), N_PATHS = 200: H 200 x 195 x 500 x 4 B = 78 MB, H_in and the residual
78 MB each, phi 200 x 201 x 151 x 8 B = 49 MB, the measures' copies (under 0.3 GB), torch and one network about 0.8 GB
(carpenter_twin measured 1.28 GB with 400 paths). Under 1.5 GB. 4 threads, nice 19. One output file per job.

    python -m project7_retention.analysis.competitors.input_drive --world M6_junction --out DIR
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from project7_retention.analysis import carpenter_twin as ct, twins  # noqa: E402
from project7_retention.analysis.competitors import run  # noqa: E402

N_PATHS = 200
RIDGE = 1e-3


def input_readout(H: np.ndarray, phi: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Cross-fitted ridge readout of H (n, T, U) from [phi, 1] (n, T, D): fit on even paths, predict odd, and the
    reverse."""
    n, T, U = H.shape
    X = np.concatenate([phi, np.ones(phi.shape[:2] + (1,))], -1).astype(np.float64)
    out = np.empty_like(H)
    even = np.arange(n) % 2 == 0
    for fit, app in ((even, ~even), (~even, even)):
        A = X[fit].reshape(-1, X.shape[-1])
        G = A.T @ A
        lam = ridge * np.mean(np.diag(G))
        B = np.linalg.solve(G + lam * np.eye(len(G)), A.T @ H[fit].reshape(-1, U).astype(np.float64))
        out[app] = (X[app].reshape(-1, X.shape[-1]) @ B).reshape(int(app.sum()), T, U)
    return out


def between_r(world, st, H, bins):
    n, T, U = H.shape
    v = ct.population_value(H.reshape(-1, U), st[:, :T].ravel(), world, bins, place=False)
    return v['median_r_active'], v['repetition_floored'], v['n_active']


def drive_measures(world, st, H, phi, bins) -> dict:
    from project7_retention.analysis.audit import repchange as rc
    T = H.shape[1]
    ph = phi[:, :T]
    Hin = input_readout(H, ph)
    res = H - Hin
    U = H.shape[-1]
    X, P, Xin = H.reshape(-1, U), ph.reshape(-1, ph.shape[-1]), Hin.reshape(-1, U)
    out = dict(cka_H_phi=rc.linear_cka(X, P), cka_H_in=rc.linear_cka(X, Xin),
               r2_in=float(1 - ((X - Xin) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()))
    for name, A in (('H', H), ('in', Hin), ('res', res)):
        r, rep, na = between_r(world, st, A, bins)
        out.update({f'r_{name}': r, f'rep_{name}': rep, f'n_active_{name}': na})
    return out


def main(argv=None):
    from project7_retention.analysis.audit import repchange as rc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', choices=('rooms_translation', 'M6_junction', 'M6_none'), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    exp, rel, seeds, bins_lat, *_ = run.WORLDS[a.world]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'input_drive_{a.world}.jsonl'
    done = {(r['seed'], str(r['step'])) for r in map(json.loads, open(f))} if f.exists() else set()
    world, cfg = run.world_of(a.world)
    bins = twins.aligned_bins(world, bins_lat)
    st, ac = rc.run_paths(world, 'random_walk', run.N_PATHS, run.T)
    st, ac = st[:N_PATHS], ac[:N_PATHS]
    _, _, phi = run.heldout(world)
    phi = phi[:N_PATHS]
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for seed in seeds:
        d = run.seed_dir(a.world, seed)
        for step in run.checkpoint_steps(a.world, seed):
            if (seed, str(step)) in done:
                continue
            t0 = time.time()
            core, _, cfg_s = rc.load_core(d, step)
            if cfg_s.get('spec_hash', world.spec_hash()) != world.spec_hash():
                raise SystemExit('world spec_hash differs from the network config')
            H = rc.hidden_many([core], world, st, ac, 0)[0]
            row = dict(world=a.world, seed=seed, step=step, run=str(d), n_paths=N_PATHS, T=run.T, ridge=RIDGE,
                       script_sha256=sha, **drive_measures(world, st, H, phi, bins),
                       seconds=round(time.time() - t0, 1))
            del H, core
            run._write(f, row)
    (out / f'DONE_input_drive_{a.world}').write_text('done\n')


if __name__ == '__main__':
    main()
