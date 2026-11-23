#!/usr/bin/env python3
"""Is the A2 networks' compartment code rate remapping? (parent task, ledger 22 Nov 2026 08:20 UTC, test 6;
registration predictions/T_rate_remap_A2.json, written before any network was measured with this code).

Rate remapping (Leutgeb et al. 2005, Science 309:619-623; CITATION_PROVENANCE.md rows 59-60): the location of firing
stays and the rate changes with the context. Per unit, on the four identical A2 compartments:

  rates     hidden states shifted to be non-negative per unit (H - min over the held-out samples; carpenter_twin's
            place_units convention), so a rate ratio is defined
  maps      heading-balanced rate per aligned bin and compartment (unit_battery.balanced on cell index k * B + b; bins
            from twins.aligned_bins(world, 'compartment'): bin b of compartment k is the same local cell)
  FC        field correlation: mean over the 6 compartment pairs of the Pearson r of the unit's two maps over the bins
            visited in both (twins.pearson_rows: 0 for a constant map)
  RD        normalised rate difference: mean over the pairs of |m_i - m_j| / (m_i + m_j), m_k the mean of the unit's map
            in compartment k over the bins visited in all four compartments
  weight    the unit's share of the decoder's signal: the decoder of the A2 result (repchange.decode, nearest class
            mean on z-scored units among the compartments of one look-alike class) reads the residual class means;
            weight = mean square of the z-scored residual class means (repchange.residual_means over the kept classes)
  decoder units  the top DECODER_FRAC (10%) of units by weight

Selection and measurement are separated: weights from the even held-out paths, FC and RD from the odd paths.
Nulls (odd paths): FC against a unit shuffle (unit a in compartment i against unit a + 1 in compartment j, every pair);
RD against a visit shuffle (a visit is a maximal run of steps inside one compartment; the compartment labels of the
visits are permuted N_SHUF times, the maps rebuilt, and the median RD of the decoder units recomputed), which keeps
location, heading, time in the visit and the within-visit autocorrelation and removes any compartment-specific rate.

Peak memory (stated before launch): hidden states 400 x 195 x 500 x 4 B = 156 MB, the shifted copy 156 MB, per-visit
label arrays and the (K x B x 4, 500) sums (under 10 MB), torch and one network about 0.8 GB. Under 1.5 GB.
4 threads, nice 19.

    python -m project7_retention.analysis.rate_remap planted
    python -m project7_retention.analysis.rate_remap measure --out DIR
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

from project7_retention.analysis import twins  # noqa: E402
from project7_retention.analysis.unit_battery import balanced  # noqa: E402

DECODER_FRAC = 0.10
N_SHUF = 200
FC_HIGH = 0.5
SEEDS = (0, 1, 2, 3, 4)
RUN = 'gpu_mirror_61665759/runs/A2/b9967b68fe8f3732'
REPO = Path(__file__).resolve().parents[2]


# ================================================================ measures on one population
def labels(world, states):
    """Per flat state: compartment k (-1 outside), aligned bin b (-1 outside), heading."""
    bins = twins.aligned_bins(world, 'compartment')
    K, B = bins.shape
    cell = np.asarray(world.latents['position'].label)[states]
    lut_k = np.full(world.latents['position'].K, -1)
    lut_b = np.full(world.latents['position'].K, -1)
    for k in range(K):
        lut_k[bins[k]] = k
        lut_b[bins[k]] = np.arange(B)
    return lut_k[cell], lut_b[cell], world.pose[states, 2], K, B


def maps_of(H, k, b, hd, K, B):
    """(U, K, B) heading-balanced maps of the samples with k >= 0."""
    m = k >= 0
    place, _, _ = balanced(H[m], k[m] * B + b[m], hd[m], K * B)
    return place.reshape(K, B, -1).transpose(2, 0, 1)


def fc_rd(maps):
    """Per unit FC and RD (module docstring), and the unit-shuffle FC."""
    U, K, B = maps.shape
    allv = np.isfinite(maps).all((0, 1))                       # bins visited in every compartment
    m = np.where(np.isfinite(maps), maps, np.nan)
    mean = np.nanmean(m[:, :, allv], 2)                        # (U, K)
    perm = np.roll(np.arange(U), 1)
    fc, fcs, rd = np.zeros(U), np.zeros(U), np.zeros(U)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    for i, j in pairs:
        ok = np.isfinite(maps[:, i]).all(0) & np.isfinite(maps[:, j]).all(0)
        fc += twins.pearson_rows(maps[:, i, ok], maps[:, j, ok])
        fcs += twins.pearson_rows(maps[:, i, ok], maps[perm, j][:, ok])
        s = mean[:, i] + mean[:, j]
        rd += np.where(s > 0, np.abs(mean[:, i] - mean[:, j]) / np.where(s > 0, s, 1), 0.0)
    n = len(pairs)
    return fc / n, fcs / n, rd / n


def decoder_weight(H, world, states, path):
    """Per unit mean square of the z-scored residual class means of the compartment latent (repchange's decoder
    reads these), on the samples given."""
    from project7_retention.analysis.audit import repchange as rc
    cls, g, nc = rc.latent_arrays(world, 'compartment', states)
    keep = rc.kept_classes(cls, g, path % 2 == 0, nc)
    sel = keep[cls]
    X = H[sel]
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    R = rc.residual_means((X - mu) / sd, cls[sel], g, keep)
    return (R ** 2).mean(0)


def visits(k, path):
    """Visit id per sample (maximal runs of one compartment within a path; -1 outside) and the visit labels."""
    vid = np.full(len(k), -1)
    lab = []
    cur = -1
    for t in range(len(k)):
        new = k[t] >= 0 and (t == 0 or k[t - 1] != k[t] or path[t - 1] != path[t])
        if new:
            cur += 1
            lab.append(k[t])
        vid[t] = cur if k[t] >= 0 else -1
    return vid, np.array(lab, int)


def analyse(H, world, states, path, rng, n_shuf=N_SHUF, frac=DECODER_FRAC):
    """H (n, U) rates (already shifted), states (n,), path (n,) path index per sample. Returns per-unit arrays and the
    network-level statistics of the registration."""
    k, b, hd, K, B = labels(world, states)
    even, odd = path % 2 == 0, path % 2 == 1
    w = decoder_weight(H[even], world, states[even], path[even] // 2)
    U = H.shape[1]
    top = np.argsort(w)[::-1][:max(1, int(round(frac * U)))]
    dec = np.zeros(U, bool)
    dec[top] = True
    Ho, ko, bo, ho, po = H[odd], k[odd], b[odd], hd[odd], path[odd]
    fc, fcs, rd = fc_rd(maps_of(Ho, ko, bo, ho, K, B))
    vid, vlab = visits(ko, po)
    null = np.empty(n_shuf)
    for s in range(n_shuf):
        lab = rng.permutation(vlab)
        ks = np.where(vid >= 0, lab[np.maximum(vid, 0)], -1)
        _, _, rds = fc_rd(maps_of(Ho[:, dec], ks, bo, ho, K, B))
        null[s] = np.median(rds)
    med_rd = float(np.median(rd[dec]))
    out = dict(n_units=int(U), n_decoder_units=int(dec.sum()), n_visits=int(len(vlab)),
               fc_decoder_median=float(np.median(fc[dec])), fc_shuffle_decoder_median=float(np.median(fcs[dec])),
               rd_decoder_median=med_rd, rd_null_median=float(np.median(null)),
               rd_null_p95=float(np.percentile(null, 95)),
               rd_p_one_sided=float((1 + (null >= med_rd).sum()) / (1 + n_shuf)),
               fc_all_median=float(np.median(fc)), rd_all_median=float(np.median(rd)))
    out['P1'] = bool(out['fc_decoder_median'] >= FC_HIGH and out['fc_decoder_median'] > out['fc_shuffle_decoder_median'])
    out['P2'] = bool(med_rd > out['rd_null_p95'])
    per_unit = dict(fc=fc, fc_shuffle=fcs, rd=rd, weight=w, decoder=dec)
    return out, per_unit


# ================================================================ planted
def planted_population(world, states, kind, rng, U=200, noise=0.05):
    """(n, U) synthetic rates over real A2 states. Every unit has a Gaussian field on the local (row, col) of the
    aligned bins; 'rate' units: the same field in every compartment with a gain per compartment drawn from
    U(0.3, 3); 'shift' units: an independent field centre per compartment, gain 1; 'none': the same field, gain 1.
    Outside the compartments a unit fires at a random constant. A mixture: half the units of `kind`, half 'none'."""
    k, b, hd, K, B = labels(world, states)
    pos = np.array(world.latents['position'].values, float)
    bins = twins.aligned_bins(world, 'compartment')
    xy = pos[bins[0]]
    xy = xy - xy.min(0)
    c0 = xy[rng.integers(B, size=U)]
    width = rng.uniform(0.8, 1.5, size=U)
    special = np.arange(U) < U // 2
    R = np.zeros((K, B, U))
    for kk in range(K):
        c = c0.copy()
        if kind == 'shift':
            c[special] = xy[rng.integers(B, size=special.sum())]
        f = np.exp(-((xy[:, None, :] - c[None]) ** 2).sum(-1) / (2 * width[None] ** 2))
        gain = np.ones(U)
        if kind == 'rate':
            gain[special] = rng.uniform(0.3, 3.0, size=special.sum())
        R[kk] = f * gain[None]
    base = rng.uniform(0, 0.2, size=U)
    H = np.where((k >= 0)[:, None], R[np.maximum(k, 0), np.maximum(b, 0)], base[None])
    H = H + noise * rng.standard_normal(H.shape)
    return H - H.min(0), special


def stage_planted(a):
    from project7_retention.analysis.competitors import run
    from project7_retention.policies import RandomWalk
    world, _ = run.world_of('A2_compartments_full')
    st, _ = world.sample_paths(RandomWalk(), 200, 200, 3)
    S = st.ravel()
    path = np.repeat(np.arange(len(st)), st.shape[1])
    rng = np.random.default_rng(0)
    res = {}
    for kind in ('rate', 'shift', 'none'):
        H, special = planted_population(world, S, kind, rng)
        out, pu = analyse(H, world, S, path, rng, n_shuf=100)
        out['decoder_units_special_frac'] = float(special[pu['decoder']].mean())
        res[kind] = out
        print(kind, json.dumps({k: out[k] for k in ('P1', 'P2', 'fc_decoder_median', 'fc_shuffle_decoder_median',
                                                    'rd_decoder_median', 'rd_null_p95', 'decoder_units_special_frac')}))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(Path(a.out) / 'planted.json', 'w'), indent=1)
    return res


# ================================================================ networks
def stage_measure(a):
    from project7_retention.analysis.audit import repchange as rc
    from project7_retention.analysis.competitors import run
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / 'rate_remap_A2.jsonl'
    done = {(r['seed'], r['step']) for r in map(json.loads, open(f))} if f.exists() else set()
    world, _ = run.world_of('A2_compartments_full')
    st, ac = rc.run_paths(world, 'random_walk', 400, 200)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root = Path('~/symm/results/project7').expanduser() / RUN
    for seed in SEEDS:
        d = root / f'seed_{seed:02d}'
        for step in (0, 80000):
            if (seed, step) in done:
                continue
            t0 = time.time()
            core, _, cfg = rc.load_core(d, step)
            if cfg.get('spec_hash', world.spec_hash()) != world.spec_hash():
                raise SystemExit('world spec_hash differs from the network config')
            H = rc.hidden_many([core], world, st, ac, 0)[0]
            n, Tl, U = H.shape
            S = st[:, :Tl].ravel()
            path = np.repeat(np.arange(n), Tl)
            X = H.reshape(-1, U).astype(np.float64)
            del H, core
            X -= X.min(0)
            res, pu = analyse(X, world, S, path, np.random.default_rng(seed))
            del X
            np.savez_compressed(out / f'per_unit_s{seed}_step{step}.npz', **pu)
            run._write(f, dict(seed=seed, step=step, run=str(d), n_paths=n, T=200, script_sha256=sha, **res,
                               seconds=round(time.time() - t0, 1)))
    (out / 'DONE_measure').write_text('done\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('planted', 'measure'))
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    stage_planted(a) if a.stage == 'planted' else stage_measure(a)


if __name__ == '__main__':
    main()
