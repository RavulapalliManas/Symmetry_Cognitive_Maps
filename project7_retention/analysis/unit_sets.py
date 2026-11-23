#!/usr/bin/env python3
"""Is "repetition rises with training" a whole-population readout artefact? Exploratory (independent review, ledger
"Adversarial review" item 5, 22 Nov 2026); not registered.

The repetition measures are recomputed on three unit sets, each selected on the even held-out paths and measured on
the odd paths, at the first checkpoint (0) and the last, per network:
  all       every unit that is active (twins.MIN_ACTIVE x the 95th percentile of unit peaks, rule v2)
  place     active units whose Skaggs information on the even-path map exceeds the 95th percentile pooled over all
            units and N_SHUF circular shifts of the activity (each >= MIN_SHIFT steps), carpenter_twin.place_units'
            convention (N_SHUF 20 here, 100 there)
  decoder   the top DECODER_FRAC (10%) of units by the residual-code weight of the distinction: the mean square of the
            z-scored residual class means that repchange.decode reads (rate_remap.decoder_weight's rule). A3: classes
            of the `trial_type` latent (state level). M6: classes (aligned bin, room), heading pooled
            (decoder_weight_bins), because state-level room classes are too sparse (first planted run: weights NaN,
            4 kept classes)

Worlds and measures:
  M6 matched_junction (T_carpenter_twin's networks, seeds 20-24; checkpoints 0 and 80,000): carpenter_twin's per-unit
      between-room r over the 36 aligned bins on heading-balanced maps (median over the set) and the floored
      repetition index (twins.repetition_index) of the set's maps; carpenter_twin's held-out paths (400 x 200)
  A3 cue_delay_0/5/10/20 (figure6_a3's networks, seeds 0-4; checkpoints 0 and final): figure6_a3's population vector
      correlation between near and far at the last grey bin (Pearson r over the set's units) and the repetition
      index over the shared-symbol bins; units split into positive and negative parts as figure6 does (a raw unit
      selected brings both parts); figure6's held-out paths (200 x 1,000)
Change = last minus first per seed, paired 95% t-interval over the 5 seeds (figure6.t_ci).

Peak memory (stated before launch): M6 hidden states 400 x 195 x 500 x 4 B = 156 MB; A3 200 x 995 x 500 x 4 B =
398 MB, plus one z-scored even half (199 MB, float32) and the shift sums (bins x units, small); torch and one network
about 0.8 GB. Under 1.6 GB. 4 threads, nice 19.
Measured (22 Nov 2026 run, /usr/bin/time maximum resident set): M6 924,740 kB; A3 1,954,460 to 2,098,356 kB, above the
estimate and above the 2 GB rule in 3 of 4 worlds. Before any rerun of A3: run under a hard 1,900 MiB guard or hold
fewer paths' states at a time.

    python -m project7_retention.analysis.unit_sets planted
    python -m project7_retention.analysis.unit_sets measure --world M6_junction|cue_delay_0|... --out DIR
    python -m project7_retention.analysis.unit_sets summary --out DIR
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from project7_retention.analysis import twins  # noqa: E402
from project7_retention.analysis.unit_battery import skaggs_tc  # noqa: E402

DECODER_FRAC = 0.10
N_SHUF = 20
MIN_SHIFT = 200
PCT = 95.0
CHUNK = 20_000
A3_TAGS = ('cue_delay_0', 'cue_delay_5', 'cue_delay_10', 'cue_delay_20')
RES = Path('~/symm/results/project7').expanduser()


# ================================================================ unit selection (even paths)
def active(peaks):
    ref = np.percentile(peaks, 95)
    return peaks >= twins.MIN_ACTIVE * ref if ref > 0 else np.zeros_like(peaks, bool)


def decoder_weight(X, world, states, path, latent):
    from project7_retention.analysis.audit import repchange as rc
    rc.CHUNK_ROWS = CHUNK
    cls, g, nc = rc.latent_arrays(world, latent, states)
    keep = rc.kept_classes(cls, g, path % 2 == 0, nc)
    sel = keep[cls]
    Z = X[sel]
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    R = rc.residual_means((Z - mu) / sd, cls[sel], g, keep)
    return (R ** 2).mean(0)


def decoder_weight_bins(X, k, b, K, B, min_n=5):
    """decoder_weight with the classes pooled over heading: class (aligned bin b, compartment k) for samples with
    k >= 0. M6's rooms are visited too rarely for state-level classes (median 2 visits per room state in 200 x 200
    paths; 4 kept classes), so the room decoder weight is taken at the resolution of the between-room maps. Bins
    with fewer than min_n samples in any compartment are dropped."""
    m = k >= 0
    Z = X[m]
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (Z - mu) / sd
    idx = k[m] * B + b[m]
    S = np.zeros((K * B, X.shape[1]))
    np.add.at(S, idx, Z)
    c = np.bincount(idx, minlength=K * B).reshape(K, B)
    M = (S / np.maximum(c.ravel(), 1)[:, None]).reshape(K, B, -1)
    ok = (c >= min_n).all(0)
    R = M[:, ok] - M[:, ok].mean(0, keepdims=True)
    return (R ** 2).mean((0, 1))


def top_frac(w, frac=DECODER_FRAC):
    out = np.zeros(len(w), bool)
    out[np.argsort(w)[::-1][:max(1, int(round(frac * len(w))))]] = True
    return out


def place_mask(X, pos_idx, n_pos, rng, act):
    """Skaggs information of each unit's map over pos_idx (n,) above the pooled 95th percentile of N_SHUF circular
    shifts; X shifted to be non-negative per unit. Class sums in float64 chunks of CHUNK rows."""
    from project7_retention.analysis.audit import repchange as rc
    rc.CHUNK_ROWS = CHUNK
    class_sums = rc.class_sums
    X = X - X.min(0)

    def info(Y):
        S, c = class_sums(Y, pos_idx, n_pos)
        seen = c > 0
        return skaggs_tc(S[seen] / c[seen, None], c[seen] / c[seen].sum())
    obs = info(X)
    null = [info(np.roll(X, int(s), axis=0)) for s in rng.integers(MIN_SHIFT, len(X) - MIN_SHIFT, size=N_SHUF)]
    return act & (obs > np.nanpercentile(np.concatenate(null), PCT))


# ================================================================ M6
def m6_sets_and_values(H, S, path, world, rng):
    """H (n, U) flat, S (n,) states, path (n,). Returns {set: dict(r_median, repetition, n_units)}."""
    from project7_retention.analysis import carpenter_twin as ct
    bins = twins.aligned_bins(world, 'room')
    even, odd = path % 2 == 0, path % 2 == 1
    inroom = np.isin(np.asarray(world.latents['position'].label)[S], bins.ravel())
    me, _ = ct.room_maps(H[even & inroom], S[even & inroom], world, bins)
    act = active(np.nanmax(me.reshape(me.shape[0], -1), 1))
    cell = np.asarray(world.latents['position'].label)[S]
    pe = even & inroom
    place = place_mask(H[pe], cell[pe], world.latents['position'].K, rng, act)
    lut_k = np.full(world.latents['position'].K, -1)
    lut_b = np.full(world.latents['position'].K, -1)
    for kk in range(bins.shape[0]):
        lut_k[bins[kk]] = kk
        lut_b[bins[kk]] = np.arange(bins.shape[1])
    dec = top_frac(decoder_weight_bins(H[even], lut_k[cell[even]], lut_b[cell[even]], *bins.shape))
    mo, _ = ct.room_maps(H[odd & inroom], S[odd & inroom], world, bins)
    r, valid, _ = ct.between_r(mo)
    out = {'_decoder_mask': dec}
    for name, m in (('all', act), ('place', place), ('decoder', dec)):
        u = m & valid
        out[name] = dict(n_units=int(m.sum()), n_valid=int(u.sum()),
                         r_median=float(np.median(r[u])) if u.any() else float('nan'),
                         repetition=twins.repetition_index(np.nan_to_num(mo[m]), twins.THRESHOLD)['ordered']
                         if m.any() else float('nan'))
    return out


# ================================================================ A3
def a3_values(maps, extend):
    from project7_retention.analysis.figure6_a3 import last_grey_bin, shared_bins
    sb, g = shared_bins(extend), last_grey_bin(extend)
    if maps.shape[0] < 2:
        return dict(pv_last_grey=float('nan'), repetition=float('nan'))
    a, b = maps[:, 0, g], maps[:, 1, g]
    pv = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')
    return dict(pv_last_grey=pv, repetition=twins.repetition_index(maps[:, :, sb])['ordered'])


def a3_sets_and_values(H, S, path, world, rng, signed):
    """H (n, U) flat raw units. Maps over (type, bin) states as figure6_a3.state_maps, on split parts."""
    from project7_retention.analysis.audit.repchange import class_sums
    from project7_retention.analysis.figure6 import split_parts
    L = world.N // 2
    even, odd = path % 2 == 0, path % 2 == 1
    U = H.shape[1]

    def maps_of(m):
        idx = np.flatnonzero(m)
        Sx, c = None, np.zeros(world.N)
        for lo in range(0, len(idx), CHUNK):                  # split parts per chunk of rows (memory bound)
            ii = idx[lo:lo + CHUNK]
            s1, c1 = class_sums(split_parts(H[ii], signed), S[ii], world.N)
            Sx = s1 if Sx is None else Sx + s1
            c += c1
        return (Sx / np.maximum(c, 1)[:, None]).reshape(L, 2, -1).transpose(2, 1, 0)
    me = maps_of(even)
    act_split = active(me.reshape(me.shape[0], -1).max(1))
    act = act_split[:U] | (act_split[U:] if signed else False)
    bin_idx = S // 2                                          # state = bin * 2 + type
    place = place_mask(H[even], bin_idx[even], L, rng, act)
    dec = top_frac(decoder_weight(H[even], world, S[even], path[even] // 2, 'trial_type'))
    mo = maps_of(odd)
    out = {}
    for name, m in (('all', act), ('place', place), ('decoder', dec)):
        cols = np.concatenate([m, m]) if signed else m
        out[name] = dict(n_units=int(m.sum()), **a3_values(mo[cols], world.params['extend']))
    return out


# ================================================================ planted
def planted_m6(rng, n_seeds=5, U=200, frac=0.1, noise=0.05):
    """A population whose whole-set between-room r rises from 'first' to 'last' while a planted minority (frac) of
    units separates the rooms (independent fields in room B at 'last') and carries the room decoding. Returns per
    seed {stage: values}."""
    from project7_retention.analysis import carpenter_twin as ct
    from project7_retention.policies import RandomWalk
    from project7_retention.training import bridge
    d = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / 'M6.json'))
    w = bridge.world_from_entry(d['entries']['matched_junction']['document'])
    bins = twins.aligned_bins(w, 'room')
    st, _ = w.sample_paths(RandomWalk(), 200, 200, 7)
    S = st.ravel()
    path = np.repeat(np.arange(len(st)), st.shape[1])
    minority = np.arange(U) < int(frac * U)
    res = []
    for seed in range(n_seeds):
        r = np.random.default_rng([seed, 11])
        out = {}
        for stage, mix_major, sep_minor in (('first', 0.6, False), ('last', 0.0, True)):
            local = ct.synthetic_maps(w, bins, U, 'local', r)                     # repeated fields
            indep = ct.synthetic_maps(w, bins, U, 'independent', r)
            R = local.copy()
            # majority: partly independent in room B at 'first' (lower r), fully repeated at 'last' (r rises)
            R[np.ix_(~minority, bins[1])] = (1 - mix_major) * local[np.ix_(~minority, bins[1])] + \
                mix_major * indep[np.ix_(~minority, bins[1])]
            if sep_minor:                                                      # minority: separate rooms at 'last'
                R[np.ix_(minority, bins[1])] = indep[np.ix_(minority, bins[1])] + 0.5
            H = ct.synthetic_hidden(w, R, S, r, noise)
            out[stage] = m6_sets_and_values(H.astype(np.float64), S, path, w, r)
            out[stage]['minority_in_decoder'] = float(minority[out[stage].pop('_decoder_mask')].mean())
        res.append(out)
    return res


def stage_planted(a):
    res = planted_m6(np.random.default_rng(0))
    summ = {}
    for name in ('all', 'decoder'):
        d = [x['last'][name]['r_median'] - x['first'][name]['r_median'] for x in res]
        summ[name] = dict(change=d, mean=float(np.mean(d)))
    print(json.dumps(summ, indent=1))
    return res, summ


# ================================================================ networks
def m6_runs():
    root = RES / 'gpu_mirror_61665755' / 'runs' / 'M6' / '1c20dac3c54c692c'
    return [(int(p.name.split('_')[1]), p) for p in sorted(root.glob('seed_*'))]


def a3_runs(tag):
    out = []
    for f in sorted(glob.glob(str(RES / 'fig6_20261120' / 'networks_A3' / f'A3_{tag}_seed*_final.json'))):
        d = json.load(open(f))
        out.append((int(d['seed']), Path(d['run_dir'])))
    return out


def stage_measure(a):
    from project7_retention.analysis.audit import repchange as rc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'unit_sets_{a.world}.jsonl'
    done = {(r['seed'], str(r['step'])) for r in map(json.loads, open(f))} if f.exists() else set()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.world == 'M6_junction':
        from project7_retention.training import bridge
        d = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / 'M6.json'))
        world = bridge.world_from_entry(d['entries']['matched_junction']['document'])
        st, ac = rc.run_paths(world, 'random_walk', 400, 200)
        for seed, run in m6_runs():
            for step in (0, 80000):
                if (seed, str(step)) in done:
                    continue
                t0 = time.time()
                core, _, cfg = rc.load_core(run, step)
                if cfg.get('spec_hash') != world.spec_hash():
                    raise SystemExit('spec_hash differs')
                H = rc.hidden_many([core], world, st, ac, 0)[0]
                n, Tl, U = H.shape
                X = H.reshape(-1, U)
                del H, core
                vals = m6_sets_and_values(X, st[:, :Tl].ravel(), np.repeat(np.arange(n), Tl), world,
                                          np.random.default_rng(seed))
                vals['decoder_units'] = np.flatnonzero(vals.pop('_decoder_mask')).tolist()
                _write(f, dict(world=a.world, seed=seed, step=step, run=str(run), n_paths=n, script_sha256=sha,
                               sets=vals, seconds=round(time.time() - t0, 1)))
    else:
        from project7_retention.analysis import figure6 as f6
        world, policy = f6.world_of('A3', a.world)
        st, ac = f6.held_out_paths(world, policy)
        for seed, run in a3_runs(a.world):
            for step in ('0', 'final'):
                if (seed, step) in done:
                    continue
                t0 = time.time()
                core, _ = f6.load_core(run, step)
                hs, ss = [], []
                signed = None
                for lo, sb, h in f6.hidden_batches(core, world, st, ac):
                    signed = bool(h.min() < 0) if signed is None else signed
                    hs.append(h.reshape(-1, h.shape[-1]))
                    ss.append(sb)
                X = np.concatenate(hs)
                del hs, core
                Sst = np.concatenate(ss)
                n, Tl = Sst.shape
                vals = a3_sets_and_values(X, Sst.ravel(), np.repeat(np.arange(n), Tl), world,
                                          np.random.default_rng(seed), signed)
                del X
                _write(f, dict(world=a.world, seed=seed, step=step, run=str(run), n_paths=n, signed=signed,
                               script_sha256=sha, sets=vals, seconds=round(time.time() - t0, 1)))
    (out / f'DONE_{a.world}').write_text('done\n')


def _write(f, row):
    import resource
    row['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(f, 'a') as fh:
        fh.write(json.dumps(row, default=float) + '\n')


def stage_summary(a):
    from project7_retention.analysis.figure6 import t_ci
    import csv
    out = Path(a.out)
    rows = []
    for f in sorted(out.glob('unit_sets_*.jsonl')):
        rs = list(map(json.loads, open(f)))
        world = rs[0]['world']
        first = {r['seed']: r for r in rs if str(r['step']) == '0'}
        last = {r['seed']: r for r in rs if str(r['step']) != '0'}
        seeds = sorted(set(first) & set(last))
        metrics = ('r_median', 'repetition') if world == 'M6_junction' else ('pv_last_grey', 'repetition')
        for name in ('all', 'place', 'decoder'):
            for m in metrics:
                a0 = [first[s]['sets'][name][m] for s in seeds]
                a1 = [last[s]['sets'][name][m] for s in seeds]
                ci = t_ci([y - x for x, y in zip(a0, a1)])
                rows.append(dict(world=world, unit_set=name, metric=m, n_seeds=len(seeds),
                                 first_mean=float(np.nanmean(a0)), last_mean=float(np.nanmean(a1)),
                                 change_mean=ci['mean'], change_lo=ci['lo'], change_hi=ci['hi'], n_change=ci['n'],
                                 n_units_first=[first[s]['sets'][name]['n_units'] for s in seeds],
                                 n_units_last=[last[s]['sets'][name]['n_units'] for s in seeds], source=str(f)))
    with open(out / 'unit_sets_summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['world'], r['unit_set'], r['metric'], 'first %.3f last %.3f change %.3f [%.3f, %.3f] n %d units %s -> %s'
              % (r['first_mean'], r['last_mean'], r['change_mean'], r['change_lo'], r['change_hi'], r['n_change'],
                 r['n_units_first'], r['n_units_last']))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('planted', 'measure', 'summary'))
    ap.add_argument('--world', choices=('M6_junction',) + A3_TAGS)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    {'planted': stage_planted, 'measure': stage_measure, 'summary': stage_summary}[a.stage](a)


if __name__ == '__main__':
    main()
