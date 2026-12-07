"""Build core.Session objects from prepared rat sessions, with real or planted spikes; planted generators."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core, prep  # noqa: E402

DT = 0.02
NB = len(prep.EDGES) - 1
NPOS = prep.NU * prep.NV
NS = NPOS * prep.NDIR
POS_OF = np.repeat(np.arange(NPOS), prep.NDIR)
DIR_OF = np.tile(np.arange(prep.NDIR), NPOS)
ROW = POS_OF % prep.NV
INB = (DIR_OF == 1) * 1 + (DIR_OF == 3) * 2          # 0 sideways, 1 inbound, 2 outbound
ZONE = ROW * 3 + INB
SM = core.smooth_matrix(prep.NU, prep.NV)


class Rat:
    """One prepared session: samples and spikes (place cells only), as arrays."""

    def __init__(self, path, all_cells=False):
        z = np.load(path, allow_pickle=False)
        self.rat, self.date, self.cfg = str(z['rat']), str(z['date']), str(z['cfg'])
        self.z = {k: z[k] for k in z.files}
        sel = np.ones(len(z['cells']), bool) if all_cells else z['place']
        self.cell_ids = z['cells'][sel]
        new = np.full(len(sel), -1); new[sel] = np.arange(sel.sum())
        m = new[z['spk_c']] >= 0
        self.st, self.sc = z['spk_t'][m].astype(int), new[z['spk_c'][m]]
        self.N = int(sel.sum())
        self.vid, self.comp = z['vid'].astype(int), z['comp'].astype(int)
        self.state = np.where(z['pos'] >= 0, z['pos'].astype(int) * prep.NDIR + z['dirq'].astype(int), -1)
        self.tau, self.tb, self.ok = z['tau'], z['tb'].astype(int), z['ok']
        self.dur = (z['t1'] - z['t0']) * DT

    def mask(self, speed=True, min_dur=0.0, first_bins=None):
        m = self.vid >= 0
        if speed:
            m = m & self.ok
        if min_dur > 0:
            m = m & (self.dur[np.maximum(self.vid, 0)] >= min_dur)
        if first_bins is not None:
            m = m & (self.tb < first_bins)
        return m

    def session(self, st=None, sc=None, N=None, mask=None, nb=NB, **kw):
        st = self.st if st is None else st; sc = self.sc if sc is None else sc; N = self.N if N is None else N
        m = self.mask() if mask is None else mask
        V = len(self.comp)
        K = np.zeros((V, nb, NS, N), np.float32); D = np.zeros((V, nb, NS))
        t = np.flatnonzero(m)
        np.add.at(D, (self.vid[t], self.tb[t], self.state[t]), DT)
        q = m[st]
        np.add.at(K, (self.vid[st[q]], self.tb[st[q]], self.state[st[q]], sc[q]), 1)
        used = D.sum((1, 2)) > 0
        kw.setdefault('visit_time', (self.z['t0'] + self.z['t1'])[used] * DT / 2)
        return core.Session(K[used], D[used], self.comp[used], POS_OF, DIR_OF, ZONE, SM, 4, prep.NDIR, **kw)


KINDS = ('constant', 'decay5', 'weak_constant', 'weak_decay5', 'none', 'drift', 'direction', 'rate_tau', 'speed', 'rise5', 'shift1', 'shift2', 'shift3')


def planted_rate(r, rng, kind, mean_rates):
    """(samples inside, N) rates in Hz on the real trajectory. Base map: one to three Gaussian fields (sd 6 cm) at the same
    local place in every compartment, the compartment-free part. Identity: a factor exp(a(tau) eta_c(field)), eta ~ N(0, s)
    per field and compartment, s = 0.7 ('weak': 0.35), a(tau) = 1, or exp(-tau / 5 s). drift: each cell's gain walks
    slowly over the session (sd 0.7) and no identity. direction: von Mises running-direction tuning (kappa 1.5), no
    identity. rate_tau: every cell's rate falls threefold with time since entry, no identity. speed: rate proportional to
    sqrt(speed). Peaks are scaled so that each cell's mean rate inside the compartments equals the real cell's."""
    t = np.flatnonzero(r.vid >= 0)
    loc = r.z['loc'][t]; comp = r.comp[r.vid[t]]; tau = r.tau[t]
    out = np.zeros((len(t), len(mean_rates)))
    if kind.startswith('shift'):      # post hoc: every compartment's tracking frame is displaced by a fixed vector (cm), no identity code
        loc = loc + rng.normal(0, int(kind[-1]) / np.sqrt(2), (4, 2))[comp]
    s = 0.35 if kind.startswith('weak') else 0.7
    amp = {'constant': np.ones(len(t)), 'weak_constant': np.ones(len(t)), 'decay5': np.exp(-tau / 5), 'weak_decay5': np.exp(-tau / 5), 'rise5': 1 - np.exp(-tau / 5)}.get(kind)
    for n, mr in enumerate(mean_rates):
        lam = np.zeros(len(t))
        for _ in range(rng.integers(1, 4)):
            c0 = rng.uniform([0, 0], [36, 42])
            f = np.exp(-((loc - c0) ** 2).sum(1) / (2 * 6.0 ** 2))
            if amp is not None:
                f = f * np.exp(amp * rng.normal(0, s, 4)[comp])
            lam += f
        lam += 0.02
        if kind == 'drift':
            knots = np.cumsum(rng.normal(0, 1, 9)); knots = 0.7 * (knots - knots.mean()) / knots.std()
            lam = lam * np.exp(np.interp(t, np.linspace(0, len(r.vid), 9), knots))
        if kind == 'direction':
            lam = lam * np.exp(1.5 * np.cos(np.radians(r.z['ang'][t] - rng.uniform(0, 360))))
        if kind == 'rate_tau':
            lam = lam * (1 / 3 + 2 / 3 * np.exp(-tau / 3))
        if kind == 'speed':
            lam = lam * np.sqrt(np.maximum(r.z['speed'][t], 0.5))
        out[:, n] = lam * mr / max(lam.mean(), 1e-9)
    return t, out


def plant(r, rng, kind):
    """Planted spikes at the session's yield: (sample, cell) arrays, as Rat.st and Rat.sc."""
    dur = (r.vid >= 0).sum() * DT
    mr = np.bincount(r.sc, minlength=r.N) / dur
    t, lam = planted_rate(r, rng, kind, np.maximum(mr, 0.02))
    k = rng.poisson(lam * DT)
    i, n = np.nonzero(k)
    rep = k[i, n]
    return np.repeat(t[i], rep), np.repeat(n, rep)


def sessions(prep_dir, rats=None, cfg=None):
    out = []
    for f in sorted(Path(prep_dir).glob('*.npz')):
        rat, date, c = f.stem.split('_')
        if (rats is None or rat in rats) and (cfg is None or c == cfg):
            out.append(f)
    return out
