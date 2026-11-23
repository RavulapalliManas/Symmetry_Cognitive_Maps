#!/usr/bin/env python3
"""M6 matched series on the ideal-referenced hold measure (parent task, 22 Nov 2026; exploratory; registration
latch/m6/m6_registration.json, written before any M6 measurement).

Runs latch.py, latch_planted.py or planted_hold.py unchanged (their recorded hashes stay valid) with two run-time patches:
  world_of  M6 tags ('matched_*') build the world from predictions/M6.json entries (bridge.world_from_entry), latent 'side',
            as latch.world_of does for the A2 compartments; every other tag goes to the original function.
  OracleCore  NoisyOracleCore: a float observation column whose TableChannel has sigma > 0 (matched_texture: touch;
            matched_doorway_cue: cue) gets the Gaussian likelihood exp(-d2 / (2 sigma^2)) of the encoded value against
            mean + column offset, with each row's minimum d2 subtracted (pomdp.channels.TableChannel.likelihood);
            sigma = 0 columns keep the exact match. planted_hold.py validate is the gate (posterior difference <= 1e-6
            against oracle.run).

usage: m6_ideal.py {latch|latch_planted|planted_hold} ARGS...
Peak memory: as the wrapped stage; M6 worlds have N = 620 (dense transitions A x 621^2 x 8 B = 9 MB per action).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import latch as lt  # noqa: E402
from project7_retention.analysis.weights import latch_planted as lp  # noqa: E402
from project7_retention.analysis.weights import planted_hold as ph  # noqa: E402

M6_FILE = Path(__file__).resolve().parents[2] / 'predictions' / 'M6.json'


def m6_world(tag):
    from project7_retention.training import bridge
    d = json.loads(M6_FILE.read_text())
    w = bridge.world_from_entry(d['entries'][tag]['document'])
    return w, w, 'side', bridge.layout(w), 'M6'


def _wrap(orig):
    def world_of(tag):
        return m6_world(tag) if tag.startswith('matched_') else orig(tag)
    return world_of


class NoisyOracleCore(ph.OracleCore):
    def __init__(self, world, lay, latent, eps):
        super().__init__(world, lay, latent, eps)
        self.sigma = [float(getattr(world.channels[col.name], 'sigma', 0.0)) if col.kind == 'float' else 0.0
                      for col in lay.obs]

    def update(self, x, h):
        import torch
        x, h = x.to(torch.float64), h.to(torch.float64)
        b, last = h[:, :self.N], h[:, self.N]
        pred = b * 0
        for a in range(self.A):
            la = torch.where(last >= 0, self.C[a, last.clamp_min(0).long()], torch.ones_like(last))
            pred = pred + (b * self.pi[:, a] * la[:, None]) @ self.T[a]
        pred = torch.where((last < 0)[:, None], b, pred / pred.sum(1, keepdim=True))
        xo, xa = x[:, :self.obs_dim], x[:, self.obs_dim:]
        Lk = torch.ones_like(b)
        seen = xo.abs().sum(1) > 0
        for (kind, off, w, tab), sg in zip(self.obs_cols, self.sigma):
            xc = xo[:, off:off + w]
            if kind in ('u8', 'float'):
                d2 = (tab * tab).sum(1)[None] - 2 * xc @ tab.T + (xc * xc).sum(1)[:, None]
                if sg > 0:
                    d2 = d2 - d2.min(1, keepdim=True).values
                    lk = torch.exp(-0.5 * d2 / sg ** 2)
                else:
                    lk = (d2 < 1e-8).to(b.dtype)
            else:
                lk = xc @ tab.T
            Lk = Lk * torch.where(seen[:, None], lk, torch.ones_like(lk))
        if self.has_hd:
            cat = (((xa[:, 1:, None] - self.hd_table.T[None]) ** 2).sum(1) < 1e-8).to(b.dtype)
            Lk = Lk * (cat @ self.P_hd.T)
        nb = pred * Lk
        nb = nb / nb.sum(1, keepdim=True)
        if self.eps:
            nb = (1 - self.eps) * nb + self.eps * (nb @ self.G.T)
        return torch.cat([nb, xa[:, :1]], 1)


def patch():
    lt.world_of = _wrap(lt.world_of)
    lp.world_of = _wrap(lp.world_of)
    ph.OracleCore = NoisyOracleCore


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    mod = dict(latch=lt, latch_planted=lp, planted_hold=ph)[argv[0]]
    patch()
    mod.main(argv[1:])


if __name__ == '__main__':
    main()
