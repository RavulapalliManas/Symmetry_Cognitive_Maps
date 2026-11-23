#!/usr/bin/env python3
"""F (prediction switch under a twin swap; weights/latch.py stage_network, unchanged) at ckpt_0 with the recurrent
gain applied, for the causal inheritance test (parent decision, 22 Nov 2026). The only change: latch.load is wrapped so
that, after the checkpoint is loaded, rnn.cell.weight_hh (alias W) is multiplied by --gain, as in the trainer's
--rec-gain (tree Rrg, train.py 6294f9fb: W_hh x G after build_net, before ckpt_0). The oracle file of the world must be
in --out (oracle_<tag>.npz; network-free, gain-independent). One output part per network: <out>/parts/<tag>_s<seed>_c0.json.
At gain 1.0 the part must equal the weights agent's c0 part of the same network (F_first to 1e-9) where one exists.
CLI: inherit_gain_F.py --tag y3_wall_n1_r1 --checkpoint RUN/ckpt_0.pt --gain 0.5 --out DIR
Peak memory: latch.py network stage, measured 1.06 GB.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import latch as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--gain', type=float, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    orig = L.load

    def load_gain(tag, ck):
        core, seed, sigma = orig(tag, ck)
        with torch.no_grad():
            core.rnn.cell.weight_hh.mul_(a.gain)
        assert core.W is core.rnn.cell.weight_hh
        return core, seed, sigma

    L.load = load_gain
    L.stage_network(argparse.Namespace(stage='network', tag=a.tag, checkpoint=a.checkpoint, out=a.out, anchors='certain',
                                       threads=4, rec_gain=a.gain, wrapper='audit/inherit_gain_F.py'))


if __name__ == '__main__':
    main()
