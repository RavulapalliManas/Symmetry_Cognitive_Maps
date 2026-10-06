#!/usr/bin/env python3
"""Round-4 room decoding (A) and map quality (Q): stage2_retention.py unchanged, on the cued rotation store.

The only change: stage2_retention's dataset is replaced by r4_eval_cue.CuedDataset (room-B tint 7/255 in
float). stage2_retention itself reads meta['tint'] and meta['sigma'] from the checkpoint: it renders the tinted
views (its view check then compares the cued store with the cued render, and aborts on any mismatch) and adds
iid pixel noise sigma = 0.05 to every evaluation input, as in training. Decoders, folds (GroupKFold by path),
cell balancing, Q (ridge R^2 of local position) are the round-3 code. Same arguments as stage2_retention.py.

Peak memory: as stage2_retention rotation (measured 0.70 GB in round 3); the tint adds no array.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import r4_eval_cue as cue  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402

if __name__ == '__main__':
    ck = sys.argv[sys.argv.index('--checkpoint') + 1]
    cue.check_meta(torch.load(ck, map_location='cpu', weights_only=False)['meta'])
    s2.LazyTrajectoryDataset = cue.CuedDataset
    s2.main()
