#!/usr/bin/env python3
"""Run an existing analysis, unchanged, on L1 checkpoints (GRU / LSTM / causal transformer).

Each analysis builds its network with `model_from_checkpoint(payload, device)`, a name it imports from
run_spectrum into its own module namespace. This wrapper replaces that one name with a loader that returns
models/alt_predictors.SeqAdapter for checkpoints whose meta carries 'arch', and falls through to the
original pRNN_th loader otherwise. Nothing else in the analysis changes: the same collection
(collect_with_ids, e1's mirror replay), the same decoders, the same CSV.

Because pRNN_th checkpoints fall through untouched, running this wrapper on them must reproduce the
existing CSVs exactly. That is the validation.

Usage: l1_adapter_run.py [--tf-layer K] <phase_decoding_block | c1_group_transfer | e1_mirror_test> [args]
`--tf-layer K` (exploratory, transformers only): analyse the residual stream after block K instead of the
declared final-LayerNorm state.
Peak memory: whatever the wrapped analysis uses (the s2 TrajectoryDataset, ~1.2 GB, for the first two).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import run_spectrum  # noqa: E402
from project5_symmetry.models.alt_predictors import load_checkpoint  # noqa: E402

MODULES = ('phase_decoding_block', 'c1_group_transfer', 'e1_mirror_test')
STATE_LAYER = None


def loader(payload, device):
    if 'arch' in payload.get('meta', {}):
        return load_checkpoint(payload, device, STATE_LAYER)
    assert STATE_LAYER is None, '--tf-layer applies to L1 transformers only'
    return run_spectrum.model_from_checkpoint(payload, device)


def main():
    global STATE_LAYER
    if len(sys.argv) > 2 and sys.argv[1] == '--tf-layer':
        STATE_LAYER = int(sys.argv[2])
        del sys.argv[1:3]
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit(f'usage: {sys.argv[0]} <{"|".join(MODULES)}> [args]')
    mod = importlib.import_module(f'project5_symmetry.analysis.{sys.argv[1]}')
    assert hasattr(mod, 'model_from_checkpoint'), f'{sys.argv[1]} builds its model some other way'
    mod.model_from_checkpoint = loader
    sys.argv = [mod.__file__] + sys.argv[2:]
    mod.main()


if __name__ == '__main__':
    main()
