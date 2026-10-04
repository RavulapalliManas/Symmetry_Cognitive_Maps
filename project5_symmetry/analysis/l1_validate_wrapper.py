#!/usr/bin/env python3
"""L1 validation: with torch's global generator seeded (torch >= 2.14 draws a fresh default seed per
process, and pRNN_th draws its initial hidden state from it), an analysis run directly and the same analysis
run through l1_adapter_run's loader swap must give identical CSV rows.

Usage: l1_validate_wrapper.py <direct|wrapped> <module> [the module's args]
"""
import importlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import l1_adapter_run  # noqa: E402

mode, name = sys.argv[1], sys.argv[2]
mod = importlib.import_module(f'project5_symmetry.analysis.{name}')
if mode == 'wrapped':
    mod.model_from_checkpoint = l1_adapter_run.loader
sys.argv = [mod.__file__] + sys.argv[3:]
torch.manual_seed(0)
mod.main()
