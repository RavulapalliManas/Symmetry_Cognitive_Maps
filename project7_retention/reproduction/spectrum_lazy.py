#!/usr/bin/env python3
"""run_spectrum.py, unchanged, with each trajectory store read file by file.

    python -m project7_retention.reproduction.spectrum_lazy --runs DIR --data-root DATA --out CSV [run_spectrum flags]

run_spectrum.main() caches every store it opens in an eager TrajectoryDataset (about 1.2 GB per store;
the X0.1 run peaked at 4.16 GB with three stores). Here the module's TrajectoryDataset name is bound to
room_decoding_block4.LazyTrajectoryDataset (same sorted files, same index order, same tensors, read when
indexed), and run_spectrum.main() runs as is. Nothing else changes.
Memory: one network at a time, below 1 GB.
"""
import sys

from project5_symmetry.analysis import run_spectrum
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset

run_spectrum.TrajectoryDataset = LazyTrajectoryDataset

if __name__ == '__main__':
    sys.argv[0] = run_spectrum.__file__
    run_spectrum.main()
