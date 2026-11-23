#!/usr/bin/env python3
"""latch_split.py (646855e8, per-anchor output) with arm_latch.py's run-time patches (loader cell; --arm-e: V3y bridge, column
gain in predicted_O and the planted view tables). latch_split keeps its own copies of world_of and predicted_O; with --arm-e
they are replaced by latch's patched ones. usage: matched_latch.py [--arm-e] network ARGS... Peak memory: as latch_split."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(argv=None):
    from project7_retention.analysis.weights import arm_latch as al
    argv = sys.argv[1:] if argv is None else argv
    arm_e = argv[0] == '--arm-e'
    argv = argv[1:] if arm_e else argv
    lt, _, _ = al.patch(arm_e)
    from project7_retention.analysis.weights import latch_split as ls
    if arm_e:
        ls.world_of, ls.predicted_O = lt.world_of, lt.predicted_O
    ls.main(argv)


if __name__ == '__main__':
    main()
