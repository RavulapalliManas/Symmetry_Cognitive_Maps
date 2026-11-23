#!/usr/bin/env python3
"""interp.py on the Y3 loss-arm networks (exploratory follow-up, 22 Nov 2026). Applies weights/arm_latch.patch() first,
so the network loader takes the config's cell and, with --arm-e, the V3y r2 gain bridge, the arm E world and the gained
predicted_O are installed before anything imports the bridge; then runs interp.main unchanged.

usage: interp_arms.py [--arm-e] network|universality|oracle ARGS...   (ARGS as interp.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    arm_e = bool(argv) and argv[0] == '--arm-e'
    if arm_e:
        argv = argv[1:]
    from project7_retention.analysis.weights import arm_latch
    arm_latch.patch(arm_e)
    from project7_retention.analysis.interp import interp
    interp.main(argv)


if __name__ == '__main__':
    main()
