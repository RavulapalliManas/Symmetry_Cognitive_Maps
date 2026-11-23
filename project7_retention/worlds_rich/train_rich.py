#!/usr/bin/env python3
"""The project7 trainer (training/train.py, unchanged); 'rich_export' is an entry of twin_worlds.FAMILIES.

    python -m project7_retention.worlds_rich.train_rich entry --out FILE --tag TAG --file NAME --sha256 SHA [--dprime D]
        writes a one-entry prediction file (the trainer's --predictions format: entries[tag].document holds
        params and spec_hash); refuses to overwrite.
    python -m project7_retention.worlds_rich.train_rich [train.py arguments]
        runs train.train. Since 22 Nov 2026 twin_worlds.FAMILIES holds 'rich_export', so training/train.py itself
        builds these worlds too; this entry point is kept for the runs that used it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def write_entry(out: Path, tag: str, file: str, sha256: str, dprime: float | None) -> dict:
    from project7_retention.worlds_rich.world import make_rich
    w = make_rich(file, sha256, dprime)
    doc = dict(tag=tag, params=w.params, spec_hash=w.spec_hash())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump({'experiment': 'rich_world_smoke', 'entries': {tag: {'document': doc}}}, f, indent=1)
    return doc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'entry':
        ap = argparse.ArgumentParser()
        ap.add_argument('--out', type=Path, required=True)
        ap.add_argument('--tag', required=True)
        ap.add_argument('--file', required=True)
        ap.add_argument('--sha256', required=True)
        ap.add_argument('--dprime', type=float, default=None, help="observer noise d'; omit for noise-free views")
        a = ap.parse_args(argv[1:])
        print(json.dumps(write_entry(a.out, a.tag, a.file, a.sha256, a.dprime), indent=1))
        return
    from project7_retention.training import train
    from project7_retention.worlds_rich.world import register
    register()
    train.train(train.parser().parse_args(argv))


if __name__ == '__main__':
    main()
