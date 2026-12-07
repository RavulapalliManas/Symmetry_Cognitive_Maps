"""Exploratory transfer assay for the two rate-map archives from hdl:11667/99.

The prediction is that matching positions produce more reusable population
patterns than neuron-identity shuffles, with greater reuse in parallel than
radial compartments in the sham rat. Limited to animals G5419 and G5420,
the two deposited map-only archives. Animals are the replication unit.
Choose complete matched recording dates and the same units across both
layouts. Require at least four complete fields with a peak of at least 1 Hz
in either layout, and common finite coverage of at least half the grid.
Use two fixed checkerboard splits of the local position grid and a
source-only linear ridge readout (relative ridge 0.001) for horizontal and
vertical position separately. A target-compartment cell permutation supplies
the null, keeping rate maps, positions and source readout fixed. Compare
each layout with its own null and report held-out within-compartment error
alongside target error. Aggregate folds, compartment pairs, and recording
dates within animal. This uses deposited whole-session maps and does not
infer learning, time dependence, or a lesion effect.
"""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import argparse
import csv
import json
import zipfile

import numpy as np
from scipy.io import loadmat

LAYOUTS = ("Parallel", "Radial")
ANIMALS = {"5419": "sham", "5420": "LMN lesion"}


def read_maps(path, rat):
    groups = defaultdict(lambda: defaultdict(dict))
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) < 4 or parts[-3] != "Ratemaps" or parts[-2] not in LAYOUTS:
                continue
            stem = Path(name).stem
            if not name.endswith(".mat") or not stem.startswith(rat) or stem[-1] not in "1234":
                continue
            date, cell, compartment = stem[4:10], stem[10:-1], int(stem[-1])
            values = np.flipud(loadmat(BytesIO(archive.read(name)))["ratemap_gauss"])
            key = (date, parts[-2])
            assert compartment not in groups[key][cell], (key, cell, compartment)
            if values.shape == (14, 12):
                groups[key][cell][compartment] = values
    return groups


def score(activity, pos, split, ridge_ratio=0.001, permutations=None):
    """Each fit applies to held-out positions in every compartment."""
    ncomp, _, width = activity.shape
    outcomes = []
    for fold in (False, True):
        train = split == fold
        test = ~train
        center = pos[train].mean(axis=0)
        y_train = pos[train] - center
        y_test = pos[test] - center
        normalizer = np.mean(y_test**2)
        for source in range(ncomp):
            mu = activity[source, train].mean(axis=0)
            h = activity[source, train] - mu
            ridge = ridge_ratio * np.sum(h**2) / (h.shape[0]*width)
            if ridge <= 0:
                raise ValueError("No population variance in source")
            # K = H H^T / width, implemented in the primal form.
            ridge_total = ridge * width
            w = np.linalg.solve(np.einsum("ni,nj->ij", h, h) + ridge_total * np.eye(width),
                                np.einsum("ni,nk->ik", h, y_train))
            dual = np.linalg.solve(np.einsum("ni,mi->nm", h, h) + ridge_total * np.eye(h.shape[0]), y_train)
            np.testing.assert_allclose(w, np.einsum("ni,nk->ik", h, dual),
                                       rtol=1e-8, atol=1e-8)
            pred = np.einsum("cni,ik->cnk", activity[:, test] - mu, w)
            assert np.isfinite(pred).all()
            error = np.mean((pred-y_test)**2, axis=(1,2)) / normalizer
            targets = np.arange(ncomp) != source
            null = None
            if permutations is not None:
                shuffled = np.take(activity[targets][:, test], permutations, axis=-1)
                pred_null = np.einsum("pcni,ik->pcnk", shuffled.transpose(2, 0, 1, 3) - mu, w)
                assert np.isfinite(pred_null).all()
                null = np.mean((pred_null-y_test)**2, axis=(1,2,3)) / normalizer
            outcomes.append((float(error[source]), float(np.mean(error[targets])), null))
    heldout = np.mean([(o[0],o[1]) for o in outcomes], axis=0)
    null = np.mean([o[2] for o in outcomes], axis=0) if permutations is not None else None
    return heldout, null


def known_answers():
    grid = np.indices((14, 12)).reshape(2,-1).T
    grid = (grid-grid.mean(axis=0))/grid.std(axis=0)
    split = (np.indices((14,12)).sum(axis=0).ravel() % 2).astype(bool)
    congruent = np.stack([grid]*4)
    opposite = congruent * np.array([1,-1,1,-1])[:,None,None]
    matched, _ = score(congruent, grid, split)
    flipped, _ = score(opposite, grid, split)
    assert max(matched) < 1e-5 and flipped[0] < 1e-5 and flipped[1] > 2
    null_score, null = score(congruent, grid, split, permutations=np.array([[1,0]]))
    assert np.array_equal(matched, null_score) and null.item() > 1
    return {"shared_position_error": matched.tolist(), "opposite_position_error": flipped.tolist(),
            "swapped_features_error": null.tolist()}


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    controls = known_answers()
    args.out.mkdir(exist_ok=True)
    grid = np.indices((14,12)).reshape(2,-1).T.astype(float)
    split = (grid.sum(axis=1) % 2).astype(bool)
    positions = (grid-grid.mean(axis=0))/grid.std(axis=0)
    rng = np.random.default_rng(20261201)
    rows, excluded, hashes = [], [], {}
    for rat, arm in ANIMALS.items():
        path = args.archives / f"G{rat}.zip"
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        groups = read_maps(path, rat)
        for date in sorted({day for day, _ in groups}):
            sessions = [groups.get((date, layout), {}) for layout in LAYOUTS]
            cells = [c for c in sorted(sessions[0].keys() & sessions[1].keys())
                     if all(len(s[c]) == 4 for s in sessions)
                     and any(np.any(array >= 1) for s in sessions for array in s[c].values())]
            if len(cells) < 4:
                excluded.append({"rat": rat, "date": date, "reason": "fewer than four complete shared cells", "count": len(cells)})
                continue
            x = np.array([[[s[cell][compartment].ravel() for cell in cells]
                          for compartment in range(1,5)] for s in sessions]).transpose(0,1,3,2)
            valid = np.isfinite(x).all(axis=(0,1,3))
            if np.sum(valid) < len(valid)/2:
                excluded.append({"rat": rat, "date": date, "reason": "under half the grid covered", "count": int(sum(valid))})
                continue
            perms = np.stack([rng.permutation(len(cells)) for _ in range(64)])
            for layout, features in zip(LAYOUTS, x):
                (source, target), null = score(features[:,valid], positions[valid], split[valid], permutations=perms)
                rows.append({"rat": rat, "group": arm, "date": date, "layout": layout,
                             "cells":len(cells),"positions":int(sum(valid)), "source_nmse":float(source),
                             "target_nmse":float(target), "null_nmse":float(np.mean(null)),
                             "null_advantage":float(np.mean(null)-target)})
    assert {r["rat"] for r in rows} == set(ANIMALS)
    summary = []
    for rat, arm in ANIMALS.items():
        for layout in LAYOUTS:
            take = [r for r in rows if r["rat"]==rat and r["layout"]==layout]
            summary.append({"rat":rat, "group":arm, "layout":layout,
                            "paired_days":len(take),
                            **{k:float(np.mean([r[k] for r in take]))
                               for k in ("source_nmse","target_nmse","null_nmse","null_advantage")}})
    table(args.out/"day_scores.csv", rows)
    table(args.out/"rat_scores.csv", summary)
    (args.out/"provenance.json").write_text(json.dumps(
        {"data":"https://hdl.handle.net/11667/99","archive_sha256":hashes, "exclusions":excluded,
         "known_answers":controls,"seed":20261201, "shuffles":64}, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
