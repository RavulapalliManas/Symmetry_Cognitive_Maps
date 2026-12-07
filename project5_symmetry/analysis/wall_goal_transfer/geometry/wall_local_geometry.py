"""Fixed-history wall geometry from independent trajectory banks and matched atlases."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from goal_transfer_checkpoint import N, XY, exact_inputs
from source_manifold import nonlinear
from wall_manifold import geometry, mean_states
from wall_train import LAYOUTS, SEEDS, SensoryPredictor, experience, model_hash

PAIR = {"invisible": ("open", "transparent"), "visible": ("marker", "solid")}
BANKS = (158803401, 158803549, 158803613)
ANCHORS = {"source": XY[:, 0] <= 9, "bilateral": XY.sum(axis=1) % 2 == 0}
METHODS = ("native", "PCA12", "PC_complement", "diffusion", "Isomap")


def replay_bank(views, layout, blocking, key):
    sensory, ids, hit, tape = experience(
        views, layout, blocking, np.random.default_rng(key), length=96, batch=128
    )
    assert hit.sum() > 0 and np.all(sensory[hit, 147] == 1)
    sensory[hit, 147] = 0
    coverage = np.bincount(ids[20:-1].ravel(), minlength=N)
    digest = sha256(sensory.tobytes() + ids.tobytes()).hexdigest()
    assert coverage.min() > 0
    return sensory, ids[20:-1], {"key": key, "digest": digest, "action_tape": tape,
                                  "min_coverage": int(coverage.min()), "dimensions": sensory.shape}


@torch.inference_mode()
def states(snapshot, banks):
    model = SensoryPredictor().eval()
    model.load_state_dict(snapshot["model"])
    assert model_hash(model) == snapshot["weights"]
    return np.stack([mean_states(model.states(torch.from_numpy(x))[20:-1].numpy(), i)
                     for x, i, _ in banks])


def principal_projection(x):
    _, _, basis = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return basis[:12].T


def splitproducts(a, b, u, v):
    return np.einsum("ij,ij->i", b[u] - b[v], a[u] - a[v])


def summarize(seam, closed, detour):
    gap = seam[closed].mean() - seam[~closed].mean()
    rank = 0. if np.ptp(seam) < 1e-10 else spearmanr(detour, seam).statistic
    return float(gap), float(rank)


def estimates(z, reference, atlas, geom):
    left, right, closed, detour, u, v, *_ = geom
    same_left = XY[u, 0] <= 9
    a, b = u[same_left], v[same_left]
    x, y, w = z
    r = reference[atlas]
    basis = principal_projection(r)
    y_pc, w_pc = (y - r.mean(axis=0)) @ basis, (w - r.mean(axis=0)) @ basis
    y_rest, w_rest = y - y_pc @ basis.T, w - w_pc @ basis.T
    native_scale = splitproducts(y, w, a, b).mean()
    assert native_scale > 1e-12
    qs = np.concatenate([y, w])
    anchors = x[atlas]
    native_nearest = cdist(qs, anchors).min(axis=1)
    dd = cdist(anchors, anchors)
    np.fill_diagonal(dd, np.inf)
    scale = max(np.median(dd.min(axis=1)), 1e-13)
    common = {
        "source_nearest_relative": float(np.median(native_nearest.reshape(2, N)[:, XY[:, 0] <= 9]) / scale),
        "target_nearest_relative": float(np.median(native_nearest.reshape(2, N)[:, XY[:, 0] > 9]) / scale),
    }
    result = []
    seams = {}
    for name in METHODS:
        n = 1
        status = "ok"
        if name == "native":
            q0, q1 = y, w
        elif name == "PCA12":
            q0, q1 = y_pc, w_pc
        elif name == "PC_complement":
            q0, q1 = y_rest, w_rest
        else:
            fit, n, status = nonlinear(anchors, qs, name, k=12)
            if fit is None:
                result.append(dict(method=name, status=status, components=n, **common))
                continue
            q0, q1 = np.split(fit[1], 2)
        norm = native_scale if name in ("native", "PCA12", "PC_complement") else splitproducts(q0, q1, a, b).mean()
        if norm <= 1e-12 or not np.isfinite(norm):
            result.append(dict(method=name, status="small_or_negative_normalizer", components=n, **common))
            continue
        seam = splitproducts(q0, q1, left, right) / norm
        gap, rank = summarize(seam, closed, detour)
        assert np.isfinite([gap, rank, *seam]).all()
        seams[name] = seam
        result.append(dict(method=name, status=status, components=n, denominator=float(norm),
                           seam_gap=gap, seam_rank=rank, **common))
    np.testing.assert_allclose(seams["native"], seams["PCA12"] + seams["PC_complement"], 
                               atol=2e-12, rtol=0)
    return result, seams


def known_answers():
    flat = XY.astype(float)
    rows = []
    for layout in LAYOUTS:
        geom = geometry(layout)
        left, right, blocked, _, *_ = geom
        w = cdist(XY, XY, "cityblock") == 1
        w[left[blocked], right[blocked]] = False
        w[right[blocked], left[blocked]] = False
        g = shortest_path(w.astype(float), directed=False, unweighted=True)
        code = g[:, np.arange(0, N, 19)]
        for kind, value in (("flat", flat), ("geodesic", code)):
            z = np.stack([value] * 3)
            for atlas, mask in ANCHORS.items():
                metric, _ = estimates(z, value, mask, geom)
                for row in metric:
                    if row["status"] != "ok":
                        good = False
                    elif kind == "flat":
                        good = abs(row["seam_gap"]) <= .3 and abs(row["seam_rank"]) <= .25
                    else:
                        good = row["seam_gap"] >= .4 and row["seam_rank"] >= .70
                    rows.append(dict(layout=layout, atlas=atlas, plant=kind, passes=bool(good), **row))
    for r in rows:
        if r["method"] == "native":
            assert r["passes"], r
        if r["plant"] == "flat" and r["method"] in ("native", "PCA12", "PC_complement"):
            np.testing.assert_allclose([r["seam_gap"], r["seam_rank"]], 0, atol=1e-12)
    return rows


def fit_summary(path):
    table = pd.read_csv(path)
    paired = []
    index = ["layout", "visibility", "seed", "atlas", "method"]
    _, first, second = None, "block", "permeable"
    for vals, t in table.groupby(index):
        lookup = t[t.step.eq(600)].set_index("arm")
        row = dict(zip(index, vals, strict=True))
        row["block_status"] = lookup.loc[first, "status"]
        row["permeable_status"] = lookup.loc[second, "status"]
        row["blocked_checkpoint_target_support"] = lookup.loc[first, "target_nearest_relative"]
        row["permeable_checkpoint_target_support"] = lookup.loc[second, "target_nearest_relative"]
        for measure in ("seam_gap", "seam_rank"):
            row[f"delta_{measure}"] = lookup.loc[first, measure] - lookup.loc[second, measure]
        paired.append(row)
    pp = pd.DataFrame(paired)
    pp.to_csv(path.with_name("paired.csv"), index=False)
    metrics = []
    for vals, t in pp.groupby(["layout", "visibility", "atlas", "method"]):
        row = dict(zip(["layout", "visibility", "atlas", "method"], vals, strict=True))
        row.update(complete=int(t.delta_seam_gap.notna().sum()), possible=len(t))
        for measure in ("delta_seam_gap", "delta_seam_rank"):
            row[measure] = float(t[measure].median()) if t[measure].notna().any() else None
            row[f"{measure}_positive"] = int((t[measure] > 0).sum())
        row["block_target_support"] = float(t["blocked_checkpoint_target_support"].median())
        row["permeable_target_support"] = float(t["permeable_checkpoint_target_support"].median())
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(path.with_name("summary.csv"), index=False)
    return pp


def run(root, out):
    out.mkdir(exist_ok=True)
    (out / "plants.json").write_text(json.dumps(known_answers(), indent=2) + "\n")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    views, _ = exact_inputs("s1")
    rows, edges, bank_info = [], [], []
    for layout, (visibility, (permeable, blocking)) in product(LAYOUTS, PAIR.items()):
        banks = [replay_bank(views, layout, blocking, k) for k in BANKS]
        bank_info.extend(dict(layout=layout, visibility=visibility, **info) for _, _, info in banks)
        geom = geometry(layout)
        for seed in SEEDS:
            saved = {name: torch.load(root / f"{layout}_{name}_{seed}_{step}.pt",
                                      map_location="cpu", weights_only=True)
                     for name, step in [(permeable, 600), (blocking, 600)]}
            init = [torch.load(root / f"{layout}_{name}_{seed}_0.pt",
                               map_location="cpu", weights_only=True)
                    for name in (permeable, blocking)]
            assert init[0]["weights"] == init[1]["weights"] == saved[permeable]["initial"] == saved[blocking]["initial"]
            for a, b in zip(init[0]["model"].values(), init[1]["model"].values(), strict=True):
                assert torch.equal(a, b)
            parent = states(init[0], banks)
            for label, snapshot in (("parent", init[0]), ("permeable", saved[permeable]), ("block", saved[blocking])):
                z = parent if label == "parent" else states(snapshot, banks)
                for atlas, mask in ANCHORS.items():
                    assert mask.sum() == 162
                    metric, seam = estimates(z, parent[0], mask, geom)
                    key = dict(layout=layout, visibility=visibility, seed=seed, arm=label,
                               stage=permeable if label == "permeable" else blocking if label == "block" else "parent",
                               step=0 if label == "parent" else 600, atlas=atlas, weight_hash=snapshot["weights"])
                    rows.extend(dict(**key, **item) for item in metric)
                    edges.extend(dict(**key, method=name, y=iy, value=float(d), blocked=bool(c), detour=int(t))
                                 for name, ds in seam.items()
                                 for iy, (d, c, t) in enumerate(zip(ds, geom[2], geom[3], strict=True), start=1))
            print(layout, visibility, seed, flush=True)
    path = out / "states_geometry.csv"
    d = pd.DataFrame(rows)
    assert d.shape[0] == 960 and not d.duplicated(["layout", "visibility", "seed", "arm", "atlas", "method"]).any()
    d.to_csv(path, index=False)
    pd.DataFrame(edges).to_csv(out / "seam_edges.csv", index=False)
    (out / "probe_banks.json").write_text(json.dumps(bank_info, indent=2) + "\n")
    pp = fit_summary(path)
    # Independent aggregate check against the stored normalized edge rows.
    e = pd.DataFrame(edges)
    u = e.groupby(["layout", "visibility", "seed", "arm", "atlas", "method", "blocked"]).value.mean()
    z = u.xs(True, level="blocked") - u.xs(False, level="blocked")
    measured = d[d.status.eq("ok")].set_index(z.index.names).seam_gap
    np.testing.assert_allclose(z.sort_index(), measured.sort_index(), atol=2e-12)
    assert len(pp) == 320
    print("Validated 960 keyed atlas/arm/method cases and reconstructed the seam gaps.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("out", type=Path)
    p = parser.parse_args()
    run(p.checkpoints, p.out)
