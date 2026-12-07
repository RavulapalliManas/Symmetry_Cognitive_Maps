"""Reconstruct saved ranks, gap estimates and PC effects from keyed edge values."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

KEYS = ("layout", "visibility", "seed", "arm", "atlas", "method")


def verify(folder):
    def read(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    by_edge = {}
    for row in read("seam_edges.csv"):
        name = tuple(row[k] for k in KEYS)
        edges = by_edge.setdefault(name, [])
        edges.append((int(row["y"]), float(row["value"]), row["blocked"] == "True", int(row["detour"])))
    assert all([y for y, *_ in z] == list(range(1, 19)) for z in by_edge.values())
    by_case = {tuple(r[k] for k in KEYS): r for r in read("states_geometry.csv")}
    assert len(by_case) == 960 and len(by_edge) == 872
    max_error = 0.
    for name, r in by_case.items():
        if r["status"] != "ok":
            assert name not in by_edge and r["status"] == "disconnected"
            continue
        z = by_edge[name]
        gap = (sum(v for _, v, c, _ in z if c) / 14
               - sum(v for _, v, c, _ in z if not c) / 4)
        values, truth = zip(*[(v, g) for _, v, _, g in z], strict=True)
        ranking = 0. if np.ptp(values) < 1e-10 else float(np.corrcoef(rankdata(values), rankdata(truth))[0, 1])
        discrepancy = max(abs(gap - float(r["seam_gap"])), abs(ranking - float(r["seam_rank"])))
        assert discrepancy < 4e-12, name
        max_error = max(max_error, discrepancy)
    by_effect = {}
    for row in read("paired.csv"):
        keys = {k: row[k] for k in KEYS if k != "arm"}
        a, b = [by_case[tuple((keys | {"arm": arm})[k] for k in KEYS)]
                for arm in ("block", "permeable")]
        if a["status"] == b["status"] == "ok":
            for what in ("seam_gap", "seam_rank"):
                assert abs(float(a[what]) - float(b[what]) - float(row[f"delta_{what}"])) < 2e-12
        else:
            assert row["delta_seam_gap"] == "" and row["delta_seam_rank"] == ""
        if row["method"] in ("native", "PCA12", "PC_complement"):
            group = tuple(keys[k] for k in ("layout", "visibility", "seed", "atlas"))
            by_effect.setdefault(group, {})[row["method"]] = float(row["delta_seam_gap"])
    mismatch = max(abs(u["native"] - u["PCA12"] - u["PC_complement"]) for u in by_effect.values())
    assert len(by_effect) == 64 and mismatch < 4e-12
    return {"inferred_cases": len(by_edge), "graph_failures": len(by_case) - len(by_edge),
            "max_rank_or_gap_error": max_error, "decomposition_cases": len(by_effect),
            "max_pc_decomposition_error": mismatch}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    print(json.dumps(verify(p.parse_args().artifacts), indent=2))
