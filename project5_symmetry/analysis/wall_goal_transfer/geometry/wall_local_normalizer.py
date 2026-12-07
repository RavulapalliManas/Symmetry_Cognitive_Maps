"""Rescore observed wall gap contrasts with a single fixed parent scale."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

KEYS = ["layout", "visibility", "seed", "atlas", "method"]
METHODS = ["native", "PCA12", "PC_complement"]


def rescore(path):
    metrics = pd.read_csv(path / "states_geometry.csv")
    p = metrics[metrics.method.isin(METHODS)].copy()
    p["raw_gap"] = p.seam_gap * p.denominator
    g = p.pivot(index=KEYS, columns="arm", values=["raw_gap", "denominator", "seam_gap"])
    out = pd.DataFrame({
        "parent_scaled_raw_gap_delta": (g.raw_gap["block"] - g.raw_gap["permeable"]) / g.denominator["parent"],
        "fractional_within_source_scale_delta": ((g.denominator["block"] - g.denominator["permeable"])
                                                 / g.denominator["parent"]),
        "gap_delta": g.seam_gap["block"] - g.seam_gap["permeable"],
    })
    # The same parent scale applies to all three components of the exact split.
    v = out.parent_scaled_raw_gap_delta.unstack("method")
    np.testing.assert_allclose(v.native, v.PCA12 + v.PC_complement, atol=2e-12)
    out.to_csv(path / "normalizer_robustness.csv")
    group = out.reset_index().groupby(["layout", "visibility", "atlas", "method"])
    print(group.agg(absolute_delta=("parent_scaled_raw_gap_delta", "median"),
                    positives=("parent_scaled_raw_gap_delta", lambda z: (z > 0).sum()),
                    median_denominator_delta=("fractional_within_source_scale_delta", "median")).round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    rescore(p.parse_args().artifacts)
