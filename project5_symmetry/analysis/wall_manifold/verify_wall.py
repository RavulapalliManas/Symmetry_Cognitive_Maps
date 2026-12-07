"""Independent verifying reconstruction of the wall block's source rows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from goal_transfer_checkpoint import XY, cell_id, exact_inputs
from wall_manifold import KEYS
from wall_train import ARMS, LAYOUTS, SEEDS, STAGES, SensoryPredictor, experience


def forecast_projection(predicted, stationary, advanced):
    direction = stationary - advanced
    norm = np.einsum("ij,ij->i", direction, direction)
    valid = norm > 147e-10
    middle = (stationary[valid] + advanced[valid]) / 2
    signed = 2 * np.einsum("ij,ij->i", predicted[valid] - middle, direction[valid])
    return (signed / norm[valid]).mean(), valid.sum()


@torch.inference_mode()
def recount_forecasts(checkpoints, log):
    views, _ = exact_inputs("s1")
    torch.set_num_threads(2)
    checked = 0
    largest = 0.
    for layout, wall_rows in LAYOUTS.items():
        for arm in ARMS:
            for bank, key in enumerate(KEYS):
                x, ids, _, _ = experience(views, layout, arm, np.random.default_rng(key),
                                          length=96, batch=128)
                seq = torch.from_numpy(x)
                x, ids = x[20:-1], ids[20:-1]
                here = XY[ids]
                east = (here[..., 0] == 9) & (x[..., 148] == 1)
                west = (here[..., 0] == 10) & (x[..., 150] == 1)
                keep = (east | west) & (x[..., 147] == 1) & np.isin(here[..., 1], wall_rows)
                heading = np.where(east[keep], 0, 2)
                neighbor = here[keep] + np.column_stack((np.where(heading == 0, 1, -1),
                                                          np.zeros(len(heading), int)))
                stop, go = views[ids[keep], heading], views[cell_id(neighbor), heading]
                total = np.sum(np.square(stop - go), axis=1)
                active = total > 147e-10
                np.testing.assert_allclose(forecast_projection(stop, stop, go), [1., active.sum()])
                np.testing.assert_allclose(forecast_projection(go, stop, go), [-1., active.sum()])
                subset = log[log.layout.eq(layout) & log.arm.eq(arm) & log.bank.eq(bank)
                             & log.method.eq("full") & log.step.isin((0, 600)) & log.seed.gt(0)]
                for row in subset.itertuples():
                    model = SensoryPredictor().eval()
                    weight_file = checkpoints / f"{layout}_{arm}_{row.seed}_{row.step}.pt"
                    model.load_state_dict(torch.load(weight_file, weights_only=True,
                                                      map_location="cpu")["model"])
                    z = model.head(model.states(seq))[20:-1, :, :147].numpy()[keep]
                    actual, n = forecast_projection(z, stop, go)
                    np.testing.assert_allclose(actual, row.stop_preference, atol=1e-7)
                    assert n == row.approaches
                    largest = max(largest, abs(actual - row.stop_preference))
                    checked += 1
    return checked, largest


def recount(checkpoints, out):
    log=pd.read_csv(out/"metrics.csv")
    checked=0
    gap=0.
    a=XY[:,0]
    same=((a[:,None]<=9)==(a[None,:]<=9))
    valid=np.triu((np.abs(XY[:,None]-XY).sum(-1)==1)&same,1)
    ai,bi=np.where(valid)
    for seed in SEEDS:
        all_meta=[]
        for layout,closed_y in LAYOUTS.items():
            for arm in ARMS:
                file=checkpoints/f"{layout}_{arm}_{seed}.json"
                row=json.loads(file.read_text())
                all_meta.append(row["snapshots"])
                k=np.isin(np.arange(1,19),closed_y)
                detour = np.array([1 + 2 * min(abs(y-o) for o in np.flatnonzero(~k))
                                   for y in range(18)])
                for step in (STAGES[0], STAGES[-1]):
                    path=out/f"{layout}_{arm}_{seed}_{step}.npz"
                    with np.load(path) as d:
                        p,q=d["left"],d["right"]
                        np.testing.assert_array_equal(d["solid_seam_length"], detour)
                        states=d["states"]
                    model_rows=log[(log.seed==seed)&log.layout.eq(layout)&log.arm.eq(arm)&
                                   log.method.eq("full")&log.step.eq(step)]
                    for i,z in enumerate(states):
                        base=np.sqrt(np.square(z[ai]-z[bi]).sum(1))
                        across=np.sqrt(np.square(z[p]-z[q]).sum(1))
                        expected=(across[k].mean()-across[~k].mean())/np.median(base)
                        rho=np.corrcoef(rankdata(across),rankdata(detour))[0,1]
                        vals=model_rows[model_rows.bank.eq(i)][["seam_gap","seam_rho"]].iloc[0]
                        np.testing.assert_allclose(vals,[expected,rho],atol=1e-13)
                        gap=max(gap,abs(vals.seam_gap-expected),abs(vals.seam_rho-rho))
                        checked+=1
        for j,_ in enumerate(STAGES):
            reference=all_meta[0][j]
            for run in all_meta:
                assert run[j]["action_hash"]==reference["action_hash"]
                assert run[j]["initial"]==reference["initial"]
        assert all_meta[0][-1]["weights"]==all_meta[4][-1]["weights"]
    forecast_rows, forecast_gap = recount_forecasts(checkpoints, log)
    return dict(endpoint_native_metric_rows=checked, largest_gap=float(gap),
                endpoint_forecast_rows=forecast_rows, largest_forecast_gap=float(forecast_gap),
                all_parent_and_motion_tapes_verified=True,
                duplicate_open_arms_equal=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    print(json.dumps(recount(a.checkpoints,a.out),indent=2))
