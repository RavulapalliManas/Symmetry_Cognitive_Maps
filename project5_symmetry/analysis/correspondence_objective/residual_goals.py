"""Section 153: teacher-orthogonal goal transfer on native states."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from correspondence_replication import SEEDS, fixed_fit
from correspondence_score import transfer
from correspondence_train import ARMS, WORLDS, target_tables
from summarize_correspondence import paired


def main(root, out):
    out.mkdir(exist_ok=True)
    rows, summary = [], {}
    for world in WORLDS:
        spec=dict(np.load(root/f"{world}_design.npz"))
        y=spec["goal"]
        native=target_tables(world)["shared"][spec["ids"][:,0]].astype(np.float64)
        # Reconstruct the exact float32 teacher functions used by the training code.
        basis=np.c_[np.ones(len(y)),native]
        coef=np.linalg.lstsq(basis,y,rcond=None)[0]
        z=y-basis@coef
        assert np.max(np.abs(basis.T@z))<1e-12
        np.testing.assert_allclose(z.mean(0),0.,atol=1e-14)
        mirrored=z[spec["mirror"]]
        np.testing.assert_allclose(basis.T@mirrored,0.,atol=2e-6)
        frac=z.var(0)/y.var(0)
        spec["goal"]=z
        np.savez_compressed(out/f"{world}_residual_design.npz",**spec,variance_fraction=frac)
        summary[world]={"median_fraction":float(np.median(frac[24:]))}
        case_rows=[]
        for seed in SEEDS:
            models={}
            for arm in (*ARMS,"reservoir"):
                name=f"{world}_{seed}_{1000}_{arm}.npz" if arm!="reservoir" else f"{world}_{seed}_reservoir.npz"
                state=np.load(root/name)["arrays"][1:4]
                models[arm]=fixed_fit(state,spec)
            case_rows.extend(transfer(world,seed,1000,spec,models,pooled=True))
        row=pd.DataFrame(case_rows)
        rows.append(row)
        odd=row[row["eval"]&row.phase.mod(2).eq(1)]
        tab=odd.groupby(["seed","arm"])[["target_raw","source_raw","shape","source_shape","cal_target"]].mean()
        wide=tab.unstack()
        summary[world]["calibration_eligible_blocks"]=int(odd.groupby("seed").eligible.all().sum())
        summary[world]["worst_common_calibration_loss"]=float(tab.cal_target.max())
        summary[world]["medians"]=tab.groupby(level="arm").median().to_dict(orient="index")
        for control in ("sensory","reflected","reservoir"):
            summary[world][f"raw_{control}"]=paired(wide["shape"]["shared"],wide["shape"][control])
    pd.concat(rows).to_csv(out/"residual_rows.csv",index=False)
    (out/"residual.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    main(args.root,args.out)
