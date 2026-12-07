"""Independent reconstruction of source-calibrated endpoint rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sensory_train import ARMS, MODALITIES, SEEDS, WORLDS


def verify(root):
    rows=0
    error_gap=0.
    source_gap=0.
    for world in WORLDS:
        a=np.load(root/f"{world}_design.npz")
        y,var=a["goal"],a["goal"].var(0)
        for seed in SEEDS:
            d=pd.read_csv(root/f"{world}_{seed}_1000_transfer.csv")
            assert d.eligible.all()
            for arm in (*ARMS, *("init_"+m for m in MODALITIES), *("reservoir_"+m for m in MODALITIES)):
                chosen=d[d.arm.eq(arm)]
                end=0 if arm.startswith("init_") else 1000
                data=np.load(root/f"{world}_{seed}_{arm}_{end}.npz")
                p,co=data["pred"],data["loss"][:,:,24:]
                g=chosen.gain.iloc[0]
                k=chosen.cal_target.iloc[0]
                assert chosen.gain.nunique()==1 and chosen.cal_target.nunique()==1
                actual=(co[:,0]*g**2-2*g*co[:,1]+co[:,2]).mean()
                source_gap=max(source_gap,abs(actual-k))
                np.testing.assert_allclose(actual,k,atol=2e-11)
                for f,(split,cuts) in enumerate(zip(a["splits"],a["cuts"],strict=True)):
                    train,_,test=np.split(split,cuts)
                    center=y[train].mean(0)
                    for ph in range(1,a["ids"].shape[1]):
                        r=chosen[(chosen.repeat==f)&(chosen.phase==ph)].sort_values("goal")
                        predicted=(1-g)*center+g*p[f,test,ph,:]
                        error=np.square(predicted-y[test]).mean(0)/var
                        error_gap=max(error_gap,float(np.max(np.abs(error-r.target))))
                        np.testing.assert_allclose(r.target,error,atol=2e-11)
                        for j in [24,35,47]:
                            expected=np.corrcoef(p[f,test,ph,j],y[test,j])[0,1]
                            assert abs(expected-r["shape"].iloc[j])<3e-11
                        rows+=len(r)
    assert rows==199680
    return {"independently_rebuilt_final_rows":rows, "largest_target_error_gap":error_gap,
            "largest_source_calibration_gap":source_gap}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.root),indent=2))
