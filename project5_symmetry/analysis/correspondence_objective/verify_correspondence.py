"""Independently rebuild final errors, gain matching, and specificity from saved predictions."""
import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd


def rebuild(root):
    worst=0.
    rows=0
    fidelity={}
    all_effects=json.loads((root/"effects.json").read_text())
    for world in ("s2","s4"):
        xy=np.load(root/f"{world}_design.npz")
        y,splits,cuts=xy["goal"],xy["splits"],xy["cuts"]
        var=y.var(0)
        summary={}
        for seed in range(961,969):
            case=pd.read_csv(root/f"{world}_{seed}_1000_transfer.csv")
            assert case.eligible.all()
            for arm in ("shared","sensory","reflected","reservoir"):
                name=f"{world}_{seed}_1000_{arm}.npz" if arm!="reservoir" else f"{world}_{seed}_reservoir.npz"
                raw=np.load(root/name)
                z=case[case.arm.eq(arm)]
                coeff=raw["loss"][:,:,24:]
                g=float(z.gain.iloc[0])
                assert g>0 and z.gain.nunique()==1
                common=float(z.cal_target.iloc[0])
                np.testing.assert_allclose((coeff[:,0]*g*g-2*coeff[:,1]*g+coeff[:,2]).mean(),
                                           common,atol=2e-10)
                tmp=[]
                for f,(split,cut) in enumerate(zip(splits,cuts,strict=True)):
                    train,_,test=np.split(split,cut)
                    for phase in range(1,xy["ids"].shape[1]):
                        y_case=z[(z.repeat==f)&(z.phase==phase)].sort_values("goal")
                        p=raw["pred"][f,test,phase]
                        a=(1-g)*y[train].mean(0)+g*p
                        error=np.square(a-y[test]).mean(0)/var
                        dif=float(np.max(np.abs(y_case.target.to_numpy()-error)))
                        worst=max(worst,dif)
                        np.testing.assert_allclose(y_case.target,error,atol=2e-11)
                        for j in (24,35,47):
                            rho=np.corrcoef(p[:,j],y[test,j])[0,1]
                            assert abs(rho-y_case["shape"].iloc[j])<2e-12
                        rows+=len(y_case)
                        if phase%2:
                            tmp.extend(error[24:])
                summary[seed,arm]=fsum(tmp)/len(tmp)
        for control in ("reflected","sensory","reservoir"):
            d=[summary[(seed,control)]-summary[(seed,"shared")] for seed in range(961,969)]
            expected=all_effects[world][control]["target"]
            np.testing.assert_allclose(d,expected["deltas"],atol=2e-11)
        fidelity[world]=dict(
            max_absolute_source_gap=float(pd.read_csv(root/"source_gates.csv").query(
                'world==@world and step==1000').max_gap.max()))
    return dict(rebuilt_final_outcome_rows=rows,max_error_discrepancy=worst,source=fidelity)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps(rebuild(a.root),indent=2))
