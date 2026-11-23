"""Training-time series of the class-mean latent code (reliability-weighted energy at lag 9-16 / lag 1) and of the dark
latent/control separation ratio at t = 20, per seed; writes interp_20261122/emergence_table.json (exploratory)."""
import json,os
import numpy as np
os.chdir("/home/manasvenkatasairavulapalli/symm/results/project7/interp_20261122")
def get(w,s,c):
    for sub in ("net","net_mac"):
        f="%s/%s_s%s_c%s.json"%(sub,w,s,c)
        if os.path.exists(f): return json.load(open(f)), f
    return None, None
def relE(d,b):
    pb={r["bin"]:r for r in d["per_bin"]}
    e1,s1=pb[1].get("latent_energy_h"),pb[1].get("split_half_cos")
    e,sh=pb.get(b,{}).get("latent_energy_h"),pb.get(b,{}).get("split_half_cos")
    if None in (e1,s1,e,sh) or s1<=0.3: return np.nan
    return e*max(sh,0)/(e1*s1)
spec=[("compartments_full",[0,1,2],[0,1004,4000,10055,20073,40073,80000]),("cue_delay_10",[0,1,2],[0,1004,4000,10055,20073,40073,80000]),
      ("y3_wall_n1_r1",[20,21,22],[0,1133,4683,12061,31063,49850,80000]),("y3_odour_n1_r1",[20],[0,1133,4683,12061,31063,49850,80000]),("matched_none",[20],[0,1133,4683,12061,31063,49850,80000])]
out={}
for w,seeds,cs in spec:
    print("==",w,"seeds",seeds,"  relE(lag 9-16)/lag1 per seed; dark t20 latent/ctrl ratio per seed")
    for c in cs:
        r9,dr,files=[],[],[]
        for s in seeds:
            d,f=get(w,s,c)
            if d is None: r9.append(np.nan); dr.append(np.nan); continue
            files.append(f)
            r9.append(relE(d,9))
            dk=d["dark"]; a=dk.get("pair_sep_ratio_median",{}).get("20"); b=dk.get("ctrl_sep_ratio_median",{}).get("20")
            dr.append(a/b if a is not None and b else np.nan)
        out.setdefault(w,{})[c]=dict(relE9=r9,dark20_ratio=dr,files=files)
        print("%6d"%c, "relE9", ["%.2f"%x for x in r9], "dark20 lat/ctrl", ["%.2f"%x for x in dr])
json.dump(out,open("emergence_table.json","w"),indent=1)
