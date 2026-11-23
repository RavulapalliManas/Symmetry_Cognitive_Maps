"""Oracle predictive value of the latent (value_V) at the latch anchors, read from existing latch oracle files; writes
interp_20261122/value_reference.json (exploratory, read only)."""
import numpy as np, json
R="/home/manasvenkatasairavulapalli/symm/results/project7/weights_20261121/latch"
src={"rooms_translation":R+"/table/oracle_all_rooms_translation.npz","cue_delay_10":R+"/table/oracle_all_cue_delay_10.npz",
"compartments_full":R+"/table/oracle_all_compartments_full.npz","y3_wall_n1_r1":R+"/table/oracle_all_y3_wall_n1_r1.npz",
"y3_odour_n1_r1":R+"/table/oracle_all_y3_odour_n1_r1.npz","y3_vision_patch":R+"/table/oracle_all_y3_vision_patch.npz",
"matched_none":R+"/m6/oracle_all_matched_none.npz"}
out={}
for k,f in src.items():
    z=np.load(f); V=z["value_V"]; lag=z["value_lag"]
    out[k]=dict(file=f,n=int(len(V)),V_mean=float(V.mean()),V_median=float(np.median(V)),V_p90=float(np.quantile(V,0.9)),
               V_mean_lag1_4=float(V[(lag>=1)&(lag<=4)].mean()),V_mean_lag5_16=float(V[(lag>=5)&(lag<=16)].mean()) if ((lag>=5)&(lag<=16)).any() else None)
    print(k, {a:(round(b,7) if isinstance(b,float) else b) for a,b in out[k].items() if a!="file"})
json.dump(out,open("/home/manasvenkatasairavulapalli/symm/results/project7/interp_20261122/value_reference.json","x"),indent=1)
