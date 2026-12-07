"""Parent: five-view prediction loss (MSE of views 1 to 5 from the networks own rollout on true inputs) on 60 bank paths, for every T-A network: void clause of section 64."""
import sys, json, glob
sys.path.insert(0, "/home/manasvenkatasairavulapalli/symm/results/project7/robust_20261124/K/K5/code")
from k5c import *
import torch
from project7_retention.analysis import causal_geometry as cg, retention_l4 as r4
from project7_retention.training import bridge
torch.set_num_threads(4); torch.set_grad_enabled(False)
w, lay = rhc.world_lay(); bk = Bank(light=True); o = bk.o
H = "/home/manasvenkatasairavulapalli/symm/results/project7/horizon_rooms_20261125/runs"
P = slice(0, 60); out = {}
enc = bridge.encode(w, lay, o["st"][P].astype(np.int32), o["ac"][P], rhc.OBS_SEED, 0); v = enc["u8"].astype(np.float32) / 255; act = enc["act"]
for k in ("k5", "k13", "k20"):
    L = []
    for s in range(20, 26):
        core, seed, kind, ck = r4.model_and_inputs(glob.glob(f"{H}/{k}/*/seed_{s}/ckpt_80000.pt")[0], w); core.eval(); HH = core.rnn.cell.hidden_size
        Hc = core._forward_main_trajectory(torch.from_numpy(v[:, :cg.T1]), torch.from_numpy(act), state=torch.rand(60, HH) * .1)
        step, readout = cg.prnn_functions(core); e = []
        for t in range(10, 190, 10):
            a = torch.from_numpy(act[:, t:t + cg.K + 1]); q = cg.rollout(step, readout, Hc[:, t], a, 147).numpy()
            e.append(((q - v[:, t + 1:t + 6]) ** 2).mean((0, 2)))
        L.append(np.mean(e, 0))
    L = np.array(L); out[k] = L; print(k, "loss by view 1..5 (mean over networks)", np.round(L.mean(0), 6).tolist(), "all five %.3e" % L.mean(), "per seed", ["%.2e" % x for x in L.mean(1)], flush=True)
