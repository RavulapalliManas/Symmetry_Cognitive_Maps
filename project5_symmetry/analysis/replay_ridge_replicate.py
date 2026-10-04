#!/usr/bin/env python3
"""Reviewer check (read-only on networks): run_replay.py ridge decoders on the j1_main replicate networks, with
the held-out WAKING decoded-coverage control run_replay.py lacks.
Per network: 100 train paths fit StandardScaler + Ridge(raw) + Ridge(canonical); 30 held-out paths give true and
decoded waking coverage (raw, domain); 20 offline rollouts (length = waking path length) give offline coverage.
Peak memory: 19,500 x 500 x 8 B = 78 MB for the standardized train states, about 300 MB with sklearn copies.
usage: ridge_check.py <out.csv> <ckpt> [<ckpt> ...]
"""
import sys, csv, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.home() / "symm/repo"))
from project5_symmetry.analysis.run_phase_decoding import canonical
from project5_symmetry.analysis.run_replay import offline_rollout, random_actions
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
from project5_symmetry.analysis.l2l3_replay_theta import split_paths, load_path
from project5_symmetry.environments.hd_encodings import apply_hd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

torch.set_num_threads(4)
CENTRE = np.array([9.5, 9.5])

def ncells(P):
    return len({(int(round(x)), int(round(y))) for x, y in P})

def main():
    out, ckpts = sys.argv[1], sys.argv[2:]
    data_dir = Path.home() / "symm/data/symmetry/s2"
    train_f, test_f = split_paths(data_dir, 100, 30)
    tr = [load_path(f) for f in train_f]; te = [load_path(f) for f in test_f]
    rows = []
    for c in ckpts:
        t0 = time.time()
        ck = torch.load(c, map_location="cpu", weights_only=False)
        hd, seed, k = ck["meta"]["hd_mode"], int(ck["meta"]["seed"]), ck["meta"]["k"]
        model = model_from_checkpoint(ck, torch.device("cpu"))
        def states(paths):
            Hs, Ps = [], []
            with torch.no_grad():
                for obs, act, pos in paths:
                    _, h, _ = model(torch.from_numpy(obs)[None], apply_hd(torch.from_numpy(act), hd)[None])
                    h = h[0].numpy(); Hs.append(h); Ps.append(pos[:h.shape[0]])
            return Hs, Ps
        Htr, Ptr = states(tr); Hte, Pte = states(te)
        H = np.concatenate(Htr); P = np.concatenate(Ptr)
        sc = StandardScaler().fit(H); X = sc.transform(H)
        dec_raw = Ridge(alpha=1.0).fit(X, P.astype(float))
        dec_dom = Ridge(alpha=1.0).fit(X, canonical(P, "c2").astype(float))
        r2_raw_in = r2_score(P, dec_raw.predict(X)); r2_dom_in = r2_score(canonical(P, "c2"), dec_dom.predict(X))
        del X, H
        T = len(Hte[0])
        w = {"true_raw": [], "true_dom": [], "dec_raw": [], "dec_dom": [], "rad_true": [], "rad_dec": []}
        allp, allr, alld = [], [], []
        for h, p in zip(Hte, Pte):
            x = sc.transform(h); pr = dec_raw.predict(x); pdm = dec_dom.predict(x)
            w["true_raw"].append(ncells(p)); w["true_dom"].append(ncells(canonical(p, "c2")))
            w["dec_raw"].append(ncells(pr)); w["dec_dom"].append(ncells(pdm))
            w["rad_true"].append(np.linalg.norm(p - CENTRE, axis=1).mean())
            w["rad_dec"].append(np.linalg.norm(pr - CENTRE, axis=1).mean())
            allp.append(p); allr.append(pr); alld.append(pdm)
        allp = np.concatenate(allp)
        r2_raw = r2_score(allp, np.concatenate(allr)); r2_dom = r2_score(canonical(allp, "c2"), np.concatenate(alld))
        rng = np.random.default_rng(seed)
        Hall = np.concatenate(Hte)
        o = {v + "_" + s: [] for v in ("onehot", "own") for s in ("raw", "dom", "rad")}
        for _ in range(20):
            h0 = torch.from_numpy(Hall[rng.integers(len(Hall))]).float()
            acts = random_actions(T, rng)
            for v in ("onehot", "own"):
                if v == "own" and hd == "full":
                    for s in ("raw", "dom", "rad"): o["own_" + s].append(o["onehot_" + s][-1])
                    continue
                av = acts if v == "onehot" else apply_hd(acts, hd)
                x = sc.transform(offline_rollout(model, h0, av).numpy())
                pr = dec_raw.predict(x)
                o[v + "_raw"].append(ncells(pr)); o[v + "_dom"].append(ncells(dec_dom.predict(x)))
                o[v + "_rad"].append(np.linalg.norm(pr - CENTRE, axis=1).mean())
        row = {"enc": hd, "seed": seed, "k": k, "T": T, "r2_raw_in": r2_raw_in, "r2_dom_in": r2_dom_in,
               "r2_raw_heldout": r2_raw, "r2_dom_heldout": r2_dom}
        row.update({"wake_" + a: float(np.mean(b)) for a, b in w.items()})
        row.update({"wake_" + a + "_sd": float(np.std(b, ddof=1)) for a, b in w.items() if a.startswith("true")})
        row.update({"off_" + a: float(np.mean(b)) for a, b in o.items()})
        rows.append(row)
        print(hd, seed, {a: round(b, 3) if isinstance(b, float) else b for a, b in row.items()}, f"{time.time()-t0:.0f}s", flush=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

if __name__ == "__main__":
    main()
