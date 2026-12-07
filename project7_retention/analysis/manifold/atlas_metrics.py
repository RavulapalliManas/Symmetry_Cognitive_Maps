"""Finite-grid geometry of saved high-dimensional, matched activity charts."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr


def lattice(xyz):
    d = cdist(xyz[:, :2], xyz[:, :2], metric="cityblock")
    edges = (d == 1) & (xyz[:, 2, None] == xyz[None, :, 2])
    lookup = {tuple(x):i for i,x in enumerate(xyz)}
    ends = []
    for p in xyz:
        pair = []
        for axis in range(2):
            dx = np.eye(3, dtype=int)[axis]
            pair.append([lookup.get(tuple(p-dx),lookup[tuple(p)]),
                         lookup.get(tuple(p+dx),lookup[tuple(p)])])
        ends.append(pair)
    return edges, np.array(ends)


def finite_planes(chart, ends):
    derivatives = chart[ends[:, :, 1]] - chart[ends[:, :, 0]]
    return np.linalg.qr(derivatives.transpose(0, 2, 1), mode="reduced")[0]


def overlap(p, q):
    return np.square(p.transpose(0, 2, 1) @ q).sum((1,2))/2


def analyze(m, xyz, views):
    # Independent folds, two rooms, poses, units. Score with float64 even for nearly coincident sheets.
    m = m.astype(float)
    edges, ends = lattice(xyz)
    i,j = np.where(np.triu(edges))
    differences = m[:,1] - m[:,0]
    signal = (differences[0] * differences[1]).sum(-1)
    e = m[:,:,i]-m[:,:,j]
    edge2 = (e[0]*e[1]).sum(-1).mean()
    total = signal.mean()
    gap = np.sqrt(max(0,total)/edge2)
    coords = (xyz[:,:2].sum(1)%2).astype(bool)
    err = 0.0
    for subset in (coords,~coords):
        pred = differences[:,~subset].mean(1)
        residual = differences[:,subset]-pred[:,None]
        err += (residual[0]*residual[1]).sum(-1).mean()/2
    norm = m.mean(1)
    local = [finite_planes(z, ends) for z in norm]
    planes_a, planes_b = finite_planes(m[0,0], ends), finite_planes(m[1,1], ends)
    cross_tan = overlap(planes_a,planes_b)
    rng = np.random.default_rng(7301)
    shuffled = np.arange(len(xyz))
    for h in range(4):
        mask = xyz[:,2]==h
        shuffled[mask] = rng.permutation(shuffled[mask])
    tangent_null = overlap(planes_a, planes_b[shuffled])
    # Independent differential-plane estimate vs room displacement in the other path fold.
    proj2 = np.mean([np.square(np.einsum("pu,pud->pd", differences[1-f], local[f])).sum(1).mean()
                     for f in (0,1)])
    direct2 = np.square(differences).sum(-1).mean()
    stats = {k:[] for k in ("shape","within_shape","shuffle_shape","physical_rho","image_rho",
                              "image_physical_rho","near","image_near","chance_near")}
    for h in range(4):
        idx = np.where(xyz[:,2]==h)[0]
        geo = pdist(xyz[idx,:2], metric="cityblock")
        retinal = pdist(views[idx])
        d_a = pdist(m[0,0,idx])
        d_b = pdist(m[1,1,idx])
        for k,x,y in (("shape",d_a,d_b),("within_shape",d_a,pdist(m[1,0,idx])),
                      ("shuffle_shape",d_a,pdist(m[1,1,shuffled[idx]])),
                      ("physical_rho",d_a,geo),("image_rho",d_a,retinal),
                      ("image_physical_rho",retinal,geo)):
            stats[k].append(spearmanr(x,y).statistic)
        adj = edges[np.ix_(idx,idx)]
        for k,dist in (("near",cdist(m[0,0,idx],m[1,0,idx])),("image_near",cdist(views[idx],views[idx]))):
            np.fill_diagonal(dist,np.inf)
            # Fraction of other locations at minimum distance that share a physical edge.
            ties = np.isclose(dist,dist.min(1,keepdims=True),rtol=1e-10,atol=1e-12)
            stats[k].append(((ties*adj).sum(1)/ties.sum(1)).mean())
        stats["chance_near"].append(adj.sum(1).mean()/(len(idx)-1))
    return dict(gap_edges=gap,edge_rms=np.sqrt(edge2),gap_sq=total,
                translation_cv=1-err/total if total>0 else np.nan,
                tangent_fraction=proj2/direct2 if direct2>0 else np.nan,
                tangent_match=cross_tan.mean(),tangent_shuffle=tangent_null.mean(),
                **{k:np.mean(v) for k,v in stats.items()})


def checks(xyz, views):
    rng = np.random.default_rng(23)
    x = np.pad(xyz.astype(float), ((0,0),(0,2)))
    y = x.copy()
    y[:,3] = 2.
    for side, expected in ((y,2.),(x,0.)):
        m = np.stack([np.stack([x,side])]*2)
        r = analyze(m,xyz,views)
        assert abs(r["gap_edges"]-expected)<1e-9 and abs(r["tangent_match"]-1)<1e-9
        if expected:
            assert abs(r["translation_cv"]-1)<1e-9 and r["tangent_fraction"]<1e-9
    y[:,3] = 2*(2*(xyz[:,:2].sum(1)%2)-1)
    assert analyze(np.stack([np.stack([x,y])]*2), xyz, views)["translation_cv"] < 0
    z = x @ np.linalg.qr(rng.normal(size=(5,5)))[0]
    assert np.allclose(pdist(x),pdist(z))
    assert np.mean(overlap(finite_planes(x,lattice(xyz)[1]),finite_planes(z,lattice(xyz)[1]))) < .95


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    paths = np.load(args.source/"paths.npz")
    xyz, views = paths["xyz"], paths["views"]
    checks(xyz,views)
    rows=[]
    for file in sorted(args.source.glob("m7_*.npz")):
        data = np.load(file)
        _,h,w,s = file.stem.split("_")
        for k,stage in enumerate(data["stages"]):
            r=analyze(data["centers"][k], xyz, views)
            r.update(width=int(h[1:]), room_loss=int(w[1:]), seed=int(s[1:]),stage=stage,
                     path_scatter_edges=np.sqrt(data["within_ss"][k].mean()*6/5)/r["edge_rms"])
            rows.append(r)
    with args.csv.open("w") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
