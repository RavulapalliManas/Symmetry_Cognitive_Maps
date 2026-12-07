"""Common two-dimensional UMAP per network over all training checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from umap import UMAP
import umap


def fidelity(a, b):
    d = cdist(a, a)
    e = cdist(b, b)
    np.fill_diagonal(d, np.inf)
    np.fill_diagonal(e, np.inf)
    ix = np.argsort(d, axis=1)[:, :5]
    iy = np.argsort(e, axis=1)[:, :5]
    return [np.mean([len(set(p) & set(q)) / 5 for p, q in zip(ix, iy)]),
            trustworthiness(a, b, n_neighbors=5)]


def fit(file, seed):
    with np.load(file) as f:
        ids = np.flatnonzero(f['xyz'][:, 2] == 0)
        xy, views, times = f['xyz'][ids, :2], f['views'][ids], f['step']
        x = f['centers'][:, 1][:, :, ids].mean(3).astype(float)
    x -= x.mean((1, 2), keepdims=True)
    edges = np.where(np.triu(cdist(xy, xy, 'cityblock') == 1))
    stack, indices = [], np.empty(x.shape[:3], int)
    for t, pair in enumerate(x):
        scale = np.median(np.linalg.norm(pair[0, edges[0]] - pair[0, edges[1]], axis=1))
        for i in range(len(xy)):
            indices[t, 0, i] = len(stack)
            stack.append(pair[0, i])
            if np.linalg.norm(pair[1, i] - pair[0, i]) > 1e-5 * scale:
                indices[t, 1, i] = len(stack)
                stack.append(pair[1, i])
            else:
                indices[t, 1, i] = indices[t, 0, i]
    u = UMAP(n_neighbors=20, min_dist=.15, metric='euclidean', random_state=seed,
             n_jobs=1, n_epochs=300).fit_transform(np.array(stack, dtype='f'))[indices]
    pc = PCA(n_components=2, svd_solver='full').fit_transform(x.reshape(-1, x.shape[-1])).reshape(u.shape)
    scores = [[[fidelity(x[t, r], embedding[t, r]) for r in range(2)] for t in range(len(times))]
              for embedding in (u, pc)]
    return dict(points=u.round(4).tolist(), scores=np.round(scores, 5).tolist(), unique=len(stack),
                times=times.tolist(), xy=xy.tolist(), views=np.rint(255 * views).astype(int).tolist(),
                version=umap.__version__)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('weight', type=int)
    args = p.parse_args()
    out = Path('input_umap')
    out.mkdir(exist_ok=True)
    for file in sorted(Path('development_maps').glob(f'*_w{args.weight}_*.npz')):
        for seed in ([42, 93] if file.stem.endswith('_s20') else [42]):
            result = fit(file, seed)
            (out / f'{file.stem}_{seed}.json').write_text(json.dumps(result, separators=(',', ':')))
            print(file.stem, seed, flush=True)
