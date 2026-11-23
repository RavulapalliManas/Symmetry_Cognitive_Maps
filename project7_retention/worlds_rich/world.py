"""pomdp Worlds built from an exported rich-world file (export.py); numpy only, no rearing import.

File location: params name the file by its base name; it is read from $P7_RICH_DIR, else from
~/symm/results/project7/rich_world_20261122/export. `load` checks the file's sha256 against the params.

Trainer world, make_rich (family 'rich_export', an entry of twin_worlds.FAMILIES):
  states      the rearing poses, s = position x 8 + heading; pose (col, row, heading) = (x - x_min, y_max - y, h)
  actions     MiniGrid order ('left', 'right', 'forward', 'stop'), so bridge.paths' random walk (0.15, 0.15, 0.6,
              0.1) applies as in the paper; transition = rearing T[:, FROM_P7[a]]
  start       uniform over poses
  vision      TableChannel, mean = (table - table.min()) x scale with scale = 1 / (table.max() - table.min()), so
              the predicted means lie in [0, 1] (the trainer's sigmoid output; bridge column kind 'float').
              dprime None (default): noise-free views, as rearing's trainer feeds its network (its d' levels
              describe the ideal observer only). dprime d: sigma = scale x step_distance / d, rearing's
              observer noise rule in the rescaled units. At d = 3 the per-column noise SD is about 0.69 against a
              per-column signal SD near 0.1, so the trainer's loss is almost all noise (smoke run, 22 Nov 2026).
              An affine map of the table and the noise leaves every posterior unchanged.
  self_motion efference copy of the action identity, noise-free (senses.self_motion), 4 one-hot input columns
  latents     one binary latent per target: room a or room b over the two rooms' cells, twins = same
              room-frame cell and heading; other states form singleton classes. pose_latents=True adds position
              (base heading) and heading (base position); off by default, because the oracle's value step for
              a 576-value position latent costs more than all targets together.
Head direction is not given: the paired rooms differ in no allocentric signal.

Observer world, observer_world: rearing's Bayes filter (observer.beliefs) written as a World, for the
reproduction test. State (pose, previous action p, displacement code c), s = (pose x 4 + p) x 3 + c, because
rearing's policy depends on the previous action and its self-motion signal on the step that led into the state.
Actions in rearing order; transition (pose, p, c) -a-> (T[pose, a], a, disp[pose, a]); start mu(pose, p) / 3;
policy probs = rearing policy[pose, p, :]. Channels: vision (PoseTableChannel, not predicted) and motion
(MaskedTableChannel: mean (step length of c, turn of p), sigma = self_motion_sd; a NaN observation is "nothing
observed", which is step 0 in rearing). Latent 'pose' (label pose, base p x 3 + c).
Memory: the observer world holds 12 x n_poses states (4,608 poses: 55,296), its four transitions and an
n_poses x 960 table: under 60 MB.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from project7_retention.pomdp.channels import TableChannel
from project7_retention.pomdp.model import Latent, World
from project7_retention.pomdp.senses import self_motion

FAMILY = 'rich_export'
DEFAULT_DIR = '~/symm/results/project7/rich_world_20261122/export'
ACTIONS = ('left', 'right', 'forward', 'stop')
FROM_P7 = np.array([1, 2, 0, 3])            # rearing action (forward 0, left 1, right 2, stay 3) of each p7 action
REARING_ACTIONS = ('forward', 'left', 'right', 'stay')
POSE = 'function_of_pose'
N_DISP = 3                                   # rearing displacement codes: 0 none, 1 straight, 2 diagonal


def locate(file: str) -> Path:
    if Path(file).name != file:
        raise ValueError(f'{file}: params name a file by its base name')
    return Path(os.environ.get('P7_RICH_DIR', DEFAULT_DIR)).expanduser() / file


@lru_cache(maxsize=4)
def _read(path: str) -> tuple:
    raw = Path(path).read_bytes()
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    manifest = json.loads(Path(path).with_suffix('.json').read_text())
    return hashlib.sha256(raw).hexdigest(), arrays, manifest


def load(file: str, sha256: str | None = None) -> dict:
    """The export's arrays and manifest; the file's sha256 must equal `sha256` and the manifest's."""
    digest, arrays, manifest = _read(str(locate(file)))
    for want in (sha256, manifest['npz_sha256']):
        if want is not None and want != digest:
            raise ValueError(f'{file}: sha256 {digest} differs from {want}')
    return dict(arrays, manifest=manifest, sha256=digest)


def scale_of(ex: dict) -> tuple:
    """(lo, scale): the affine map table -> (table - lo) x scale onto [0, 1]."""
    t = ex['table']
    lo, hi = float(t.min()), float(t.max())
    return lo, 1.0 / (hi - lo)


def vision_mean(ex: dict) -> np.ndarray:
    lo, s = scale_of(ex)
    return (ex['table'].astype(np.float64) - lo) * s


def sigma_of(ex: dict, dprime) -> float:
    """rearing's view noise (step distance / d') in the rescaled units; 0 for dprime None (noise-free)."""
    if dprime is None:
        return 0.0
    return scale_of(ex)[1] * ex['manifest']['noise']['step_distance'] / float(dprime)


def target_latent(ex: dict, name: str, nh: int) -> Latent:
    a, b = ex['manifest']['design']['targets'][name]
    room, local = ex['room'].astype(np.int64), ex['local'].astype(np.int64)
    n_pos = len(room)
    pos, h = np.arange(n_pos * nh) // nh, np.arange(n_pos * nh) % nh
    r, l = room[pos], local[pos]
    pair = (r == a) | (r == b)
    width = int(local.max()) + 1
    base = np.where(pair, l * nh + h, width * nh + np.arange(len(pos)))
    label = np.where(r == b, 1, 0)
    return Latent(name, (f'room_{a}', f'room_{b}'), label.astype(np.int64), base.astype(np.int64), POSE,
                  note=f'room {a} or room {b}; twins share the room-frame cell and heading')


def make_rich(file: str, sha256: str, dprime: float | None = None, targets=None, pose_latents: bool = False) -> World:
    ex = load(file, sha256)
    man = ex['manifest']
    nh = int(man['sizes']['n_headings'])
    T, pos = ex['T'].astype(np.int64), ex['positions'].astype(np.int64)
    N = T.shape[0]
    if isinstance(targets, str):                 # pomdp_quantities --param targets=a,b passes a string
        targets = targets.split(',')
    targets = sorted(man['design']['targets']) if targets is None else list(targets)
    s = np.arange(N)
    pose = np.stack([pos[s // nh, 0] - pos[:, 0].min(), pos[:, 1].max() - pos[s // nh, 1], s % nh], axis=1)
    latents = {}
    if pose_latents:
        latents = {'position': Latent('position', tuple(map(tuple, pos.tolist())), s // nh, s % nh, POSE),
                   'heading': Latent('heading', tuple(f'{45 * k}deg' for k in range(nh)), s % nh, s // nh, POSE)}
    latents.update({t: target_latent(ex, t, nh) for t in targets})
    vision = TableChannel('vision', vision_mean(ex), sigma_of(ex, dprime), ('pose', *targets), True)
    return World(name=f'{FAMILY}({file}, dprime={dprime})',
                 params={'family': FAMILY, 'file': file, 'sha256': sha256,
                         'dprime': None if dprime is None else float(dprime),
                         'targets': targets, 'pose_latents': bool(pose_latents)},
                 actions=ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (s, T[:, FROM_P7[a]])), shape=(N, N)) for a in range(4)],
                 start=np.full(N, 1.0 / N), pose=pose, latents=latents, channels={'vision': vision},
                 action_channels={'self_motion': self_motion(4, 0.0)})


def _from_params(**p) -> World:
    return make_rich(**p)


def register() -> None:
    """No-op since 22 Nov 2026: twin_worlds.FAMILIES holds 'rich_export' (lazy entry), so layouts.make and
    bridge.world_from_entry build these worlds directly. Kept so older callers keep working."""
    from project7_retention.pomdp import twin_worlds
    twin_worlds.FAMILIES.setdefault(FAMILY, _from_params)


# ---------------------------------------------------------------- observer world (rearing's filter)
class PoseTableChannel:
    """Gaussian table channel whose mean depends on the state through its pose only: likelihoods are computed
    on the n_poses rows and indexed by state, so the N x D mean is never stored."""

    def __init__(self, name, table, state_pose, sigma, depends_on=('pose',), predicted=False):
        self.name, self.depends_on, self.predicted = name, tuple(depends_on), bool(predicted)
        self._tc = TableChannel(name, table, sigma, depends_on, predicted)
        self.state_pose = np.asarray(state_pose, np.int64)

    def mean(self):
        return self._tc.mean()[self.state_pose]

    def spec(self):
        return b'pose_table' + self._tc.spec() + self.state_pose.tobytes()

    def sample(self, states, rng):
        return self._tc.sample(self.state_pose[states], rng)

    def likelihood(self, obs):
        return self._tc.likelihood(obs)[:, self.state_pose]

    def dprime(self, s0, s1):
        return self._tc.dprime(self.state_pose[s0], self.state_pose[s1])


class MaskedTableChannel(TableChannel):
    """TableChannel where an observation row holding NaN means nothing was observed: likelihood 1 everywhere."""

    def likelihood(self, obs):
        obs = np.asarray(obs, np.float64)
        miss = np.isnan(obs).any(axis=1)
        out = np.ones((len(obs), len(self._row_id)))
        if (~miss).any():
            out[~miss] = super().likelihood(obs[~miss])
        return out

    def spec(self):
        return b'masked' + super().spec()


def observer_world(ex: dict, dprime: float) -> tuple:
    """(World, probs (N, 4)) of rearing's Bayes filter at view noise step_distance / dprime (module docstring)."""
    man = ex['manifest']
    T, disp = ex['T'].astype(np.int64), ex['disp'].astype(np.int64)
    P = T.shape[0]
    N = P * 4 * N_DISP
    s = np.arange(N)
    pose, prev, code = s // (4 * N_DISP), (s // N_DISP) % 4, s % N_DISP
    nxt = [(T[pose, a] * 4 + a) * N_DISP + disp[pose, a] for a in range(4)]
    start = ex['mu_states'][pose, prev] / N_DISP
    motion = np.stack([ex['step_length'][code], ex['turn'].astype(np.float64)[prev]], axis=1)
    channels = {'vision': PoseTableChannel('vision', vision_mean(ex), pose, sigma_of(ex, dprime)),
                'motion': MaskedTableChannel('motion', motion, float(man['noise']['self_motion_sd']), ('pose',), False)}
    pos = ex['positions'].astype(np.int64)
    nh = int(man['sizes']['n_headings'])
    world = World(name=f'rearing_observer(dprime={dprime:g})', params={'family': 'rearing_observer', 'dprime': dprime},
                  actions=REARING_ACTIONS,
                  transition=[sp.csr_matrix((np.ones(N), (s, nxt[a])), shape=(N, N)) for a in range(4)],
                  start=start / start.sum(), pose=np.stack([pos[pose // nh, 0], pos[pose // nh, 1], pose % nh], axis=1),
                  latents={'pose': Latent('pose', tuple(range(P)), pose, prev * N_DISP + code, POSE)},
                  channels=channels)
    return world, ex['policy'][pose, prev, :4]


def reference_inputs(ex: dict, dprime: float) -> tuple:
    """The reference paths as observer-world states and observations: (states (n, V), obs). Views are rearing's
    y = codes + sigma eps mapped by the same affine rescaling; motion at step t >= 1 is the signal of the step
    into t (rearing's u[t - 1]); step 0 has none (NaN)."""
    man = ex['manifest']
    V = int(man['reference']['views'])
    st, ac = ex['ref_states'], ex['ref_actions']
    pose, prev = st[:, :V] // 4, st[:, :V] % 4
    code = np.zeros_like(pose)
    code[:, 1:] = ex['disp'][pose[:, :-1], ac[:, :V - 1]]
    states = (pose * 4 + prev) * N_DISP + code
    lo, k = scale_of(ex)
    sigma = man['noise']['step_distance'] / float(dprime)
    views = (ex['table'].astype(np.float64)[pose] - lo) * k + k * sigma * ex['ref_eps']
    u = np.full((len(st), V, 2), np.nan)
    u[:, 1:, 0] = ex['step_length'][ex['disp'][pose[:, :-1], ac[:, :V - 1]]]
    u[:, 1:, 1] = ex['turn'].astype(np.float64)[ac[:, :V - 1]]
    u[:, 1:] += float(man['noise']['self_motion_sd']) * ex['ref_xi']
    return states, {'vision': views, 'motion': u}
