"""Prepare paired legal paths in the existing translated-room renderer.

The controlled curriculum uses a common entry, an interior walk, and a matched
exit query. Only an initial and a future sensory observation distinguish the
rooms on each pair. Room and position labels are scorer metadata.
"""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from project7_retention.pomdp import layouts

LAGS = (0, 4, 8, 16, 32)
ANCHOR = LAGS[-1]
STOP = 3
MAX_STEPS = 96
SCENES = {"train": {}, "development": {"walls":"natural","scene_seed":16366},
          "confirmation": {"walls":"natural","scene_seed":16396}}


@dataclass
class PairedBatch:
    x: np.ndarray               # pair, room, time, input
    target: np.ndarray          # pair, room, time, next view
    valid: np.ndarray           # pair, time
    query: np.ndarray           # pair, time index of held-out forecast
    cell: np.ndarray            # pair, canonical cell at ANCHOR
    trajectory: np.ndarray      # pair, padded actions, for provenance


def digest(*arrays):
    check = sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        check.update(str((array.shape, array.dtype)).encode())
        check.update(array.tobytes())
    return check.hexdigest()


class TwinRooms:
    """Fixed deterministic dynamics, with independent symmetry-tied held-out textures."""

    def __init__(self, side=6, contrast=32):
        self.world = layouts.make("rooms_contrast", side=side, contrast=contrast, **layouts.CORRECTED)
        neutral = layouts.make("rooms_contrast", side=side, contrast=0, **layouts.CORRECTED)
        self.nxt = self.world.deterministic_next()
        if self.nxt is None or self.world.actions != ("left", "right", "forward", "stop"):
            raise ValueError("paired task requires the existing deterministic action table")
        np.testing.assert_array_equal(self.world.pose, neutral.pose)
        np.testing.assert_array_equal(self.nxt, neutral.deterministic_next())
        self.views = self.world.channels["vision"].mean().astype(np.float32)
        self.neutral = neutral.channels["vision"].mean().astype(np.float32)
        self.pose = self.world.pose
        self.twin = layouts.contrast_twin(self.world)
        room = self.world.latents["room"].label
        side_label = self.world.latents["side"].label
        valid = (side_label == 0) & (self.twin >= 0)
        rows = np.flatnonzero(valid)
        valid[rows] &= self.twin[self.twin[rows]] == rows
        self.equal = np.zeros(len(valid), dtype=bool)
        self.equal[valid] = np.all(self.views[valid] == self.views[self.twin[valid]], axis=1)
        # Exclude differences in physical geometry and heading from the cue.
        self.signal = valid & ~self.equal
        self.signal[valid] &= np.all(self.neutral[valid] == self.neutral[self.twin[valid]], axis=1)
        self.edges = {}
        for here in np.flatnonzero(valid):
            outgoing = {}
            for ac, there in enumerate(self.nxt[:, here]):
                if valid[there] and self.nxt[ac, self.twin[here]] == self.twin[there]:
                    outgoing[ac] = int(there)
            self.edges[int(here)] = outgoing
        interior = (room == 0) & self.equal
        self.inside = {int(p): {a: q for a, q in self.edges[p].items() if interior[q]}
                       for p in np.flatnonzero(interior)}
        grouped = {}
        for state in self.inside:
            grouped.setdefault(tuple(self.pose[state, :2]), []).append(state)
        self.xy = np.asarray(sorted(grouped))
        if len(self.xy) != side**2 or any(len(grouped[tuple(x)]) != 4 for x in self.xy):
            raise ValueError("the paired task lacks complete matched room coverage")
        self.by_cell = [grouped[tuple(x)] for x in self.xy]
        self.entry, self.prefix, self.routes, self.exits = self.find_routes()
        self.scene_views = {"train": (self.views,self.neutral)}
        for scene, options in SCENES.items():
            if scene == "train":
                continue
            real = layouts.make("rooms_contrast",side=side,contrast=contrast,**layouts.CORRECTED,**options)
            blank = layouts.make("rooms_contrast",side=side,contrast=0,**layouts.CORRECTED,**options)
            for rendered in (real,blank):
                np.testing.assert_array_equal(rendered.pose,self.pose)
                np.testing.assert_array_equal(rendered.deterministic_next(),self.nxt)
            self.scene_views[scene] = tuple(v.channels["vision"].mean().astype(np.float32)
                                            for v in (real,blank))
        self.spec_hash = sha256((self.world.spec_hash()+digest(
            *(v for pair in self.scene_views.values() for v in pair))).encode()).hexdigest()

    @staticmethod
    def shortest(edges, origin, admissible, goal):
        queue = deque([(origin, ())])
        seen = {origin}
        while queue:
            here, actions = queue.popleft()
            if goal(here):
                return actions
            for act, there in edges[here].items():
                if there not in seen and admissible(there):
                    seen.add(there)
                    queue.append((there, actions + (act,)))
        return None

    def find_routes(self):
        silent = lambda p: bool(self.equal[p])
        prefixes = []
        for cue in np.flatnonzero(self.signal):
            path = self.shortest(self.edges, int(cue), silent, self.inside.__contains__)
            if path:
                prefixes.append((len(path), int(cue), path))
        if not prefixes:
            raise ValueError("no matched entry can follow an informative renderer cue")
        span, entry, prefix = min(prefixes)
        pivot = entry
        for ac in prefix:
            pivot = self.edges[pivot][ac]
        exits = {pose: self.shortest(self.edges, pose,
                    lambda p: self.equal[p] or self.signal[p], lambda p: bool(self.signal[p]))
                 for pose in self.inside}
        # Precompute the shortest equal-input route between every pair of room poses.
        routes = {(p,q):self.shortest(self.inside, p, self.inside.__contains__, lambda k: k == q)
                  for p in self.inside for q in self.inside}
        if any(v is None for v in (*routes.values(),*exits.values())):
            raise ValueError("paired room routes are disconnected or cannot reach a reveal")
        reach = max(len(routes[pivot,p]) for p in self.inside)
        if span + reach >= ANCHOR or ANCHOR + max(map(len,exits.values())) >= MAX_STEPS:
            raise ValueError("paired routes do not fit the fixed cue and forecast window")
        return entry,prefix,routes,exits

    def _make_path(self, rng, cell):
        at = self.entry
        actions = list(self.prefix)
        for ac in actions:
            at = self.edges[at][ac]
        end = int(rng.choice(self.by_cell[cell]))
        while len(actions) < ANCHOR:
            # Leave sufficient time to reach the preselected probe cell and heading.
            allowed = [(a,q) for a,q in self.inside[at].items()
                       if len(self.routes[q,end]) <= ANCHOR-len(actions)-1]
            if not allowed:
                raise RuntimeError("route feasibility invariant failed")
            act,at = allowed[int(rng.integers(len(allowed)))]
            actions.append(act)
        if at != end:
            raise RuntimeError("the paired walk missed its prespecified probe pose")
        actions.extend(self.exits[end])
        path = [self.entry]
        for ac in actions:
            path.append(self.edges[path[-1]][ac])
        return np.asarray(path), np.asarray(actions)

    def batch(self, rng, cells, scene, *, control="intact"):
        if len(cells) > 32:
            raise ValueError("limit each materialized batch to 32 pairs")
        views,neutral = self.scene_views[scene]
        count = len(cells)
        x = np.zeros((count,2,MAX_STEPS,152),np.float32)
        target = np.zeros((count,2,MAX_STEPS,147),np.float32)
        valid = np.zeros((count,MAX_STEPS),bool)
        query = np.empty(count,dtype=int)
        tapes = np.full((count,MAX_STEPS),-1,dtype=np.int16)
        for i,cell in enumerate(cells):
            path,act = self._make_path(rng,int(cell))
            pair = np.stack((path,self.twin[path]))
            n = len(act)
            np.testing.assert_array_equal(self.nxt[act,pair[:,:-1]],pair[:,1:])
            obs = views[pair]
            np.testing.assert_array_equal(obs[0,1:-1],obs[1,1:-1])
            if np.array_equal(obs[0,0],obs[1,0]) or np.array_equal(obs[0,-1],obs[1,-1]):
                raise ValueError("both the anchor cue and the forecast reveal must identify the room")
            np.testing.assert_array_equal(self.pose[pair[0],2],self.pose[pair[1],2])
            x[i,:,:n,:147] = obs[:,:-1]
            x[i,:,:n,147] = act == 2
            x[i,:,:n,148:] = np.eye(4,dtype=np.float32)[self.pose[pair[:,:-1],2]]
            target[i,:,:n] = obs[:,1:]
            if control == "ambiguous":
                # Remove only the landmark via the verified neutral renderer.
                cue = neutral[pair[:,0]]
                np.testing.assert_array_equal(cue[0],cue[1])
                x[i,:,0,:147] = cue
                np.testing.assert_array_equal(x[i,0],x[i,1])
            elif control == "swapped":
                x[i,:,0,:147] = x[i,::-1,0,:147].copy()
            elif control != "intact":
                raise ValueError(f"unknown control {control}")
            np.testing.assert_array_equal(x[i,0,1:n],x[i,1,1:n])
            valid[i,:n] = True
            tapes[i,:n] = act
            query[i] = n-1
        return PairedBatch(x,target,valid,query,np.asarray(cells),tapes)
