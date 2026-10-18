"""Geometry and cue contracts. Run on the authorized AWS worker."""
import importlib.util

import numpy as np
import pytest


@pytest.mark.parametrize('shape', ['square','rectangle','circle','l_shape','annulus','two_rooms'])
def test_connected_geometry_and_independent_nonblocking_cues(shape):
    assert importlib.util.find_spec('map_dynamics.predictive_arenas') is not None, 'Arena extension is missing'
    from map_dynamics.predictive_arenas import PredictiveArena
    envs=[PredictiveArena(shape, condition) for condition in
          ('none','repeated','distinct','relocated','sparse','dense','conflict')]
    try:
        for env in envs:
            env.reset(seed=0)
        mask=envs[0].passable
        cells=set(map(tuple,np.argwhere(mask)))
        seen={next(iter(cells))}
        pending=list(seen)
        while pending:
            x,y=pending.pop()
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                destination=(x+dx,y+dy)
                if destination in cells and destination not in seen:
                    seen.add(destination)
                    pending.append(destination)
        assert seen==cells
        assert not mask[0].any() and not mask[-1].any()
        assert not mask[:,0].any() and not mask[:,-1].any()
        for env in envs:
            assert np.array_equal(mask,env.passable)
            assert all(mask[x,y] and env.grid.get(x,y).can_overlap() for x,y in env.markers)
            for x,y in cells:
                env.agent_pos=np.array([x,y])
                env.agent_dir=0
                env.step(2)
                assert tuple(env.agent_pos)==((x+1,y) if mask[x+1,y] else (x,y))
        assert len(envs[0].markers)==0
        assert len(envs[1].markers)==len(envs[2].markers)==len(envs[3].markers)==4
        assert len(set(envs[1].markers.values()))==1
        assert len(set(envs[2].markers.values()))==4
        assert set(envs[2].markers)!=set(envs[3].markers)
        assert len(envs[4].markers)<len(envs[5].markers)
        assert set(envs[4].markers.values())==set(envs[5].markers.values())
        assert set(envs[2].markers)==set(envs[6].markers)
        assert envs[2].markers!=envs[6].markers
    finally:
        for env in envs:
            env.close()
