"""Non-square MiniGrid arenas with independent traversable landmark controls.

These environments do not enter the frozen square campaign. A circle is a
staircase approximation on the same square lattice, not continuous geometry.
Peak layout arrays: 20 x 20 x 8 bytes each, plus MiniGrid rendering buffers.
No trajectory bank or model is allocated here.
"""
from __future__ import annotations

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Wall
from minigrid.minigrid_env import MiniGridEnv

SHAPES = ('square','rectangle','circle','l_shape','annulus','two_rooms')
CUES = ('none','repeated','distinct','relocated','sparse','dense','conflict')


class PredictiveArena(MiniGridEnv):
    """Fixed lattice and action semantics; cues never block movement."""

    def __init__(self, shape, cues='distinct'):
        if shape not in SHAPES or cues not in CUES:
            raise ValueError('Unknown geometry or cue condition')
        self.shape_name, self.cue_condition = shape, cues
        x,y = np.indices((20,20))
        inside = (x>=1)&(x<=18)&(y>=1)&(y<=18)
        radius = (x-9.5)**2+(y-9.5)**2
        geometry = {
            'square': inside,
            'rectangle': inside&(y>=5)&(y<=14),
            'circle': inside&(radius<=81),
            'l_shape': inside&~((x>9)&(y>9)),
            'annulus': inside&(radius<=81)&(radius>=16),
            'two_rooms': inside&(y>=3)&(y<=16)&(((x<=8)|(x>=11))|((y>=9)&(y<=10))),
        }
        self.passable = geometry[shape]
        self.markers = self._markers(cues)
        super().__init__(mission_space=MissionSpace(mission_func=lambda:'explore'),
                         width=20,height=20,max_steps=100000,agent_view_size=7)

    def _markers(self, cues):
        if cues=='none':
            return {}
        count = 2 if cues=='sparse' else 8 if cues=='dense' else 4
        radius = 4.5 if cues=='relocated' else 7.
        available = list(map(tuple,np.argwhere(self.passable)))
        markers = {}
        colors = ('red','blue','green','yellow')
        for i,angle in enumerate(np.pi/4+np.arange(count)*2*np.pi/count):
            target = np.array([9.5+radius*np.cos(angle),9.5+radius*np.sin(angle)])
            # Project to distinct legal cells; record actual coordinates, since
            # nonconvex geometry can change landmark placement and exposure.
            point = min(available,key=lambda p:float(np.sum((np.asarray(p)-target)**2)))
            available.remove(point)
            color = colors[(i+(1 if cues=='conflict' else 0))%4]
            if cues in ('sparse','dense'):
                color = colors[i%2]
            markers[point] = 'red' if cues=='repeated' else color
        return markers

    def _gen_grid(self, width, height):
        self.grid = Grid(width,height)
        for x in range(width):
            for y in range(height):
                tile = Floor(self.markers.get((x,y),'grey')) if self.passable[x,y] else Wall()
                self.grid.set(x,y,tile)
        self.agent_pos = np.argwhere(self.passable)[0]
        self.agent_dir = 0
        self.mission = 'explore'
