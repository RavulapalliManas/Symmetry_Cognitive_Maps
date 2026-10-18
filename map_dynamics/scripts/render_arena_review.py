"""Render the existing arena for visual review; do not train or change it.

Run on the fleet with a 2 GiB process limit. The RGB image uses
20 x 24 x 20 x 24 x 3 bytes; environment imports dominate memory.
The output directory must be new. One process owns both output files.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pygame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry-cues", action="store_true", help="Render the separate non-square extension; no training")
    args = parser.parse_args()
    if args.geometry_cues:
        render_geometry_cues(args)
        return
    source = args.legacy_root / "project5_symmetry/environments/arena.py"
    spec = importlib.util.spec_from_file_location("review_arena", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=False)
    env = module.SymmetryArena(
        shape="square", size=18, U=4, F=7, seed=0, symmetry_condition="s2"
    )
    try:
        env.reset(seed=0)
        env.agent_pos = np.array([4, 4])
        env.agent_dir = 0
        image = env.get_frame(highlight=False, tile_size=24)
        surface = pygame.surfarray.make_surface(image.transpose(1, 0, 2))
        pygame.image.save(surface, args.output / "current_arena.png")
        tiles = [
            {"row": row, "col": col, "rgb": rgb}
            for (row, col), rgb in sorted(env._get_landmark_tiles().items())
        ]
        record = {
            "status": "render_only_no_training",
            "source": str(source),
            "condition": "s2",
            "interior_size": 18,
            "start": [4, 4, 0],
            "image_shape": list(image.shape),
            "tiles": tiles,
            "note": "Analyst top-down view. Cue overlay and information field are not floor objects.",
        }
        (args.output / "arena.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({key: record[key] for key in ("status", "condition", "image_shape")}))
    finally:
        env.close()


def render_geometry_cues(args):
    """One environment at a time. RGB panels fit below 16 MiB; cap process at2GiB."""
    from PIL import Image, ImageDraw
    from map_dynamics.predictive_arenas import PredictiveArena, SHAPES, CUES
    source = args.legacy_root / "project5_symmetry/environments/arena.py"
    spec = importlib.util.spec_from_file_location("review_arena",source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True,exist_ok=False)
    records = []
    selections = [('geometry',name,'distinct') for name in SHAPES]
    selections += [('cues','circle',name) for name in CUES]
    for group in ('geometry','cues'):
        selected = [item for item in selections if item[0]==group]
        canvas = Image.new('RGB',(3*320,((len(selected)+2)//3)*385),'white')
        labels = ImageDraw.Draw(canvas)
        for k,(_,shape,cues) in enumerate(selected):
            wrapped = module.PixelObsWrapper(PredictiveArena(shape,cues),tile_size=1)
            try:
                wrapped.reset(seed=0)
                env = wrapped.unwrapped
                rgb = env.get_frame(highlight=False,tile_size=14)
                view = wrapped.observation(env.gen_obs())['image']
                col,row = k%3,k//3
                labels.text((col*320+8,row*385+8),shape+' / '+cues,fill='black')
                canvas.paste(Image.fromarray(rgb),(col*320+8,row*385+30))
                canvas.paste(Image.fromarray(view).resize((56,56),Image.Resampling.NEAREST),
                             (col*320+8,row*385+316))
                labels.text((col*320+75,row*385+325),'Actual local view',fill='black')
                records.append({'group':group,'shape':shape,'cues':cues,
                                'agent_pose':[int(env.agent_pos[0]),int(env.agent_pos[1]),int(env.agent_dir)],
                                'passable_cells':int(env.passable.sum()),'image_shape':list(view.shape),
                                'markers':[{'x':int(x),'y':int(y),'color':color} for (x,y),color in env.markers.items()]})
            finally:
                wrapped.close()
        canvas.save(args.output/(group+'.png'))
    record = {'status':'environment_preview_no_training','records':records,
              'boundary':'Different shapes have different areas and exposures. No equal-area, exact symmetry, or learning claim. Circle and annulus use a square lattice.'}
    (args.output/'arena.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'status':record['status'],'rendered_conditions':len(records)}))


if __name__ == "__main__":
    main()
