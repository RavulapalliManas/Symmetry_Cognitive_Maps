"""Replace the coined term 'partner' and its synonyms with one plain term (user decision, 2026-10-04).

The term is "corresponding position": where a position lands when the arena is turned by its symmetry; in two
identical rooms, the same spot in the other room. It is defined once, in Results ("Why symmetric places must share a
state"). For the half-turn, the text may also say "the position a half-turn away". Goals in the navigation test keep
"image" only in the SI tables' column names? No: they become "the corresponding position(s) of the goal" in prose.
Trajectories: "image of a trajectory" -> "rotated trajectory". The Theorem and proof keep "image under g" (standard).

Idempotent. Run from project5_symmetry/ after apply_fold_v5.py.
"""
import re
from pathlib import Path

FILES = sorted(Path('scratch/rewrite/v5').glob('[0-3]*.tex')) + [Path('Report/elife/supplementary.tex')]

CP, CPS = 'corresponding position', 'corresponding positions'

MANUAL = {
    '10_results_a.tex': [
        (r"Call the set of positions that a group $G$ of symmetries maps onto one another an \emph{orbit}, and each of them a \emph{partner} of the others.",
         r"Call the set of positions that a group $G$ of symmetries maps onto one another an \emph{orbit}. Two positions in one orbit are \emph{corresponding positions}: one is where the other lands when the arena is turned by a symmetry. In two identical rooms side by side, the corresponding position of a spot in one room is the same spot in the other room."),
    ],
}

RULES = [  # applied in order; regex, replacement
    (r'symmetry-related partner', CP),
    (r'half-turn partners share', 'positions a half-turn apart share'),
    (r'gives half-turn partners one state', 'gives positions a half-turn apart one state'),
    (r'draws half-turn partners together', 'draws positions a half-turn apart together'),
    (r'(differs?) between half-turn partners', r'\1 between positions a half-turn apart'),
    (r'separates half-turn partners', 'separates positions a half-turn apart'),
    (r'fold of half-turn partners', 'fold of positions a half-turn apart'),
    (r'half-turn partners', 'positions a half-turn apart'),
    (r'the half-turn partner', 'the position a half-turn away'),
    (r'which partner the agent', 'which of two corresponding positions the agent'),
    (r'which of the two partners the agent', 'which of the two corresponding positions the agent'),
    (r'separates no partners', 'separates no corresponding positions'),
    (r'separation of partners', 'separation of corresponding positions'),
    (r'distinction between partners', 'distinction between corresponding positions'),
    (r'(fold|folds) partners together', r'\1 corresponding positions together'),
    (r'partner pairs', 'pairs of corresponding positions'),
    (r'between partner states', 'between the states of corresponding positions'),
    (r'partner lines', 'lines joining corresponding positions'),
    (r'about the partner that', 'about the corresponding position that'),
    (r'recover the partner', 'recover the corresponding position'),
    (r'(its|a|the) partner\b', r'\1 corresponding position'),
    (r'\bpartners\b', CPS),
    (r'\bpartner\b', CP),
    # synonyms for the same concept
    (r'symmetry-related (places|locations|positions)', r'corresponding \1'),
    (r'symmetry-related halves', 'two halves'),
    (r'its symmetry image', 'its corresponding position'),
    (r'(a|the) position and its \$180\^\\circ\$ image', r'\1 position and its corresponding position'),
    (r'(a|the) cell.s population state and that of its \$180\^\\circ\$ image',
     r"\1 cell's population state and that of its corresponding cell"),
    (r'at \$x\$ and at its \$180\^\\circ\$ image', 'at $x$ and at its corresponding position'),
    (r'a sample of cells to their \$180\^\\circ\$ image', 'a sample of cells to their corresponding cells'),
    (r"from its own \$180\^\\circ\$ image", 'from its own corresponding position'),
    (r'position vs\.\\ \$180\^\\circ\$ image', 'position vs.\\ corresponding position'),
    (r'tell a position from its image', 'tell a position from its corresponding position'),
    (r'at a position and at its image under a half-turn of the arena',
     'at a position and at the position a half-turn away'),
    (r'at a position and at its image\b', 'at a position and at its corresponding position'),
    (r'spread to its images', 'spread to its corresponding positions'),
    (r'(more thoroughly than) its image', r'\1 the other'),
    (r'(a|A) trajectory and its half-turn image', r'\1 trajectory and the same trajectory turned by a half-turn'),
    (r'the image of that trajectory starting at the symmetry-related position',
     'the same trajectory turned by the symmetry, starting at the corresponding position'),
    (r'the image of that trajectory starting at the corresponding position',
     'the same trajectory turned by the symmetry, starting at the corresponding position'),
]


def ws(old):
    return r'\s+'.join(re.escape(t) for t in old.split())


for f in FILES:
    s = f.read_text()
    for old, new in MANUAL.get(f.name, []):
        if re.search(ws(new), s):
            continue
        assert len(re.findall(ws(old), s)) == 1, (f.name, old[:40])
        s = re.sub(ws(old), lambda m: new, s, count=1)
    keep = {}
    def protect(m):
        k = f'@@Q{len(keep)}@@'; keep[k] = m.group(0); return k
    s = re.sub(r'\\emph\{corresponding positions\}', protect, s)
    for rx, new in RULES:
        s = re.sub(rx.replace(' ', r'\s+'), new, s)
    for k, v in keep.items():
        s = s.replace(k, v)
    f.write_text(s)
    left = re.findall(r'partner|symmetry-related|\bimages?\b|counterpart', s)
    print(f'{f.name}: corresponding={len(re.findall("corresponding position", s))} left={sorted(set(left))} n={len(left)}')

# ---- second pass: goals, starts and trajectories in the navigation test, and the remaining 'image' uses ----
RULES2 = [
    (r"the goal's image in each other domain", "the goal's corresponding position in each other domain"),
    (r'at the goal or at its half-turn image', 'at the goal or at the position a half-turn from it'),
    (r'at the goal or its half-turn image', 'at the goal or at the position a half-turn from it'),
    (r'at a quarter-turn image', 'at a position a quarter-turn from it'),
    (r'ended at the half-turn image in', 'ended a half-turn from the goal in'),
    (r'between the goal and its image', 'between the goal and its corresponding position'),
    (r'each of the four images equally', 'each of the four corresponding positions equally'),
    (r'When the half-turn image of the second goal lay nearer than the goal itself',
     'When the position a half-turn from the second goal lay nearer than the goal itself'),
    (r'ended at the image in \$0\.41\$', 'ended at that position in $0.41$'),
    (r'choose the nearest image of a goal', 'choose the nearest corresponding position of a goal'),
    (r'half-turn image of its start', 'position a half-turn from its start'),
    (r'at a position and at its image', 'at a position and at its corresponding position'),
    (r'replaced by its half-turn image', 'turned by a half-turn'),
    (r'and their three rotated images', 'and the same trajectories turned by each rotation'),
    (r'together with its three rotated images', 'together with its three corresponding starts'),
    (r"at one of the goal's rotated images", "at one of the goal's corresponding positions"),
    (r'reaches the goal and its images equally', 'reaches the goal and its corresponding positions equally'),
    (r'at the goal and at its half-turn image', 'at the goal and at the position a half-turn from it'),
    (r'ends at each image in', 'ends at each corresponding position in'),
    (r'the two quarter-turn images of the goal', 'the two positions a quarter-turn from the goal'),
    (r'nor any of its images', 'nor any of its corresponding positions'),
    (r'goal & half-turn image & quarter-turn images & none', 'goal & half-turn & quarter-turns & none'),
    (r'the quarter-turn images received', 'the positions a quarter-turn from the goal received'),
    (r'ended at any image', 'ended at the goal or a corresponding position'),
    (r'to any image of (one|a second) goal', r'to the nearest corresponding position of \1 goal'),
    (r'so that its half-turn image is the image nearest to the first goal',
     'so that, of its corresponding positions, the one a half-turn away is nearest to the first goal'),
    (r'ends both legs at images related by the same rotation', 'ends both legs at positions related by the same rotation'),
    (r'goes to the nearest image at each choice', 'goes to the nearest corresponding position at each choice'),
    (r'go to the nearest image at each choice', 'go to the nearest corresponding position at each choice'),
    (r'the second goal is that half-turn image itself', 'the second goal is that position itself'),
    (r'reach an image of each goal', 'reach a corresponding position of each goal'),
    (r'Goal, image: share of trials that end the first leg at the true goal and the second at the half-turn image of the second goal',
     'Goal, half-turn: share of trials that end the first leg at the true goal and the second a half-turn from the second goal'),
    (r'goal, goal & goal, image &', 'goal, goal & goal, half-turn &'),
    (r'the second leg at the half-turn image of the second goal', 'the second leg a half-turn from the second goal'),
    (r'and never at the image;', 'and never a half-turn from it;'),
    (r'When the half-turn image of a goal lies nearer', 'When the position a half-turn from a goal lies nearer'),
    (r'often drawn to the image, although', 'often drawn to that position, although'),
    (r'single-goal trials at the image in only', 'single-goal trials a half-turn from the goal in only'),
    (r'gives the image enough value', 'gives that position enough value'),
    (r'symmetry-related orientations', 'orientations related by the symmetry'),
]
for f in FILES:
    s = f.read_text()
    for rx, new in RULES2:
        s = re.sub(rx.replace(' ', r'\s+'), new, s)
    f.write_text(s)
    left = re.findall(r'.{40}(?:partner|symmetry-related|\bimages?\b).{30}', re.sub(r'\s+', ' ', s))
    print('pass2', f.name, len(left)); [print('   ', l) for l in left]

# ---- third pass: hand fixes after reading every changed sentence ----
FIX = [
    (r"against that of its same-orientation corresponding position (\(\$j\$\))",
     r"against that of another field of the same cell in an alley of the same orientation \1"),
    (r'at a location and at its half-turn corresponding position', 'at a location and at the location a half-turn away'),
    (r'same inputs as their half-turn corresponding position', 'same inputs as the position a half-turn away'),
    (r'from its rotated corresponding position', 'from its corresponding position'),
    (r'the two two halves', 'the two halves'),
    (r'training removes the corresponding position information', 'training removes the information that separates corresponding positions'),
    (r'a cell in one room and its corresponding position in the other', 'a cell in one room and its corresponding cell in the other'),
    (r'between corresponding position cells', 'between corresponding cells'),
    (r'of trials and never a half-turn from it;', 'of trials and never ended the second leg a half-turn from the second goal;'),
    (r'The \$180\^\\circ\$ corresponding position of each cell is', 'The corresponding cell of each cell under the half-turn is'),
]
for f in FILES:
    s = f.read_text()
    for rx, new in FIX:
        s = re.sub(rx.replace(' ', r'\s+'), new, s)
    f.write_text(s)
