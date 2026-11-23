# Phase 1/2 compute estimate. Unit: 1 network-equivalent (NE) = side 6, hidden 500, view 7, k 5, T 200,
# 80,000 steps = 85 min / 24 networks on one L40S (Round 3 ensemble, DESIGN_round5_graded_20261006.md:44).
N = {6: 400, 8: 632, 9: 772, 10: 928, 12: 1288, 18: 2752}       # states, phase0/side_table.csv
MIN_PER_NE, USD_PER_H = 85 / 24, 1.861
def ne(side, h=500, F=7, k=5, T=200, obs_extra=0):
    obs = F * F * 3 + obs_extra
    per = lambda h, obs, k: (k + 1) * (h * h + h * (obs + 5) + h * obs)
    return N[side] / N[6] * per(h, obs, k) / per(500, 147, 5) * T / 200
def plan(name, sides, size_sides, sizes, view_F, ctrl_side, seeds=6):
    arms = []
    arms += [(f'main side {s}', ne(s)) for s in sides]
    arms += [(f'hidden {h} side {s}', ne(s, h=h)) for s in size_sides for h in sizes]
    arms += [(f'view F{F} side {s}', ne(s, F=F)) for s, F in view_F]
    arms += [(f'T600 side {ctrl_side}', ne(ctrl_side, T=600)), (f'k15 side {ctrl_side}', ne(ctrl_side, k=15))]
    tot = sum(x for _, x in arms) * seeds
    print(f'== {name}: {len(arms)} arms x {seeds} seeds = {len(arms)*seeds} networks; {tot:.0f} NE; '
          f'{tot*MIN_PER_NE/60:.1f} GPU-h; ${tot*MIN_PER_NE/60*USD_PER_H:.0f}')
    for a, x in arms: print(f'   {a:22s} {x:6.2f} NE/network  {x*seeds*MIN_PER_NE/60:5.2f} GPU-h per arm')
plan('A: sides 6,9,12,18', [6, 9, 12, 18], [6, 18], [250, 1000, 2000], [(9, 11), (12, 15), (18, 21)], 18)
plan('B: sides 6,8,10,12', [6, 8, 10, 12], [6, 12], [250, 1000, 2000], [(8, 9), (10, 11), (12, 13)], 12)
print('Phase 2:', 'dependence 5 x 6 + weight 3 extra x 6 = 48 networks;', f'{48*ne(6, obs_extra=1):.1f} NE;',
      f'{48*ne(6, obs_extra=1)*MIN_PER_NE/60:.1f} GPU-h; ${48*ne(6, obs_extra=1)*MIN_PER_NE/60*USD_PER_H:.0f}')
plan('C (recommended): main 6,9,12,18; sizes at 6,12; view at 9,12; controls at 18',
     [6, 9, 12, 18], [6, 12], [250, 1000, 2000], [(9, 11), (12, 15)], 18)
