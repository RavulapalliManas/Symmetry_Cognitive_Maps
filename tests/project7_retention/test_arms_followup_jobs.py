"""arms_followup.jobs: job list order, step-0 de-duplication and world routing."""
from pathlib import Path

from project7_retention.analysis.arms_followup import jobs as J


def row(exp, world, seed, cfg, h0='aaaaaaaaaa', hidden=500):
    return dict(experiment=exp, world=world, seed=seed, config_hash=cfg, hidden=hidden, n_steps=80000, ckpt_0_tensor_sha256=h0,
                ckpt_0=f'/x/{cfg}/ckpt_0.pt', ckpt_final=f'/x/{cfg}/ckpt_80000.pt')


def test_priority_order_and_step0_dedupe():
    rows = [row('M3', 'l4_cue_lag_refractory_L8', 20, 'c1'),
            row('M7', 'rooms_translation', 20, 'c2'), row('M7', 'rooms_translation', 20, 'c3'),   # same step-0 weights
            row('M7', 'contrast_corrected_c5', 20, 'c4'),
            row('N2', 'N2_rooms_translation_rodent', 0, 'c5')]
    js = J.build(rows, Path('/o'), kinds=('score',))
    pr = [j[4] for j in js]
    assert pr == sorted(pr)
    step0 = [j for j in js if j[0].endswith('ckpt_0') and 'rooms_translation' in str(j[2]) and 'h500_s20' in str(j[2])]
    assert len(step0) == 1                                   # c2 and c3 share one step-0 network in one world
    assert sum(j[0].endswith('ckpt_final') for j in js) == 5


def test_routing():
    rows = [row('M1', 'l4_cue_lag_refractory_L32', 20, 'a'), row('M3', 'l4_cue_lag_refractory_L8', 20, 'b'),
            row('N2', 'N2_arena_c4_rodent', 0, 'c'), row('N2', 'N2_compartments_rodent', 0, 'd')]
    sc = J.build(rows, Path('/o'), kinds=('score',))
    la = J.build(rows, Path('/o'), kinds=('latch',))
    assert {j[0].split('_')[1] for j in sc} == {'a', 'b'}    # arena and compartments have no scorer
    assert {j[0].split('_')[1] for j in la} == {'b'}         # L32 has N = 22,340: no twin-swap
    cmd = sc[0][1]
    assert '--cache-dir' in cmd and str(J.L4X) == cmd[cmd.index('--cache-dir') + 1]


def test_n2_world_maps_to_rooms_and_uses_extra_predictions():
    js = J.build([row('N2c', 'N2c_rooms_translation_rodent_thig08', 1, 'z')], Path('/o'), kinds=('score',))
    cmd = js[0][1]
    assert cmd[cmd.index('--cache-dir') + 1] == '/o/cache' and '--predictions' in cmd
