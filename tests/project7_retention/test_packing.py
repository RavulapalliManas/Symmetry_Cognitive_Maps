"""Packing (training/packing.py) on the brief's queued experiments M1, M3, M7, Y1, Y2, Y4, Y6.

1. The memory model reproduces the measured peaks it was fitted to, and orders hidden sizes.
2. Every network of an experiment lands in exactly one ensemble; an ensemble holds one graph, one
   action-column layout and one set of shared settings; its predicted memory fits the device.
3. With S_cap = 32 and memory not binding, the packing makes as many ensembles as launch.plan, of
   the same sizes, over the same networks, where launch.plan can plan the experiment (the split
   points may differ: launch.plan keeps its arm and weight order, packing orders by tag, weight, seed).
   Where memory binds, packing splits further: M7's 1,000-unit ensembles of 30 (launch.plan) are
   predicted at about 31 GB, above the RTX 4090's 24.6 GB (found 20 November 2026).
4. Larger and mixed packings: the counts at the memory limit, within and across experiments, are
   printed (pytest -s) for the report.
"""
from __future__ import annotations

import collections

import pytest

from project7_retention.training import launch, packing

P = 'project7_retention/predictions/'
QUEUED = ('M1', 'M3', 'M7', 'Y1', 'Y2', 'Y4', 'Y6')


@pytest.fixture(scope='module')
def items():
    return {e: packing.items_from_predictions(f'{P}{e}.json', e) for e in QUEUED}


def test_memory_model_matches_the_measured_peaks():
    for S, gb in packing.PEAKS_500.items():
        assert abs(packing.device_gb(S, {}) - packing.OVERHEAD_GB - gb) < 0.02 * gb, (S, gb)
    for h, gb in packing.PEAK_S16_HIDDEN.items():
        assert abs(packing.device_gb(16, dict(hidden=h)) - packing.OVERHEAD_GB - gb) < 0.02 * gb, (h, gb)
    assert packing.max_S(dict(hidden=1000)) < packing.max_S({}) < packing.max_S(dict(hidden=250))
    print('base GB', round(packing.BASE_GB, 3), 'per network GB (500 units)', round(packing.PER_NET_500_GB, 4),
          'max S:', {h: packing.max_S(dict(hidden=h)) for h in (250, 500, 1000)})


def _key(t, s, w, st):
    return (t, s, w, tuple(sorted((k, str(v)) for k, v in st.items() if k not in packing.PER_NET)))


@pytest.mark.parametrize('exp', QUEUED)
def test_every_network_once_one_graph_fits(items, exp):
    its = items[exp]
    ens = packing.pack(its)
    want = collections.Counter(_key(t, s, st.get('report_weight'), st) for t, _, s, st in its)
    got = collections.Counter(_key(t, s, w, e['settings']) for e in ens for t, s, w in e['nets'])
    assert got == want
    worlds = {t: w for t, w, _, _ in its}
    for e in ens:
        keys = {packing.group_key(worlds[t], e['settings']) for t, _, _ in e['nets']}
        assert len(keys) == 1
        assert e['S'] <= e['S_max'] and e['device_gb'] <= packing.HEADROOM * packing.GPU_4090_GB
    print(exp, f'networks={len(its)} ensembles={len(ens)} S={[e["S"] for e in ens]} '
          f'GB={[e["device_gb"] for e in ens]}')


@pytest.mark.parametrize('exp', [e for e in QUEUED if e != 'Y6'])
def test_cap_32_reproduces_launch_plan(items, exp):
    """Y6 is left out: launch.settings refuses its shuttle policy (a dict), which packing accepts."""
    ens = packing.pack(items[exp], S_cap=32, gpu_gb=1e6)          # memory not binding
    jobs = launch.plan(f'{P}{exp}.json', exp, None, 32)
    assert sorted(e['S'] for e in ens) == sorted(len(j['nets']) for j in jobs)
    allnets = lambda groups: sorted((t, s) for g in groups for t, s, *_ in g)
    assert allnets(e['nets'] for e in ens) == allnets(j['nets'] for j in jobs)


def test_mixed_packing_across_experiments(items):
    """Counts only (printed): every queued network packed at the memory limit, experiments mixed
    where the shared settings agree. Report-trained networks keep their experiment's label file."""
    allitems = []
    for e, its in items.items():
        for t, w, s, st in its:
            st = {k: v for k, v in st.items() if k != 'experiment'}
            if st.get('report_weight') is not None:
                st['labels'] = e
            allitems.append((f'{e}/{t}' if st.get('labels') else t, w, s, st))
    per_exp = sum(len(packing.pack(its, S_cap=32)) for its in items.values())
    mixed = packing.pack(allitems)
    assert sum(e['S'] for e in mixed) == sum(len(v) for v in items.values())
    seen = collections.defaultdict(set)
    for e, its in items.items():
        for t, w, s, st in its:
            core = tuple(sorted((k, str(v)) for k, v in st.items() if k not in ('experiment', 'report_weight')))
            if not st.get('report_weight'):
                seen[(w.spec_hash(), s, core)].add(f'{e}/{t}')
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    print('networks configured identically in two experiments (report weight 0 or none):',
          sorted({tuple(sorted(v)) for v in dup.values()}), len(dup))
    print(f'networks={sum(len(v) for v in items.values())} ensembles per experiment at S<=32: {per_exp}; '
          f'mixed at the memory limit: {len(mixed)} S={sorted((e["S"] for e in mixed), reverse=True)}')


def test_launch_plan_m7_1000_units_exceeds_the_4090(items):
    """launch.plan does not bound memory: its M7 ensembles at 1,000 units hold 30 networks, predicted
    above the device; packing caps them at max_S (21) and splits them in two."""
    jobs = [j for j in launch.plan(f'{P}M7.json', 'M7', None, 32) if j['hidden'] == 1000]
    over = [(len(j['nets']), round(packing.device_gb(len(j['nets']), dict(hidden=1000)), 1)) for j in jobs]
    print('launch.plan M7 1,000-unit ensembles (S, predicted GB):', over, 'device GB', round(packing.GPU_4090_GB, 1))
    assert any(gb > packing.GPU_4090_GB for _, gb in over)
    ens = [e for e in packing.pack(items['M7']) if e['settings']['hidden'] == 1000]
    assert all(e['device_gb'] <= packing.HEADROOM * packing.GPU_4090_GB for e in ens)
