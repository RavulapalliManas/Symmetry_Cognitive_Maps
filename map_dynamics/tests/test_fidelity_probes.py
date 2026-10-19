"""Ground truth for the fidelity probes: an exact path integrator, a frozen memory and a view code."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from map_dynamics.legacy import LegacyModules
from map_dynamics.torus_study import build_world, evaluation_bank, policy

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fidelity_analysis', ROOT / 'scripts/fidelity_analysis.py')
probes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probes)
CONFIG = yaml.safe_load((ROOT / 'configs/protocols/fidelity_v4b_L4.yaml').read_text())


class FakeModel:
    """forward_states and a cell over a smooth code: Gaussian place fields (sigma 1.5 cells) on
    every cell plus a heading one-hot. The cell reads its state back by matching the code table.

    integrate=True: the dark cell moves the state by the action in motion channels 5-8.
    integrate=False: the dark cell returns its state unchanged. Lit states are the true code.
    """

    def __init__(self, world, bank, integrate):
        self.world, self.bank, self.horizon = world, bank, 5
        centres = np.asarray(world.cells, float)
        xy = world.states[:, :2].astype(float)
        place = np.exp(-((xy[:, None] - centres[None]) ** 2).sum(-1) / (2 * 1.5 ** 2))
        self.table = torch.from_numpy(np.concatenate([place, 3 * np.eye(4)[world.states[:, 2]]], 1)).float()
        self.width = self.table.shape[1]
        self.integrate = integrate
        self.native = SimpleNamespace(rnn=SimpleNamespace(cell=self._cell))

    def forward_states(self, obs, motion):
        return self.table[torch.from_numpy(self.bank['states'][:, :obs.shape[1]])], None

    def _cell(self, x, noise, state):
        hidden = state[0]
        if not self.integrate:
            return hidden, (hidden, 0)
        current = ((hidden[:, None] - self.table[None]) ** 2).sum(-1).argmin(1).numpy()
        moved = self.world.next[current, x[:, 147 + 5:147 + 9].argmax(1).numpy()]
        hy = self.table[torch.from_numpy(moved)]
        return hy, (hy, 0)


@pytest.fixture(scope='module')
def setting():
    legacy = LegacyModules(ROOT / 'legacy_reference')
    world = build_world(legacy, 'open', 'topology', 'card')
    return legacy, world, evaluation_bank(world, policy(legacy), CONFIG)


def test_counterfactual_probe_separates_an_integrator_from_a_frozen_memory(setting):
    legacy, world, bank = setting
    rows = {name: probes.counterfactual_probe(FakeModel(world, bank, integrate), world, bank, CONFIG['anchors'], 6,
                                              policy(legacy), True)
            for name, integrate in (('integrator', True), ('memory', False))}
    late = {name: r[-1] for name, r in rows.items()}
    assert late['integrator']['path_separation'] > 2.0
    assert late['integrator']['to_counterfactual_path'] < 0.5 * late['integrator']['to_true_path']
    assert late['memory']['to_counterfactual_path'] > 0.5 * late['memory']['path_separation']
    assert late['integrator']['to_counterfactual_path'] < late['memory']['to_counterfactual_path']


def test_rotated_card_shifts_a_view_code_by_minus_90_degrees(setting):
    legacy, world, bank = setting
    rotated = evaluation_bank(build_world(legacy, 'open', 'topology', 'card_east'), policy(legacy), CONFIG)

    ids = {v.tobytes(): i for i, v in enumerate(np.unique(world.views, axis=0))}

    class ViewCode:
        """One-hot of the view's identity in the north-card world: a code driven by the view alone."""
        width = len(ids)

        def forward_states(self, obs, motion):
            flat = obs.numpy().reshape(-1, 147)
            index = torch.tensor([ids[v.tobytes()] for v in flat]).view(obs.shape[:2])
            return torch.nn.functional.one_hot(index, len(ids)).float(), None

    result = probes.heading_probe(ViewCode(), bank, world, rotated)
    # Reference: the exact view-only decoder (most frequent heading per view in the fitting half).
    # In a square room most views are shared by several headings, so this limit is near 0.36.
    heading = world.states[bank['states'], 2]
    view = ViewCode().forward_states(torch.from_numpy(bank['obs']), None)[0].argmax(-1).numpy()
    half = len(heading) // 2
    counts = np.zeros((len(ids), 4))
    np.add.at(counts, (view[:half, 1:].ravel(), heading[:half, 1:].ravel()), 1)
    exact = (counts.argmax(1)[view[half:, 1:].ravel()] == heading[half:, 1:].ravel()).mean()
    assert result['accuracy'] > result['majority_baseline']
    assert abs(result['accuracy'] - exact) < 0.02
    offsets = result['rotated_card_offsets']
    assert max(offsets, key=offsets.get) == '3'


def test_symmetry_probe_reads_a_rotation_folded_code_as_rotated_images(setting):
    """A code that knows position only up to the room's rotations decodes to rotated images, not mirrors."""
    legacy, world, bank = setting
    cells = np.asarray(world.cells, float)
    q = cells - 9.5
    canonical = {}
    for i, (x, y) in enumerate(q):
        orbit = [(x, y), (-y, x), (-x, -y), (y, -x)]
        canonical[i] = min(orbit)
    keys = {k: n for n, k in enumerate(sorted(set(canonical.values())))}
    folded = np.eye(len(keys))[[keys[canonical[c]] for c in world.cell_of_state]]   # state -> orbit one-hot

    class Folded:
        width = folded.shape[1]

        def forward_states(self, obs, motion):
            return torch.from_numpy(folded[bank['states'][:, :obs.shape[1]]]).float(), None

    result = probes.symmetry_probe(Folded(), world, bank)
    observed, null = result['observed'], result['permuted_null']
    assert observed['rotated_image'] > 0.5 and observed['rotated_image'] > 5 * null['rotated_image']
    assert observed['mirror_image'] < 2 * null['mirror_image'] + 0.02


def test_geometry_probe_reads_a_place_code_as_a_full_map_and_runs_on_the_views(setting):
    legacy, world, bank = setting
    result = probes.geometry_probe(probes.lit_states(FakeModel(world, bank, True), bank), world, bank)
    assert result['map_class'] == 'full'
    assert result['srsa'] > 0.5
    views = probes.geometry_probe(bank['obs'] * bank['visible'][..., None], world, bank)
    assert views['n_cells'] == result['n_cells']
