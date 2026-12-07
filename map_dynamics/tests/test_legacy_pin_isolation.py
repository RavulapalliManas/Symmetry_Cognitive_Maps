"""The withdrawal script must not bind the parent-repository packages in the interpreter."""
import importlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
LEGACY_PACKAGES = ('utils', 'project5_symmetry')


def withdrawal_script():
    found = sorted(SCRIPTS.rglob('decode_room_withdrawal.py'))
    assert found, 'Withdrawal decoding implementation is missing'
    return found[0]


def parent_repository_root(script):
    for candidate in script.parents:
        if (candidate / 'project5_symmetry').is_dir() and (candidate / 'utils').is_dir():
            return candidate
    raise AssertionError('The parent repository root is not an ancestor of the withdrawal script')


@pytest.fixture
def interpreter_state():
    saved_path = list(sys.path)
    saved_modules = dict(sys.modules)
    yield
    sys.path[:] = saved_path
    for name in [key for key in sys.modules if key not in saved_modules]:
        del sys.modules[name]
    sys.modules.update(saved_modules)


@pytest.fixture
def legacy_root():
    return Path(os.environ['MAP_DYNAMICS_LEGACY_ROOT']).resolve()


def legacy_bindings():
    return {key: value for key, value in sys.modules.items()
            if any(key == package or key.startswith(package + '.') for package in LEGACY_PACKAGES)}


def load_script():
    path = withdrawal_script()
    spec = importlib.util.spec_from_file_location('decode_room_withdrawal', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_import_leaves_the_parent_repository_out_of_the_interpreter(interpreter_state, legacy_root):
    script = withdrawal_script()
    parent_root = parent_repository_root(script)
    sys.path.insert(0, str(legacy_root))
    for name in ('utils.Architectures', 'utils.thetaRNN', 'project5_symmetry.analysis.run_spectrum'):
        importlib.import_module(name)
    before = legacy_bindings()
    assert before, 'the pinned legacy tree must be importable for this check to mean anything'

    module = load_script()

    assert module.PARENT_ROOT == parent_root
    assert str(parent_root) not in sys.path
    assert parent_root not in {Path(entry).resolve() for entry in sys.path if entry}
    after = legacy_bindings()
    assert set(after) == set(before)
    for key, value in before.items():
        assert after[key] is value, f'{key} was rebound by the script import'

    from map_dynamics.legacy import LegacyModules
    legacy = LegacyModules(legacy_root)
    assert Path(legacy.architectures.__file__).resolve().is_relative_to(legacy_root)
    assert Path(legacy.cells.__file__).resolve().is_relative_to(legacy_root)
    assert Path(legacy.loader.__file__).resolve().is_relative_to(legacy_root)
    assert module.World.__module__ == 'project5_symmetry.analysis.stage2_subspace'
    assert module.Filter.__module__ == 'project5_symmetry.analysis.teleport_jezek'
