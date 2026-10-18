"""Known codes distinguish missing information from a changing linear code."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def diagnostic_module():
    path = Path(__file__).resolve().parents[1]/"scripts/analyze_memory_diagnostics.py"
    assert path.exists(), "Frozen readout implementation is not present"
    spec = importlib.util.spec_from_file_location("memory_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_planted_shared_and_changing_codes_have_the_expected_generalization():
    module = diagnostic_module()
    controls = module.decoder_controls()
    assert controls["constant"]["pooled"] == .5
    assert controls["shared"]["pooled"] == 1.
    assert controls["shared"]["cross_age"] == [[1., 1.], [1., 1.]]
    assert controls["sign_flipping"]["cross_age"] == [[1., 0.], [0., 1.]]
    assert controls["sign_flipping"]["pooled"] == .5
    assert controls["sign_flipping"]["leave_age_out"] == [0., 0.]
    assert controls["label_shuffle"]["family_balance_preserved"]


def test_decoder_scaler_never_fits_held_out_families():
    module = diagnostic_module()
    features = np.array([[-2.], [2.], [-1000.], [2000.]], dtype=np.float32)
    labels = np.array([0, 1, 0, 1])
    roles = np.array(["fitting", "fitting", "testing", "testing"])
    model = module.fit_decoder(features, labels, roles)
    np.testing.assert_array_equal(model.named_steps["standardscaler"].mean_, [0.])
    np.testing.assert_array_equal(model.named_steps["standardscaler"].var_, [4.])


def test_cross_age_validation_rejects_labels_or_family_split_changes():
    module = diagnostic_module()
    bank = {"roles": np.array(["fitting", "fitting", "testing", "testing"]),
            "family": np.array([0, 0, 1, 1]), "target": np.array([0, 1, 0, 1]),
            "context": np.array([0, 1, 0, 1])}
    changed = {key: value.copy() for key, value in bank.items()}
    changed["target"][0] = 1
    with pytest.raises(ValueError, match="target"):
        module.validate_banks({0: bank, 2: changed})
    changed = {key: value.copy() for key, value in bank.items()}
    changed["roles"][1] = "testing"
    with pytest.raises(ValueError, match="family"):
        module.validate_banks({0: changed})
