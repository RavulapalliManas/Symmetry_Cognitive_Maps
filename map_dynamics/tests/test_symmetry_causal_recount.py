"""Independent signed-score calibration; run on AWS."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_raw_native_preference_and_record_corruption():
    path = Path(__file__).parents[1]/'scripts/recount_symmetry_causal_followup.py'
    assert path.is_file(), 'Independent causal recounter is missing'
    spec = importlib.util.spec_from_file_location('causal_recount', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    correct, donor = np.zeros((2, 3)), np.ones((2, 3))*2
    prediction = np.stack([correct, donor, (correct+donor)/2])[None]
    score = module.native_scores(prediction, correct, donor, 0)
    np.testing.assert_array_equal(score['signed_preference'][0, :, 0], [4, -4, 0])
    np.testing.assert_array_equal(score['shift_from_intact'][0, :, 0], [0, -8, -4])
    equal = module.native_scores(prediction, correct, correct, 0)
    np.testing.assert_array_equal(equal['signed_preference'], 0)
    module.verify_close(1., 1., 'control')
    with pytest.raises(ValueError, match='control'):
        module.verify_close(1., 2., 'control')
