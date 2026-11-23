"""Known-answer tests of audit/timing_clean.py (written before any clean run)."""
import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing_clean as tc
from tests.project7_retention.test_audit_repchange import noise, world


def test_projection_removes_a_strong_step0_code_and_the_plant_rises_with_strength():
    w = world(14)
    X0 = (w['pos'][w['grp']] + w['dA'] + noise(w)).astype(np.float32)        # strong step-0 twin code in subspace A
    lab = w['cls'] % 2
    m_raw = rc.distinction_measures(X0, X0, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'])
    assert m_raw['detect_T']
    r = tc.clean_run(X0, lab, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'], strengths=(1e-3, 1e-2, 1e-1))
    assert r['projection_dim'] >= 1
    assert r['residual_step0']['S'] < 0.05 * m_raw['ET'] / m_raw['n_classes'] / float(X0.var(0).sum())
    S = [r['planted'][repr(s)]['S'] for s in (1e-3, 1e-2, 1e-1)]
    assert S[0] < S[1] < S[2] and r['planted'][repr(1e-1)]['detect_T']


def test_strengths_span_the_registered_range():
    assert min(tc.STRENGTHS) <= 1e-3 and max(tc.STRENGTHS) >= 10 ** -0.5 and len(tc.STRENGTHS) == 8
