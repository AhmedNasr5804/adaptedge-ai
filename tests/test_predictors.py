"""Leakage and schema tests for WP4 predictors."""
import json

import numpy as np
import pytest

from adaptedge.predictors import (FORBIDDEN, LAT_FEATURES, OUTCOME_FEATURES, PRED_DIR, Predictors,
                                  SigmoidCalibrator, outcome_class)
from adaptedge.registry import ACTION_IDS


def test_no_forbidden_features():
    assert not (set(OUTCOME_FEATURES) | set(LAT_FEATURES)) & FORBIDDEN


def test_outcome_class_mapping():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 0, 1])
    assert outcome_class(y, p).tolist() == [0, 1, 2, 3]  # TN FP FN TP


def test_calibrator_outputs_distribution():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), 400)
    y = rng.integers(0, 4, 400)
    q = SigmoidCalibrator().fit(p, y).transform(p)
    assert np.allclose(q.sum(1), 1) and (q >= 0).all()


@pytest.mark.skipif(not (PRED_DIR / "outcome.json").exists(), reason="predictors not trained yet")
def test_trained_predictors_valid():
    pr = Predictors()
    q = {"brightness": 0.4, "contrast": 0.2, "log_blur": 5.0, "noise_proxy": 0.01, "blur_score": 150.0}
    for a in ACTION_IDS:
        p = pr.outcome_probs(q, a)
        assert np.isclose(p.sum(), 1) and (p >= 0).all()
        p50, p95 = pr.latency_q(a, 1.0)
        assert 0 <= p50 <= p95
        hi50, hi95 = pr.latency_q(a, 3.0)
        assert hi50 >= p50 - 1e-9, "latency must be monotone in CPU busyness"
    rep = json.loads((PRED_DIR / "report.json").read_text())
    assert rep["leakage_checks"]["group_disjoint_folds"]


@pytest.mark.skipif(not (PRED_DIR / "outcome.json").exists(), reason="predictors not trained yet")
def test_native_matches_json_trees():
    """The browser evaluates exported JSON trees; Python uses the native booster. They must agree."""
    pr = Predictors()
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = {"brightness": rng.uniform(0.1, 0.6), "contrast": rng.uniform(0.05, 0.3), "log_blur": rng.uniform(1, 8),
             "noise_proxy": rng.uniform(0, 0.05), "blur_score": 0.0}
        allp = pr.outcome_all(q)
        for a in ACTION_IDS:
            assert np.allclose(allp[a], pr.outcome_probs_json(q, a), atol=1e-6)
