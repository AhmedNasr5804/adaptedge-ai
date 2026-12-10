"""WP5 safety tests: zero budget, NaN estimates, tool failure, repeated-action prevention, impossible constraints."""
import math

import numpy as np

from adaptedge.agent import Agent, PolicyConfig
from adaptedge.registry import ACTION_IDS

Q = {"brightness": 0.4, "contrast": 0.2, "blur_score": 300.0, "log_blur": 5.7, "noise_proxy": 0.01}


class FakePred:
    risk_margin = 0.0

    def __init__(self, pfn=0.005, pfp=0.01, p95=10.0, nan_for=()):
        self.pfn, self.pfp, self.p95, self.nan_for = pfn, pfp, p95, set(nan_for)

    def outcome_probs(self, q, a):
        if a in self.nan_for:
            return np.array([math.nan] * 4)
        return np.array([1 - self.pfn - self.pfp - 0.08, self.pfp, self.pfn, 0.08])

    def latency_q(self, a, r):
        base = {"fast_fp32": 1.0, "fast_int8": 0.8, "enhanced_fast": 1.5, "highres_resnet": 4.0}[a]
        return self.p95 * base * 0.7, self.p95 * base

    def cpu_ms(self, a):
        return 5.0


class FakeExec:
    def __init__(self, probs=None, fail=()):
        self.calls, self.probs, self.fail = [], probs or {}, set(fail)

    def run(self, a, img):
        self.calls.append(a)
        if a in self.fail:
            raise RuntimeError("tool crashed")
        return {"prob_defect": self.probs.get(a, 0.01), "exec_ms": 1.0}


def perceive(img):
    return dict(Q), 0.1


def _agent(pred=None, ex=None, **cfg):
    cfg.setdefault("thresholds", {a: {"pass": 0.2, "defect": 0.5} for a in ACTION_IDS})
    return Agent(pred or FakePred(), ex or FakeExec(), PolicyConfig(**cfg))


IMG = np.zeros((8, 8, 3), np.uint8)


def test_normal_case_passes_with_cheapest_feasible():
    t = _agent().inspect(IMG, 100.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "PASS"
    assert t["actions_executed"] == ["fast_int8"]


def test_zero_budget_returns_review():
    ex = FakeExec()
    t = _agent(ex=ex).inspect(IMG, 0.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW" and ex.calls == []


def test_nan_estimates_excluded_and_all_nan_gives_review():
    ex = FakeExec()
    t = _agent(pred=FakePred(nan_for=ACTION_IDS), ex=ex).inspect(IMG, 100.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW" and ex.calls == []
    assert any(c.endswith("NAN_ESTIMATE") for c in t["reason_codes"])


def test_tool_failure_never_becomes_pass():
    ex = FakeExec(fail=ACTION_IDS)
    t = _agent(ex=ex).inspect(IMG, 1000.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW"
    assert any("TOOL_FAILURE" in c for c in t["reason_codes"])
    assert len(ex.calls) == 2 and len(set(ex.calls)) == 2


def test_retry_excludes_tried_action_and_is_bounded():
    ex = FakeExec(probs={a: 0.35 for a in ACTION_IDS})  # always ambiguous
    t = _agent(ex=ex).inspect(IMG, 1000.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW"
    assert len(ex.calls) == 2 and ex.calls[0] != ex.calls[1]
    assert any(c.startswith("RETRY_") for c in t["reason_codes"])


def test_impossible_constraints_return_review():
    t = _agent(pred=FakePred(pfn=0.5)).inspect(IMG, 1000.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW"
    assert "REVIEW_NO_FEASIBLE_ACTION" in t["reason_codes"]
    t = _agent(pred=FakePred(p95=1e6)).inspect(IMG, 50.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "REVIEW"
    assert any(c.endswith("P95_OVER_BUDGET") for c in t["reason_codes"])


def test_tight_deadline_excludes_highres_but_not_risk_tolerance():
    a = _agent(pred=FakePred(p95=10.0))
    cands = a.score_candidates(Q, 1.0, remaining_ms=20.0, tried=[])
    hr = next(c for c in cands if c["action"] == "highres_resnet")
    assert hr["reason"] == "HIGHRES_EXCLUDED_P95_OVER_BUDGET"
    assert a.cfg.risk_tolerance == PolicyConfig().risk_tolerance


def test_defect_verdict():
    ex = FakeExec(probs={a: 0.9 for a in ACTION_IDS})
    t = _agent(ex=ex).inspect(IMG, 100.0, probe_ratio=1.0, perceive_fn=perceive)
    assert t["verdict"] == "DEFECT"
