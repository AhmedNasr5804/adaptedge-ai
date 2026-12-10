"""Grounding validator: LLM text with invented numbers or a different verdict must be rejected."""
from adaptedge.explain import facts_from_trace, template_explanation, validate

TRACE = {
    "deadline_ms": 60.0, "risk_tolerance": 0.02, "elapsed_ms": 9.4, "verdict": "PASS",
    "reason_codes": ["HIGHRES_EXCLUDED_P95_OVER_BUDGET", "FAST_SELECTED_MIN_COST", "PASS_CONFIDENT_FAST"],
    "steps": [{"step": "plan", "remaining_ms": 55.2, "candidates": [
        {"action": "fast_fp32", "status": "selected", "reason": "FAST_SELECTED_MIN_COST", "p_fn": 0.004, "p95_ms": 8.1},
        {"action": "highres_resnet", "status": "excluded", "reason": "HIGHRES_EXCLUDED_P95_OVER_BUDGET", "p_fn": 0.002, "p95_ms": 71.0}]}],
    "attempts": [{"action": "fast_fp32", "prob_defect": 0.03, "verdict": "PASS"}],
}


def test_template_is_grounded():
    f = facts_from_trace(TRACE)
    ok, problems = validate(template_explanation(f), f)
    assert ok, problems


def test_invented_number_rejected():
    f = facts_from_trace(TRACE)
    bad = {"en": "Verdict: PASS. Accuracy is 99.7% on this line.", "ar": "الحكم PASS بدقة 99.7%."}
    ok, problems = validate(bad, f)
    assert not ok and any("99.7" in p for p in problems)


def test_changed_verdict_rejected():
    f = facts_from_trace(TRACE)
    bad = {"en": "Verdict: DEFECT.", "ar": "الحكم DEFECT."}
    assert not validate(bad, f)[0]


def test_arabic_indic_digits_checked():
    f = facts_from_trace(TRACE)
    bad = {"en": "Verdict: PASS.", "ar": "الحكم PASS والزمن ٤٢ مللي ثانية."}
    assert not validate(bad, f)[0]
