"""WP5: Perceive -> Predict -> Plan -> Execute -> Verify, with one bounded retry and REVIEW fallback.

The retry rule is a documented conservative heuristic (ambiguous evidence -> try one untried feasible
action); it is NOT a learned value-of-information estimator.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .registry import ACTION_IDS

SHORT = {"fast_fp32": "FAST", "fast_int8": "INT8", "enhanced_fast": "ENHANCED", "highres_resnet": "HIGHRES"}


@dataclass
class PolicyConfig:
    c_fn: float = 50.0          # cost of a missed defect (auto-PASS of a defective board)
    c_fp: float = 5.0           # cost of a false reject
    c_review: float = 3.0       # cost of sending a board to a human
    lambda_latency: float = 0.5
    lambda_cpu: float = 0.25
    latency_ref_ms: float = 50.0
    cpu_ref_ms: float = 50.0
    risk_tolerance: float = 0.02   # max joint P(FN) upper bound per automatic decision
    reserve_ms: float = 3.0        # overhead reserve for verify/trace
    max_attempts: int = 2          # first attempt + at most one retry
    latency_scale: dict = field(default_factory=dict)  # per-action host calibration (browser); default 1.0
    thresholds: dict = field(default_factory=dict)     # per-action {"pass": t_low, "defect": t_high}


def _finite(*xs):
    return all(isinstance(x, (int, float, np.floating)) and math.isfinite(float(x)) for x in xs)


class Agent:
    def __init__(self, predictors, executor, cfg: PolicyConfig):
        self.pred, self.ex, self.cfg = predictors, executor, cfg

    # ------------------------------------------------------------------ predict + plan
    def score_candidates(self, q: dict, probe_ratio: float, remaining_ms: float, tried: list[str]) -> list[dict]:
        c = self.cfg
        out = []
        try:
            probs = self.pred.outcome_all(q) if hasattr(self.pred, "outcome_all") else None
        except Exception:
            probs = None  # per-action path below records the failure
        for a in ACTION_IDS:
            row = {"action": a}
            if a in tried:
                row.update(status="excluded", reason=f"{SHORT[a]}_EXCLUDED_ALREADY_TRIED")
                out.append(row)
                continue
            try:
                p = probs[a] if probs is not None else self.pred.outcome_probs(q, a)
                p50, p95 = self.pred.latency_q(a, probe_ratio)
                s = float(c.latency_scale.get(a, 1.0))
                p50, p95 = p50 * s, p95 * s
                cpu = self.pred.cpu_ms(a) * s
            except Exception as e:  # predictor failure -> this candidate is not usable
                row.update(status="excluded", reason=f"{SHORT[a]}_EXCLUDED_PREDICTOR_ERROR", error=str(e))
                out.append(row)
                continue
            pfn, pfp = float(p[2]), float(p[1])
            if not _finite(pfn, pfp, p50, p95, cpu):
                row.update(status="excluded", reason=f"{SHORT[a]}_EXCLUDED_NAN_ESTIMATE")
                out.append(row)
                continue
            risk = c.c_fn * pfn + c.c_fp * pfp
            risk_upper = pfn + float(getattr(self.pred, "risk_margin", 0.0))
            J = risk + c.lambda_latency * p50 / c.latency_ref_ms + c.lambda_cpu * cpu / c.cpu_ref_ms
            row.update(p_tn=float(p[0]), p_fp=pfp, p_fn=pfn, p_tp=float(p[3]), risk_cost=risk, risk_upper_fn=risk_upper,
                       p50_ms=p50, p95_ms=p95, cpu_ms=cpu, J=J)
            if p95 + c.reserve_ms > remaining_ms:
                row.update(status="excluded", reason=f"{SHORT[a]}_EXCLUDED_P95_OVER_BUDGET")
            elif risk_upper > c.risk_tolerance:
                row.update(status="excluded", reason=f"{SHORT[a]}_EXCLUDED_RISK_OVER_TOLERANCE")
            else:
                row.update(status="feasible", reason=f"{SHORT[a]}_FEASIBLE")
            out.append(row)
        return out

    def plan(self, cands: list[dict]) -> tuple[str | None, str]:
        feas = [r for r in cands if r["status"] == "feasible"]
        if not feas:
            return None, "REVIEW_NO_FEASIBLE_ACTION"
        best = min(feas, key=lambda r: r["J"])
        if best["J"] >= self.cfg.c_review:
            return None, "REVIEW_CHEAPER_THAN_BEST_ACTION"
        best["status"] = "selected"
        best["reason"] = f"{SHORT[best['action']]}_SELECTED_MIN_COST"
        for r in feas:
            if r is not best:
                r["status"] = "not_selected"
                r["reason"] = f"{SHORT[r['action']]}_FEASIBLE_HIGHER_COST"
        return best["action"], best["reason"]

    # ------------------------------------------------------------------ verify
    def verify(self, action: str, p: float) -> str:
        th = self.cfg.thresholds.get(action, {"pass": 0.5, "defect": 0.5})
        if not _finite(p):
            return "AMBIGUOUS"
        if p >= th["defect"]:
            return "DEFECT"
        if p <= th["pass"]:
            return "PASS"
        return "AMBIGUOUS"

    # ------------------------------------------------------------------ full loop
    def inspect(self, img, deadline_ms: float, probe_ratio: float | None = None, perceive_fn=None) -> dict:
        t0 = time.perf_counter()
        elapsed = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731
        trace = {"deadline_ms": deadline_ms, "risk_tolerance": self.cfg.risk_tolerance, "steps": [], "attempts": [],
                 "reason_codes": []}
        from .registry import perceive
        from .workload import load_probe

        # Perceive
        try:
            q, q_ms = (perceive_fn or perceive)(img)
            if probe_ratio is None:
                probe_ratio = load_probe() / getattr(self, "idle_probe_ms", 1.0)
        except Exception as e:
            return self._final(trace, "REVIEW", ["REVIEW_PERCEPTION_FAILED"], elapsed(), error=str(e))
        trace["state"] = {**q, "probe_ratio": probe_ratio}
        trace["steps"].append({"step": "perceive", "ms": q_ms})
        tried: list[str] = []
        codes: list[str] = []
        for attempt in range(self.cfg.max_attempts):
            remaining = deadline_ms - elapsed()
            if not _finite(remaining) or remaining <= 0:
                codes.append("REVIEW_BUDGET_EXHAUSTED")
                return self._final(trace, "REVIEW", codes, elapsed())
            cands = self.score_candidates(q, probe_ratio, remaining, tried)
            action, why = self.plan(cands)
            codes += [r["reason"] for r in cands if r["status"] == "excluded" and "ALREADY_TRIED" not in r["reason"]]
            trace["steps"].append({"step": "plan", "attempt": attempt, "remaining_ms": remaining, "candidates": cands,
                                   "selected": action, "reason": why})
            if action is None:
                codes.append(why)
                return self._final(trace, "REVIEW", codes, elapsed())
            codes.append(why)
            # Execute
            try:
                res = self.ex.run(action, img)
            except Exception as e:
                tried.append(action)
                codes.append(f"{SHORT[action]}_TOOL_FAILURE")
                trace["attempts"].append({"action": action, "error": str(e)})
                continue
            tried.append(action)
            v = self.verify(action, res["prob_defect"])
            trace["attempts"].append({"action": action, "prob_defect": res["prob_defect"], "exec_ms": res["exec_ms"],
                                      "verdict": v})
            trace["steps"].append({"step": "verify", "attempt": attempt, "action": action, "result": v,
                                   "prob_defect": res["prob_defect"]})
            if v in ("PASS", "DEFECT"):
                codes.append(f"{v}_CONFIDENT_{SHORT[action]}")
                return self._final(trace, v, codes, elapsed(), action=action, prob=res["prob_defect"])
            if attempt + 1 < self.cfg.max_attempts:
                codes.append(f"RETRY_{SHORT[action]}_LOW_CONFIDENCE")
        codes.append("REVIEW_AMBIGUOUS_AFTER_RETRY" if len(tried) > 1 else "REVIEW_AMBIGUOUS_EVIDENCE")
        return self._final(trace, "REVIEW", codes, elapsed())

    def _final(self, trace, verdict, codes, ms, action=None, prob=None, error=None):
        trace.update(verdict=verdict, reason_codes=codes, elapsed_ms=ms, final_action=action, final_prob=prob,
                     deadline_violated=ms > trace["deadline_ms"], actions_executed=[a["action"] for a in trace["attempts"]])
        if error:
            trace["error"] = error
        return trace


def config_dict(cfg: PolicyConfig) -> dict:
    return asdict(cfg)
