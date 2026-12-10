"""Freeze the planner configuration (costs, tolerance, verifier thresholds) + artifact hashes BEFORE the test run.
Every value here is chosen on train/validation/profile data only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptedge.agent import PolicyConfig  # noqa: E402
from adaptedge.common import OUT, read_json  # noqa: E402
from adaptedge.evaluate import freeze_policy  # noqa: E402

th = read_json(OUT / "policy" / "thresholds.json")
cfg = PolicyConfig(
    c_fn=50.0, c_fp=5.0, c_review=3.0,          # handbook worked example
    lambda_latency=0.5, lambda_cpu=0.25, latency_ref_ms=50.0, cpu_ref_ms=50.0,
    risk_tolerance=float(sys.argv[1]) if len(sys.argv) > 1 else 0.02,
    reserve_ms=3.0, max_attempts=2,
    thresholds={a: {"pass": v["pass"], "defect": v["defect"]} for a, v in th.items()},
)
print(freeze_policy(cfg))
