"""Convert the sealed test-evaluation outputs into web/data/results.json input (outputs/eval/web_results.json).

Every number is copied from outputs/eval/summary.json and eval_run.json; nothing is computed by hand here.
NaN is written as null (browser JSON cannot parse NaN).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "eval"


def clean(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def main(eval_dir: Path = EVAL):
    s = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8").replace("NaN", "null"))
    run = json.loads((eval_dir / "eval_run.json").read_text(encoding="utf-8").replace("NaN", "null"))
    order = ["always_fast_fp32", "always_fast_int8", "always_enhanced", "always_highres", "cascade_fast_to_highres"]
    order += sorted([p for p in s["overall"] if p.startswith("adaptedge")], key=lambda p: float(p.split("@")[1][:-2]))
    overall = {p: s["overall"][p] for p in order if p in s["overall"]}
    out = {
        "split": run.get("split", "test"),
        "date": run.get("finished_at", "")[:10],
        "images": run.get("images"),
        "defects": run.get("defects"),
        "conditions": run.get("conditions"),
        "loads": run.get("loads"),
        "deadlines_ms": run.get("deadlines_ms"),
        "episodes_per_policy": next(iter(overall.values()))["n"],
        "policy_sha256": run.get("policy_sha256"),
        "overall": overall,
        "by_load": s.get("by_load"),
        "deadline_violation": s.get("deadline_violation"),
        "adaptedge_actions": s.get("adaptedge_actions"),
        "plots": [
            {"file": "results/risk_vs_latency.png", "caption": "Defects auto-passed (false-accept) vs mean latency, 95% CI"},
            {"file": "results/p95_by_load.png", "caption": "P95 end-to-end latency by CPU load"},
            {"file": "results/adaptedge_actions.png", "caption": "Which tool AdaptEdge chose, by condition"},
        ],
        "notes": [s.get("notes", ""), ("Source: outputs/eval/summary.json (sealed test split, evaluated once after the policy was frozen)." if run.get("split") == "test" else f"Source: {eval_dir.as_posix()}/summary.json (split: {run.get('split')}; NOT the test split)")],
    }
    extra = eval_dir / "web_notes.json"
    if extra.exists():
        e = json.loads(extra.read_text(encoding="utf-8"))
        out["notes"] += e.get("notes", [])
        out["limitations"] = e.get("limitations", [])
    (eval_dir / "web_results.json").write_text(json.dumps(clean(out), indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", eval_dir / "web_results.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else EVAL)
