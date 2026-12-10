"""Compare explanation generators on ~20 real agent traces (sealed-test eval traces; explanations never
affect decisions). Writes outputs/llm/llm_eval.json, outputs/llm/llm_examples.json and docs/LLM_EVAL.md.
Requires GEMINI_API_KEY in .env. Usage: python scripts/llm_eval.py [model ...]"""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from adaptedge.explain import facts_from_trace, gemini_explain, template_explanation, validate  # noqa: E402

load_dotenv(ROOT / ".env")
OUTD = ROOT / "outputs" / "llm"


def pick_traces(n=20):
    rows = [json.loads(l) for l in open(ROOT / "outputs" / "eval" / "traces.jsonl", encoding="utf-8")]
    rng = random.Random(42)
    by = {}
    for r in rows:
        key = (r["verdict"], len(r.get("attempts", [])) > 1)
        by.setdefault(key, []).append(r)
    out = []
    keys = sorted(by)
    while len(out) < n and any(by.values()):
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop(rng.randrange(len(by[k]))))
    return out


def available_models():
    from google import genai

    c = genai.Client()
    names = [m.name.replace("models/", "") for m in c.models.list()
             if "generateContent" in (getattr(m, "supported_actions", None) or [])]
    return names


def main(models):
    OUTD.mkdir(parents=True, exist_ok=True)
    avail = available_models()
    (OUTD / "available_models.json").write_text(json.dumps(avail, indent=2))
    if not models:
        text = [m for m in avail if m.startswith("gemini") and not any(x in m for x in ("tts", "image", "embedding", "live", "audio", "exp"))]
        flash = sorted([m for m in text if "flash" in m and "lite" not in m and "preview" not in m])
        lite = sorted([m for m in text if "flash-lite" in m and "preview" not in m])
        models = [x[-1] for x in (flash, lite) if x][:2]
    print("models:", models)
    traces = pick_traces()
    results = {"template": []}
    for m in models:
        results[m] = []
    examples = []
    for i, t in enumerate(traces):
        f = facts_from_trace(t)
        tm = template_explanation(f)
        ok, pr = validate(tm, f)
        results["template"].append({"ok": ok, "problems": pr})
        for m in models:
            for k in range(3):
                try:
                    e = gemini_explain(f, m)
                    break
                except Exception as ex:
                    e = {"en": "", "ar": "", "error": str(ex)[:300]}
                    if "PERMISSION_DENIED" in str(ex) or "billing" in str(ex).lower():
                        raise SystemExit(f"Gemini API refused access ({m}): {str(ex)[:300]}\n"
                                         "No LLM comparison was run; the bilingual template remains the explanation path.")
                    time.sleep(5 * (k + 1))
            ok, pr = validate(e, f)
            results[m].append({"ok": ok, "problems": pr, "latency_s": e.get("latency_s"), "en": e.get("en"),
                               "ar": e.get("ar"), "error": e.get("error")})
            if m == models[0] and ok and len(examples) < 8:
                examples.append({"context": f"{t['condition']} · {t['load_level']} load · deadline {int(t['deadline_ms'])} ms "
                                            f"· verdict {t['verdict']} · ground truth {'defective' if t['label'] else 'normal'}",
                                 "en": e["en"], "ar": e["ar"], "facts": f})
        print(i, t["verdict"], {m: ("ERR" if results[m][-1].get("error") else results[m][-1]["ok"]) for m in results})
    summ = {m: {"n": len(v), "grounded_pass": sum(r["ok"] for r in v),
                "mean_latency_s": (sum(r["latency_s"] or 0 for r in v) / max(1, sum(1 for r in v if r.get("latency_s"))))
                if m != "template" else 0.0,
                "errors": sum(1 for r in v if r.get("error"))} for m, v in results.items()}
    json.dump({"models": models, "summary": summ, "results": results, "n_traces": len(traces)},
              open(OUTD / "llm_eval.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump({"model": models[0] if models else "none", "pass": summ.get(models[0], {}).get("grounded_pass", 0),
               "items": examples}, open(OUTD / "llm_examples.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
