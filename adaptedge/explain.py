"""Section 5: grounded bilingual (Arabic/English) operator explanations of planner decisions.

The LLM only *explains* a decision already made. It receives a compact fact sheet derived from the
structured trace, and its output is rejected (template fallback) if it introduces any number that is not
in the fact sheet or does not state the planner's verdict.
"""
from __future__ import annotations

import json
import os
import re
import time

ACTION_EN = {"fast_fp32": "the fast model (MobileNetV3, FP32)", "fast_int8": "the fast quantized model (INT8)",
             "enhanced_fast": "the fast model with low-light enhancement (CLAHE)",
             "highres_resnet": "the high-resolution model (ResNet-18 at 384 px)"}
ACTION_AR = {"fast_fp32": "النموذج السريع (MobileNetV3، دقة FP32)", "fast_int8": "النموذج السريع المكمَّم (INT8)",
             "enhanced_fast": "النموذج السريع مع تحسين الإضاءة (CLAHE)",
             "highres_resnet": "نموذج الدقة العالية (ResNet-18 بدقة 384 بكسل)"}
VERDICT_AR = {"PASS": "سليمة (PASS)", "DEFECT": "معيبة (DEFECT)", "REVIEW": "تُحال إلى مراجعة بشرية (REVIEW)"}
# numbers that legitimately appear inside model names
NAME_NUMBERS = {"3", "18", "384", "224", "8", "32", "50", "95"}  # also P50/P95


def facts_from_trace(t: dict) -> dict:
    plans = [s for s in t.get("steps", []) if s.get("step") == "plan"]
    first = plans[0] if plans else {}
    cands = []
    for c in first.get("candidates", []):
        d = {"action": c["action"], "status": c["status"], "reason": c["reason"]}
        if "p_fn" in c:
            d.update(miss_risk_pct=round(100 * c["p_fn"], 1), p95_ms=round(c["p95_ms"]))
        cands.append(d)
    attempts = [{"action": a["action"], "defect_probability": round(a["prob_defect"], 2), "verdict": a.get("verdict")}
                for a in t.get("attempts", []) if "prob_defect" in a]
    return {
        "verdict": t["verdict"],
        "deadline_ms": round(t["deadline_ms"]),
        "remaining_budget_ms_at_plan": round(first.get("remaining_ms", t["deadline_ms"])),
        "risk_tolerance_pct": round(100 * t.get("risk_tolerance", 0.02), 1),
        "candidates_first_plan": cands,
        "attempts": attempts,
        "retried": len(attempts) > 1,
        "reason_codes": t.get("reason_codes", []),
        "total_time_ms": round(t["elapsed_ms"]),
        "deadline_violated": bool(t.get("deadline_violated")),
    }


def _cap(s):
    return s[:1].upper() + s[1:]


def _pct(x):
    return f"{x:.1f}%"


def template_explanation(f: dict) -> dict:
    v = f["verdict"]
    cands = {c["action"]: c for c in f["candidates_first_plan"]}
    sel = next((c for c in f["candidates_first_plan"] if c["status"] == "selected"), None)
    excl = [c for c in f["candidates_first_plan"] if c["status"] == "excluded" and "p95_ms" in c]
    en, ar = [], []
    en.append(f"Verdict: {v}.")
    ar.append(f"الحكم: اللوحة {VERDICT_AR[v]}.")
    if sel:
        en.append(f"The agent chose {ACTION_EN[sel['action']]}: lowest expected cost among feasible options, with "
                  f"predicted miss risk {_pct(sel['miss_risk_pct'])} and predicted P95 time {sel['p95_ms']} ms "
                  f"within the {f['remaining_budget_ms_at_plan']} ms budget.")
        ar.append(f"اختار الوكيل {ACTION_AR[sel['action']]} لأنه الأقل تكلفة متوقعة بين الخيارات الممكنة، باحتمال "
                  f"تفويت عيب متوقع {_pct(sel['miss_risk_pct'])} وزمن P95 متوقع {sel['p95_ms']} مللي ثانية ضمن "
                  f"الميزانية المتاحة {f['remaining_budget_ms_at_plan']} مللي ثانية.")
    for c in excl[:2]:
        if c["reason"].endswith("P95_OVER_BUDGET"):
            en.append(f"{_cap(ACTION_EN[c['action']])} was excluded: its predicted P95 time ({c['p95_ms']} ms) "
                      f"exceeds the remaining budget.")
            ar.append(f"استُبعد {ACTION_AR[c['action']]} لأن زمنه المتوقع P95 ({c['p95_ms']} مللي ثانية) يتجاوز "
                      f"الميزانية المتبقية.")
        elif c["reason"].endswith("RISK_OVER_TOLERANCE"):
            en.append(f"{_cap(ACTION_EN[c['action']])} was excluded: predicted miss risk "
                      f"{_pct(c['miss_risk_pct'])} is above the {_pct(f['risk_tolerance_pct'])} tolerance.")
            ar.append(f"استُبعد {ACTION_AR[c['action']]} لأن خطر تفويت العيب المتوقع {_pct(c['miss_risk_pct'])} "
                      f"أعلى من الحد المسموح {_pct(f['risk_tolerance_pct'])}.")
    att = f["attempts"]
    if f["retried"]:
        en.append(f"The first result was inconclusive (defect probability {att[0]['defect_probability']:.2f}), so the "
                  f"agent retried once with {ACTION_EN[att[1]['action']]}.")
        ar.append(f"كانت النتيجة الأولى غير حاسمة (احتمال العيب {att[0]['defect_probability']:.2f})، فأعاد الوكيل "
                  f"المحاولة مرة واحدة باستخدام {ACTION_AR[att[1]['action']]}.")
    if v == "REVIEW":
        if any(c.startswith("REVIEW_NO_FEASIBLE") or c == "REVIEW_BUDGET_EXHAUSTED" for c in f["reason_codes"]):
            en.append("No automatic option met both the deadline and the risk tolerance, so the board goes to a human "
                      "inspector instead of a guess.")
            ar.append("لم يحقق أي خيار تلقائي شرطَي الزمن والخطر معاً، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.")
        elif "REVIEW_CHEAPER_THAN_BEST_ACTION" in f["reason_codes"]:
            en.append("Every remaining automatic option had a higher expected cost than a human review, so the board goes to a human inspector instead of a guess.")
            ar.append("كانت التكلفة المتوقعة لكل خيار تلقائي متبقٍّ أعلى من تكلفة المراجعة البشرية، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.")
        else:
            en.append("The evidence stayed inconclusive, so the board goes to a human inspector instead of a guess.")
            ar.append("بقيت الأدلة غير حاسمة، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.")
    elif att:
        en.append(f"Final defect probability {att[-1]['defect_probability']:.2f}; total time {f['total_time_ms']} ms.")
        ar.append(f"احتمال العيب النهائي {att[-1]['defect_probability']:.2f}، والزمن الكلي {f['total_time_ms']} مللي ثانية.")
    return {"en": " ".join(en), "ar": " ".join(ar), "source": "template"}


# ----------------------------------------------------------------------------- validator

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text.translate(_AR_DIGITS))


def _fact_numbers(f: dict) -> set[float]:
    vals = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            vals.add(round(float(x), 2))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(f)
    vals |= {float(n) for n in NAME_NUMBERS}
    return vals


def validate(expl: dict, f: dict) -> tuple[bool, list[str]]:
    allowed = _fact_numbers(f)
    problems = []
    for lang in ("en", "ar"):
        txt = expl.get(lang, "")
        if not txt.strip():
            problems.append(f"{lang}: empty")
            continue
        if f["verdict"] not in txt:
            problems.append(f"{lang}: verdict {f['verdict']} not stated")
        for other in {"PASS", "DEFECT", "REVIEW"} - {f["verdict"]}:
            if re.search(rf"\b{other}\b", txt):
                problems.append(f"{lang}: mentions other verdict {other}")
        for n in _numbers(txt):
            if round(float(n), 2) not in allowed:
                problems.append(f"{lang}: ungrounded number {n}")
    return (not problems), problems


# ----------------------------------------------------------------------------- LLM

SYSTEM_PROMPT = """You explain decisions made by an automated PCB inspection planner to factory operators.
Rules (strict):
1. Use ONLY facts in the JSON fact sheet. Do not add causes, numbers, percentages or advice that are not in it.
2. Never change, soften or second-guess the verdict. State it exactly as PASS, DEFECT or REVIEW.
3. If the verdict is REVIEW, say the board is deferred to a human inspector and why, using the reason codes.
4. If something is uncertain in the facts, say "uncertain"; do not speculate.
5. Copy numbers exactly as written in the fact sheet (same rounding). Do not compute new numbers.
6. Write 2-3 short sentences in English, and the same content in clear Modern Standard Arabic using Western
   digits (0-9) and keeping the verdict word (PASS/DEFECT/REVIEW) in Latin letters.
Return JSON only: {"en": "...", "ar": "..."}"""


def gemini_explain(f: dict, model: str, api_key: str | None = None, timeout: float = 30.0) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents="FACT SHEET:\n" + json.dumps(f, ensure_ascii=False),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2,
                                           response_mime_type="application/json"),
    )
    out = json.loads(resp.text)
    return {"en": out.get("en", ""), "ar": out.get("ar", ""), "source": model,
            "latency_s": round(time.perf_counter() - t0, 2)}


def explain(trace: dict, model: str | None = None) -> dict:
    """Grounded explanation with guaranteed fallback. Never raises; never alters the verdict."""
    f = facts_from_trace(trace)
    tmpl = template_explanation(f)
    model = model or os.environ.get("GEMINI_MODEL")
    if not model or not os.environ.get("GEMINI_API_KEY"):
        return {**tmpl, "validated": True, "fallback_reason": "no LLM configured"}
    try:
        e = gemini_explain(f, model)
    except Exception as ex:  # network/quota/format errors fall back to the template
        return {**tmpl, "validated": True, "fallback_reason": f"llm error: {ex.__class__.__name__}"}
    ok, problems = validate(e, f)
    if not ok:
        return {**tmpl, "validated": True, "fallback_reason": "llm output failed grounding check", "rejected": e,
                "problems": problems}
    return {**e, "validated": True}
