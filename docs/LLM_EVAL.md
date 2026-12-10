# LLM explanation evaluation: not run (template-only submission)

**Status:** no LLM was used for any explanation in this submission: not on the demo page, not in the video,
not in the proposal. Every English and Arabic explanation comes from the bilingual template in
`adaptedge/explain.py`, which `web/js/explain.js` reproduces word for word.

## Why

The planned comparison was 2–3 Gemini models on 20 recorded test traces, scored by our grounding
validator. It could not run. The project's API key lists the models (`gemini-3.5-flash`,
`gemini-3.5-flash-lite`, `gemini-2.5-flash`), but every generation call returned:

> 403 PERMISSION_DENIED: the Gemini API free tier is not available for this project; billing required.

Enabling billing would cost money, so we asked the team lead, who chose **template-only explanations**.
Evidence: `outputs/llm/access_check.json`. No LLM call succeeded, so no LLM numbers exist and none are
reported.

## What is in place and tested

| Component | File | Status |
|---|---|---|
| Fact sheet built only from the structured decision trace | `adaptedge/explain.py: facts_from_trace` | tested |
| Bilingual template (English + Modern Standard Arabic) | `template_explanation`, `web/js/explain.js` | tested; identical text in Python and JS |
| Validator: every number must appear in the fact sheet (Western or Arabic-Indic digits), the verdict must be stated, no other verdict word | `validate` | tested (`tests/test_explain.py`) |
| Strict grounded system prompt, JSON output, temperature 0.2 | `SYSTEM_PROMPT`, `gemini_explain` | implemented, **not exercised** (no API access) |
| Local live mode: FastAPI `/api/explain` with validator and template fallback | `adaptedge/server.py` | runs; with no working key, it always returns the template |
| Comparison harness | `scripts/llm_eval.py` | implemented; stops with a clear message on 403/billing errors |

**Design rule (holds with or without an LLM):** the language layer only explains a decision the planner
has already made. It reads the trace after the verdict is fixed and cannot change PASS / DEFECT / REVIEW.
Any LLM output that fails validation is replaced by the template.

## How to run the comparison later

1. Enable billing for the key's Google Cloud project (https://aistudio.google.com/billing).
2. Put the key in `.env` as `GEMINI_API_KEY=...` (git-ignored).
3. Run `python scripts/llm_eval.py gemini-3.5-flash gemini-3.5-flash-lite gemini-2.5-flash`.
   This writes `outputs/llm/llm_eval.json` (grounded-pass rate, errors and latency per model) and
   `llm_examples.json`.
