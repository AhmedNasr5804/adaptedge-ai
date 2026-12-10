"""Local live mode: serves the static demo page and a grounded LLM explanation endpoint.

    .venv\\Scripts\\python.exe -m uvicorn adaptedge.server:app --port 8765

The key is read from .env / environment on the server only; it is never sent to the browser.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .common import ROOT
from .explain import gemini_explain, template_explanation, validate

load_dotenv(ROOT / ".env")
app = FastAPI(title="AdaptEdge local live mode")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


class Req(BaseModel):
    facts: dict


@app.get("/api/health")
def health():
    return {"ok": True, "llm": bool(os.environ.get("GEMINI_API_KEY")), "model": MODEL}


@app.post("/api/explain")
def explain_api(req: Req):
    f = req.facts
    tmpl = template_explanation(f)
    if not os.environ.get("GEMINI_API_KEY"):
        return {**tmpl, "fallback_reason": "no key"}
    try:
        e = gemini_explain(f, MODEL)
    except Exception as ex:
        return {**tmpl, "fallback_reason": f"llm error {ex.__class__.__name__}"}
    ok, problems = validate(e, f)
    if not ok:
        return {**tmpl, "fallback_reason": "failed grounding check", "problems": problems}
    return e


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
