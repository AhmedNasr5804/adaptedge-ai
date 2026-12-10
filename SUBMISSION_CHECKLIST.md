# Submission checklist (deadline: 10 December 2026)

Application form: https://www.arabou.edu.kw/AI-summit-2026/hackathon.html

| Item | Where | Status | Owner |
|---|---|---|---|
| Demo video ≤ 5:00 (English) | `video/AdaptEdge_demo_EN.mp4` | see final report | agent |
| Arabic version + subtitles | `video/AdaptEdge_demo_AR.mp4`, `video/subtitles_ar.srt` | see final report | agent |
| Demo link (GitHub Pages) | needs Ahmed's approval to make the repo public | **pending approval** | Ahmed |
| GitHub link (optional) | `AhmedNasr5804/adaptedge-ai` (proposed) | **pending approval** | Ahmed |
| Proposal in the organiser's template | `docs/PROPOSAL.md` (default headings; paste into the official template) | drafted | Ahmed to paste |
| **Signed faculty endorsement** | signed by Dr. Mohamed Tolba | **NOT AN AGENT TASK** | Ahmed + supervisor |
| Team eligibility (3–5 members, ≥ 2 enrolled AOU students) | form | verify | Ahmed |

Before you press submit:

1. Watch the whole video once with sound and check that it is under 5:00.
2. Open the demo URL in a private window, click **Inspect board**, and check the Results tab.
3. Check that every number in the proposal appears in `outputs/eval/summary.json` or `outputs/predictors/report.json`.
4. Attach the endorsement letter.
5. Know the honest caveats before judges ask: one test board accounts for all AdaptEdge misses; about 30% of boards
   go to human review; the INT8 tool is broken (kept on purpose); the demo runs policy v2 (post-test latency-table
   fix, validated on validation only); the CPU-load "replay" mode on the page is labelled SIMULATED; no LLM output
   is used (Gemini needed paid billing). All are listed in `docs/LIMITATIONS.md`.
6. Make sure `.env` (with the Gemini key) is never committed or uploaded. It is git-ignored, and
   `.env.example` holds no key.
