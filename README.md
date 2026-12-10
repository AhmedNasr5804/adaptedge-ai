# AdaptEdge AI

**Risk-aware autonomous edge intelligence for industrial visual inspection.**
Arab Open University AI Summit 2026 Hackathon: Agentic AI & Autonomous Intelligent Systems track.

> Research prototype. Humans remain responsible for production decisions.

Most inspection lines run one fixed neural network on every board, whatever the lighting or the machine's
load. AdaptEdge treats each model as a **tool**. For every board, an agent:

1. **observes** image quality and live CPU availability;
2. **predicts** the miss risk and tail latency of four inspection tools, using learned and calibrated predictors;
3. **plans**: it picks the cheapest tool that meets both the deadline *and* the risk tolerance;
4. **executes** that tool with real ONNX Runtime inference;
5. **verifies** the evidence, retries at most once, and returns **REVIEW** to a human when no safe automatic
   decision exists.

Each decision is explained in **English and Arabic** from the structured decision trace. The explanation cannot
change the verdict, and a validator rejects any number that is not in the trace. **This submission uses only the
bilingual template:** an optional Gemini mode is implemented, but the API project required paid billing, which we did
not enable. No LLM output appears in the demo or the video ([docs/LLM_EVAL.md](docs/LLM_EVAL.md)).

## Results (measured, logged)

**Sealed test split, evaluated once after freezing policy v1** (`outputs/eval/`; plan pre-registered in
`outputs/policy/eval_plan.json`; access log `outputs/eval/TEST_ACCESS_LOG.json`). 166 test boards (15 defective)
× 7 visual conditions (two of them held-out combinations never profiled) × 2 CPU loads (idle; 16 busy processes),
with real ONNX Runtime inference on a laptop CPU (i7-12650H, 2 threads). 95% cluster-bootstrap CIs over boards.

| Policy | Defects auto-passed [95% CI] | Defects caught automatically | Sent to human review | False-reject | P50 ms | P95 ms |
|---|---|---|---|---|---|---|
| always fast FP32 | 20.0% [5.6, 38.5] | 80.0% | 0% | 4.4% | 3.2 | 4.1 |
| always INT8 (broken, see limitations) | 1.0% [0, 3.1] | 99.0% | 0% | 99.2% | 8.7 | 17.6 |
| always enhanced (CLAHE) | 45.7% [28.6, 65.1] | 54.3% | 0% | 0.8% | 6.1 | 33.3 |
| always high-res ResNet-18 | 30.5% [15.6, 49.2] | 69.5% | 0% | 1.8% | 97.3 | 145.5 |
| cascade fast → ResNet | 14.3% [0, 31.7] | 85.7% | 0% | 5.0% | 3.3 | 112.5 |
| **AdaptEdge @ 150 ms** | **6.7% [0, 22.2]** | 37.1% | 29.5% | 2.0% | 15.2 | 60.9 |
| **AdaptEdge @ 50 ms** | **6.2% [0, 20.6]** | 34.3% | 33.0% | 2.0% | 14.5 | 61.8 |

What this does and does not show:

- **Fewer defects auto-passed, paid for with human review.** Every AdaptEdge false accept comes from **one** defective
  board (`pcb1_anomaly_086`), which the fast model scores as normal in every condition. On the held-out
  blur + low-light combination, AdaptEdge sent 98% of boards to review; always-ResNet auto-passed every defective
  board there.
- **Wide intervals.** With 15 defective boards, the CIs overlap. This is evidence of a risk/coverage trade-off, not
  a proven superiority.
- **Latency includes the agent's own perception, telemetry and planning** (about 6–7 ms per board at idle). Under heavy load, adaptedge@50ms missed its
  own deadline in 9.6% of episodes (all under heavy load), caused by the latency-table bug described next.
- **Post-test bug fix (policy v2).** After the test we found that v1's latency lookup table was far too coarse.
  The tabulated P95 covered only 50.8% of profiled latencies. v2 changes only the table (98.7% coverage). The test
  split was not re-run. On the **validation** split, under the identical protocol, v2 cut adaptedge@50ms deadline
  misses from 12.2% to 6.4% (coverage 65% → 45%) and @150ms from 0.3% to 0%. The demo runs v2 and says so.
  See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) item 17.

**Learned predictors vs action-only baselines** (5-fold grouped CV on the profile split, 25,896 measured runs,
`outputs/predictors/report.json`):

- outcome (TN/FP/FN/TP): log-loss 0.325 vs 0.373, Brier 0.158 vs 0.178;
- P95 latency: pinball loss 3.11 vs 8.00, coverage 95.1% (raw model; see the bug note above);
- no forbidden features, and folds are group-disjoint.

**Vision tools** (validation split, mean balanced accuracy over 13 conditions): MobileNetV3 0.904, ResNet-18 0.929.
ONNX parity max |Δ| 1.8e-5 and 2.9e-6. INT8 QDQ collapses to 0.50; nine quantization variants were tried and are
kept as an honest negative result.

**Explanations:** the bilingual template passes the grounding validator on all 4,648 recorded test traces.

## Demo

**Live demo:** https://ahmednasr5804.github.io/adaptedge-ai/ (runs entirely in the browser; no server, no key).

- **Control center:** pick a board, change blur, light, noise and deadline, and watch the agent observe, predict, plan,
  execute and verify, with the reason codes and a bilingual explanation.
- **Production line:** boards ride an animated belt into the inspection station. The agent inspects each one live,
  and its verdict routes the board to *clear*, *defect* or *human review*. The belt is animation; the decisions are
  real (see LIMITATIONS item 18).
- **Results:** the sealed test-split evaluation. **Tour:** `?tour=1` autoplays the narrated demo used in the video.

## Architecture

```mermaid
flowchart LR
  I[Board image] --> P[Perceive<br/>brightness · contrast · blur · noise]
  T[CPU telemetry<br/>load probe] --> P
  R[Deadline · risk tolerance · error costs] --> PL
  P --> PR[Predict per tool<br/>P TN/FP/FN/TP · P50/P95 latency · CPU]
  PR --> PL[Plan<br/>feasible: P95+reserve ≤ budget, P FN+margin ≤ tol<br/>argmin J or REVIEW]
  PL --> X[Execute<br/>ONNX tool registry]
  X --> V[Verify<br/>PASS · DEFECT · ambiguous]
  V -- ambiguous, ≤1 retry, untried tool --> PL
  V --> O[PASS / DEFECT / REVIEW + JSON trace]
  O --> E[Explain AR/EN<br/>grounded template]
```

| Tool | Model | Input | Precision / preprocessing |
|---|---|---|---|
| `fast_fp32` | MobileNetV3-Small | 224 | FP32 |
| `fast_int8` | MobileNetV3-Small | 224 | static QDQ INT8 (per-channel); **accuracy collapsed, kept as a degraded tool** |
| `enhanced_fast` | MobileNetV3-Small | 224 | CLAHE on Lab L (clip 2, 8×8), then FP32 |
| `highres_resnet` | ResNet-18 | 384 | FP32 |

Planner (handbook WP5):
`J(s,a) = C_FN·P(FN|s,a) + C_FP·P(FP|s,a) + λ_L·P50(s,a)/L_ref + λ_C·CPU(a)/C_ref`. An action is feasible when
`P95(s,a) + reserve ≤ remaining budget` and `P(FN|s,a) + margin ≤ tolerance`. The agent takes the argmin of J,
and returns REVIEW if nothing is feasible or if `J ≥ C_review`.

## Repository map

```
adaptedge/      data.py (WP1) · corruptions.py · vision.py (WP2) · registry.py · workload.py · profile.py (WP3)
                predictors.py (WP4) · agent.py (WP5) · evaluate.py (WP6) · explain.py + server.py (LLM layer) · cli.py
tests/          disturbance reproducibility, agent safety cases, predictor leakage/schema
web/            static demo (GitHub Pages): onnxruntime-web, JS ports of features/planner/explanations, production line, tour mode
scripts/        fetch_visa_range.py, build_web.py, llm_eval.py, js_parity_*.{py,mjs}, colab_train.sh (untested)
video/          narration scripts, make_video.py (edge-tts → Playwright → ffmpeg), final MP4s and SRTs
outputs/        manifest, run logs, metrics, predictors, policy, evaluation results (heavy files git-ignored)
docs/           LIMITATIONS.md · PROPOSAL.md · LLM_EVAL.md · SETUP_CLOUD.md
```

## Reproduce (Windows PowerShell)

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m adaptedge doctor
.venv\Scripts\python.exe scripts\fetch_visa_range.py data\raw          # only the pcb1/ byte range of the official tar
.venv\Scripts\python.exe -m adaptedge extract --archive data\raw\visa_pcb1_range.tar
.venv\Scripts\python.exe -m adaptedge prepare; .venv\Scripts\python.exe -m adaptedge verify-data
.venv\Scripts\python.exe -m adaptedge train --arch mobilenet --out outputs/runs/mobilenet_caug_s42 --epochs 15 --lr 1e-3 --corrupt-aug
.venv\Scripts\python.exe -m adaptedge train --arch resnet18 --out outputs/runs/resnet_caug_s42 --epochs 12 --batch 16 --lr 5e-4 --corrupt-aug
.venv\Scripts\python.exe -m adaptedge export --checkpoint outputs/runs/mobilenet_caug_s42/best.pt --output outputs/models/mobilenet.onnx
.venv\Scripts\python.exe -m adaptedge export --checkpoint outputs/runs/resnet_caug_s42/best.pt --output outputs/models/resnet384.onnx
.venv\Scripts\python.exe -m adaptedge quantize; .venv\Scripts\python.exe -m adaptedge freeze-registry
.venv\Scripts\python.exe -m adaptedge val-thresholds
.venv\Scripts\python.exe -m adaptedge profile                           # profile split × 13 conditions × 3 CPU loads
.venv\Scripts\python.exe -m adaptedge predictors
.venv\Scripts\python.exe scripts\freeze_policy.py                       # freezes config + thresholds + hashes
.venv\Scripts\python.exe -m adaptedge eval --deadlines 50 150           # sealed test split, run once (policy v1)
# post-test latency-table fix: outputs/predictors_v2 + outputs/policy_v2, compared with v1 on the validation split
bash outputs/val_compare.sh
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\build_web.py
.venv\Scripts\python.exe -m http.server 8000 -d web                     # offline demo at http://localhost:8000
.venv\Scripts\python.exe -m uvicorn adaptedge.server:app --port 8765    # local mode; uses Gemini only with a billed key, else the template
```

## Licences and attribution

- **Data:** VisA dataset, Amazon Science (Zou et al., *SPot-the-Difference Self-Supervised Pre-training for
  Anomaly Detection and Segmentation*, ECCV 2022), licensed **CC BY 4.0**. Only `pcb1/` is used. Images are
  resized to 512×512, and disturbances are applied programmatically. Raw data is not redistributed in this
  repository. The demo page bundles 10 resized validation images with this attribution.
- **Pretrained weights:** torchvision ImageNet weights (BSD-3-Clause, torchvision).
- **Runtime:** ONNX Runtime and ONNX Runtime Web (MIT).
- **Voices:** Microsoft Edge neural TTS voices via `edge-tts` (see `video/VOICE_LICENCE.md`). No music is used.
- **Code:** MIT (see `LICENSE`).

## Team

- **Ahmed Nasr**: team lead
- **Youssef Allam**: team member
- **Omar Tamer**: team member
- **Dr. Mohamed Tolba**: academic supervisor
