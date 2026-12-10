# AdaptEdge AI: proposal

*Arab Open University AI Summit 2026 Hackathon, Agentic AI & Autonomous Intelligent Systems track.*
*Default headings (problem, solution, AI methodology, innovation, impact, scalability, team, plan to finals).
Paste each section into the matching field of the organiser's template.*

## 1. Problem

Automated optical inspection lines usually run one fixed neural network on every printed circuit board. That
model gets the same resolution, preprocessing and compute budget whether the lighting is good or poor and
whether the inspection computer is idle or overloaded. The result is wasted computation on easy boards, missed
defects on hard ones, and silent failures when the system cannot finish in time. Quality engineers have no
visibility into *why* a decision was taken, or when a decision should not be automated at all.

## 2. Solution

AdaptEdge AI is a local, CPU-based inspection agent that decides **how much computation each board needs**.
For each board it:

1. observes image quality (brightness, contrast, blur, noise) and live CPU availability;
2. predicts, for each of four inspection tools, the probability of a missed defect or false reject and the
   median and 95th-percentile latency;
3. chooses the cheapest tool that satisfies both the production deadline and a risk tolerance;
4. runs it with ONNX Runtime;
5. verifies the evidence, retries once with a different tool if the result is ambiguous, and otherwise hands
   the board to a human (REVIEW).

Every decision produces a structured JSON trace with reason codes (for example
`HIGHRES_EXCLUDED_P95_OVER_BUDGET`), plus a short Arabic and English explanation for the operator.

**Measured result (sealed test split, evaluated once).** 166 boards (15 defective) × 7 visual conditions × 2 CPU
loads, real inference:

- AdaptEdge auto-passed **6.7%** of defective-board episodes (95% CI 0–22%). For comparison: always-fast 20.0%,
  always-high-res ResNet 30.5%, fast→ResNet cascade 14.3%.
- All of AdaptEdge's misses are a single board that the fast model confidently scores as normal.
- **The price:** about 30% of boards go to human review, and median latency is 15 ms (agent overhead included)
  against 3 ms for the fast model alone and 97 ms for the ResNet.
- Mean CPU time per board: 140 ms vs 670 ms for always-ResNet.
- With 15 defective boards the intervals overlap, so we present this as a risk/coverage trade-off, not proven
  superiority. All numbers are in `outputs/eval/summary.json`.

## 3. Demo today: what works and what is not built yet

**Try it:** https://ahmednasr5804.github.io/adaptedge-ai/. It runs in any desktop browser with no install,
account or server; the first visit downloads about 60 MB of models. Nothing is pre-recorded: every verdict is
computed live on the visitor's own computer.

**Works today**

- **Control center (Fig. 1):** pick one of 10 VisA PCB1 validation boards, add blur, low light or noise, and set
  the deadline, risk limit and error costs. The agent measures the image and the CPU, predicts each tool's miss
  risk and latency, picks a tool or none, runs real ONNX inference and checks the result. It returns PASS, DEFECT
  or REVIEW with reason codes and an English and Arabic explanation built from its decision trace.
- **Production line (Fig. 2):** boards ride an animated belt. Each is inspected live, and its verdict routes it to
  clear, defect or human review. The belt is animation; the decisions are real.
- **Results (Fig. 3):** the sealed test split, evaluated once. AdaptEdge auto-passed 6.7% of defective boards,
  against 20.0% for the fast model alone and 30.5% for the ResNet alone, at the cost of sending about 30% of boards
  to human review.

**Not built yet**

- No camera, PLC or conveyor connection: the input is dataset images. Only one product (PCB1) and one profiled CPU.
- The review lane ends at a label: there is no reviewer queue or feedback loop yet.
- The INT8 tool is broken (kept as a known failure), and explanations use a template, not an LLM.
- **No real users yet.** Only our team has used it, and our supervisor has reviewed it. Because it is a public
  link, anyone can test it today. Our next step is to test it with quality engineers on a real line.

![Fig. 1: Control center: a defective board under blur and low light goes to human review, with reason codes and an English and Arabic explanation](img/demo_control_center.png)

![Fig. 2: Production line: each board is routed by a live agent decision to clear, defect or human review](img/demo_production_line.png)

![Fig. 3: Results tab: the sealed test-split evaluation with 95% confidence intervals](img/demo_results.png)

## 4. AI methodology

- **Data:** VisA PCB1 (1,104 images: 1,004 normal and 100 anomalous; CC BY 4.0). Stratified splits with seed
  42: train 60%, validation 10%, profile 15%, sealed test 15%. A deterministic disturbance suite (blur,
  darkness, noise, JPEG at three levels each) plus two combined conditions held out for test only.
- **Tools:** MobileNetV3-Small (224 px) and ResNet-18 (384 px), fine-tuned from ImageNet with weighted
  cross-entropy, AdamW and corruption augmentation. Checkpoints were selected on validation balanced accuracy
  only (mean over 13 conditions: 0.904 and 0.929). Both were exported to ONNX (parity max |Δ| ≤ 1.8e-5).
  MobileNet also has a static INT8 (QDQ) build, whose accuracy collapsed (BA 0.50 after nine quantization
  variants). We kept it as a degraded tool, so the planner must learn to avoid it. A fourth tool applies CLAHE
  low-light enhancement before MobileNet.
- **Profiling:** every tool was run on the profile split (166 images) under 13 visual conditions and three
  real CPU-load levels (0, 8 and 16 busy processes): 25,896 measured runs with outcomes and timings.
- **Learned predictors:** gradient-boosted trees (LightGBM) predict the joint outcome distribution
  (TP/TN/FP/FN) per state and tool, with grouped cross-validation by source image and sigmoid calibration. They
  were compared against an action-only empirical baseline (log-loss 0.325 vs 0.373; Brier 0.158 vs 0.178).
  LightGBM quantile regression predicts P50/P95 latency from a CPU-probe ratio and the tool (pinball loss 3.11
  vs 8.00). Monotonicity in load is enforced through a lookup table. A coarse grid in that table was found
  after the test and fixed (policy v2, validated on the validation split only; see LIMITATIONS item 17).
- **Planner:** constrained expected-cost minimisation with asymmetric error costs, explicit REVIEW cost,
  a feasibility check on tail latency and risk, and one bounded retry that never repeats a tried tool.
- **Evaluation:** the policy is frozen (hashes recorded) before the sealed test split is touched once. It is
  compared with always-fast, always-INT8, always-enhanced, always-high-res and a confidence cascade, using
  cluster-bootstrap confidence intervals over boards.
- **Explanation layer:** a bilingual template turns the trace into an operator explanation in Arabic and English.
  It passes the grounding validator on all 4,648 recorded test traces. A grounded Gemini mode with the same
  validator is implemented, but it was not used: the API project required paid billing (docs/LLM_EVAL.md).

## 5. Innovation

Adaptive inference, selective prediction and tool-using agents all exist individually. AdaptEdge combines
**learned, calibrated, action-specific risk estimates** with **measured hardware-dependent tail latency** in
one planner that never relaxes the risk policy to meet a deadline: when it cannot be safe and on time, it
abstains. It also adds bounded evidence-driven recovery and a grounded bilingual explanation layer built for
Arabic-speaking factory operators.

## 6. Real-world impact

- **Fewer escaped defects:** risk-aware routing and abstention target the costliest error (a defective board
  passed automatically).
- **Less wasted compute:** expensive high-resolution inference runs only when the predicted risk reduction
  justifies it. Measured mean CPU time per board on the test split: 140 ms vs 670 ms for always-ResNet. We report
  CPU time, not energy, because no power meter was available.
- **Accountability:** every automatic decision is traceable, and uncertain boards are routed to people.
- **Arabic-first operations:** every decision is explained in Modern Standard Arabic as well as English.

## 7. Scalability

The tool registry is model-agnostic: any ONNX model with a descriptor can be profiled and added. Profiling and
predictor fitting are scripted and versioned by hash. The runtime is CPU-only and runs fully offline,
including in a web browser via ONNX Runtime Web. The intended product is a local SDK/middleware layer above
ONNX Runtime or OpenVINO. Extending to PCB2–PCB4 and other products uses the same pipeline.

## 8. Team

- **Ahmed Nasr**: team lead
- **Youssef Allam**: team member
- **Omar Tamer**: team member
- **Dr. Mohamed Tolba**: academic supervisor

## 9. Plan to the finals (11–27 December)

1. Full profiling sweep with repeated, permuted load blocks, and better calibration (more anomalous examples:
   PCB2–PCB4). A better CPU-availability signal: our probe separates idle from heavy load poorly.
2. Quantization-aware training, so the INT8 tool is useful. A fresh sealed test set for policy v2.
3. Full baseline matrix (hardware-only routing, quality-only routing, one-shot planner, oracle) and ablations
   (no visual context / no hardware context / no calibration / no retry).
4. A learned post-action verifier to replace the retry heuristic, if the data supports it.
5. A live judge-driven demo mode, and a polished Arabic version. A new sealed evaluation set if the policy changes.
