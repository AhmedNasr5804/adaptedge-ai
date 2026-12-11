# Limitations, simplifications and deviations (honest log)

Updated 10 December 2026. Each item says what is **real**, what is **simplified**, and what is **planned**.

## What is real

- Real VisA PCB1 images (official archive, CC BY 4.0), real fine-tuned models, real ONNX Runtime inference
  (native in Python; WebAssembly in the browser), real CPU contention (busy worker processes in Python,
  busy Web Workers in the browser), and real measured latency.
- The planner, verifier, retry rule and REVIEW fallback run live in Python (evaluation) and in JavaScript
  (demo page). The JS port uses the same exported predictors and frozen policy file.
- Every number in the README, proposal, demo page and video comes from a file in `outputs/`.

## Deviations from the brief and handbook (with reasons)

1. **CPU training instead of GPU/Colab.** The network measured about 1.2 MB/s with timeouts. The CUDA PyTorch
   wheel (~3 GB) could not be downloaded within the time box, so models were trained with CPU PyTorch on an
   i7-12650H. The Colab CLI was not set up (it reportedly needs Linux/macOS; this machine is Windows). See
   `docs/SETUP_CLOUD.md`.
2. **Partial archive download.** Instead of the whole 1.93 GB VisA tar, we downloaded the exact byte range that
   holds `pcb1/` (bytes 907,116,032–1,205,033,984) using HTTP Range requests. The SHA256 in
   `outputs/data_source.json` is the hash of that range plus a 1 KB tar terminator, together with the S3 ETag of
   the full object. A full-archive download was started afterwards; its hash is recorded in
   `outputs/data_source_full.json` if it completed.
3. **Grouping.** VisA has no board IDs, so each source image is its own group. Near-duplicate photographs of the
   same physical board were not audited.
4. **Few defects.** PCB1 has 100 anomalous images. The test split has 15 defective boards, so every
   false-accept rate has wide intervals. Disturbed copies and load levels of the same board are *not*
   independent samples. With zero observed misses in n defective boards, the approximate 95% upper bound is
   3/n, i.e. 20% for n = 15.
5. **Model variants.** Two MobileNet variants (with and without corruption augmentation) and one ResNet-18
   variant were trained. A second ResNet variant was skipped for CPU time.
5b. **The INT8 tool is real but broken, and kept on purpose.** Static QDQ INT8 quantization of our
   MobileNetV3-Small collapses validation balanced accuracy from 0.90 to 0.50: the model flags almost every
   board as defective. We tried 9 variants (S8S8/U8S8, per-channel and per-tensor, MinMax and percentile
   calibration, excluding depthwise / squeeze-excite / first-last layers, reduce-range, dynamic
   quantization) and none recovered (best 0.59; `outputs/models/int8_variants.json`,
   `int8_variants_extra.log`). Diagnosis: AdamW weight decay drove most channels of three squeeze-excite
   layers to |w| ≈ 1e-8 next to channels at ≈ 3, and the classifier's logits are very sensitive to 8-bit
   weights. Within the time box we kept `fast_int8` in the registry as a real, degraded tool. The agent must
   learn from profiling data that its false-reject risk is high and avoid it. The fix (quantization-aware
   training or excluding SE layers from weight decay) is Phase C work. We make **no INT8 speed or accuracy
   claim**.
6. **Profiling sweep.** One profile pass (`repeats = 1`) over all 166 profile images × 13 conditions × 3 load
   levels: 25,896 runs, 0 failures, 41.8 min (`outputs/profile/run.json`). With one repeat, the load blocks ran in a
   fixed order (idle, then medium, then heavy), so time-of-run and thermal drift are confounded with load. On
   this hybrid P/E-core CPU, 8 busy processes slowed ResNet's *median* more than 16 did (381 vs 185 ms), while 16
   gave the worse P95 (713 vs 444 ms). This is real scheduler behaviour that we measured but did not control.
   The laptop ran on its default power plan.
7. **CPU-time measurements.** `process_cpu_ms` comes from `time.process_time`, which has ~15.6 ms resolution on
   Windows. We use only per-action means over many runs. **No energy was measured**, so we claim no energy
   savings; CPU time is a proxy, not joules.
8. **Telemetry feature.** Predictors use a portable *probe ratio* (time of a fixed micro-loop divided by its
   idle time) instead of system CPU %, because a browser cannot read system CPU utilisation. System CPU % is
   still recorded in `measurements.csv` for audit.
9. **Browser latency calibration.** Latency predictors were fitted on native ONNX Runtime (2 threads). The page
   runs single-threaded WebAssembly (GitHub Pages does not provide cross-origin isolation) and rescales each
   tool's predictions by a startup micro-benchmark ratio. The page shows these factors.
10. **Browser preprocessing parity.** Quality features match Python to < 0.02%. Resize/normalise and blur match
    to ≤ 1 grey level. The JavaScript CLAHE port differs from OpenCV by 0.88 grey levels on average (max 24 on a
    few pixels; `outputs/parity/parity_report.json`). Browser predictions for `enhanced_fast` may therefore
    differ slightly from Python.
11. **Retry rule.** The single retry is a documented heuristic (ambiguous evidence → one untried feasible tool).
    It is not a learned value-of-information estimator.
12. **Risk estimates refer to the default 0.5 decision.** The verifier adds an abstention band tuned on
    validation, so the planner's P(FN) is a conservative estimate for the final automatic decision.
13. **Not a certified system.** It is image-level classification only (no localisation), one product type
    (PCB1), no camera/PLC integration, and no production validation.
14. **WebGPU not used.** The demo uses the WASM backend only, to keep the offline bundle small and the timing
    comparable.
15. **Synthetic narration.** The video voices are Microsoft neural TTS voices via `edge-tts` (see
    `video/VOICE_LICENCE.md`).
16. **Browser CPU contention is weak; replay mode is simulated.** The page runs the probe, perception,
    preprocessing and inference in one module Web Worker (`web/js/engine.js`), and the CPU-load slider starts
    real busy-loop workers. On the Windows 11 / i7-12650H test machine, 16, 32 and 48 such workers changed
    browser MobileNet inference by only about 15–30% and did not slow the probe. We also tried spinning,
    memory-streaming and yielding workers. The OS scheduler favours the inference thread that wakes on a
    message, and the probe is shorter than a scheduling quantum. The real contention effect is measured in the
    native profiling run (16 busy *processes*, `outputs/profile/`). For the demo, **"Replay recorded load"**
    feeds the planner the median probe ratio recorded at medium/heavy load in that run. The page labels this
    input **SIMULATED** in the controls, the decision trace and the explanation panel (`trace.telemetry`). The
    models still run live. Brief: time-boxed at 30 min, then this fallback.
    **Telemetry and calibration fixes after publication (11 Dec).** Testers saw every board go to REVIEW on
    the live page. Causes found: (a) a single 3–17 ms probe on an idle laptop core read 2–3× "slow" because the
    core was clocked down, and the frozen latency table jumps to its heavy-load values above a probe ratio of
    about 1.5; (b) the one-time startup calibration ran while the browser was still compiling ~60 MB of models,
    making every tool look about 2× slower. Changes (browser only; models, predictors and policy unchanged):
    an untimed 30 ms core warm-up before the probe; a rolling median idle baseline; a reading above 1.3× is
    confirmed by a second probe and the lower value is kept; calibration waits for a visible tab and re-runs
    automatically once the idle probe is 25% faster than at calibration. Checked on the test laptop with clicks
    right after loading and after 3–15 s idle gaps: clean boards PASS, low light retries with CLAHE, and the
    blurred dark defective board still goes to REVIEW. Side effect: real sustained contention still shows in
    both probe readings. Transient stalls no longer trigger REVIEW on their own.
17. **Latency-table bug in the test-evaluated policy (v1), found after the sealed test.** The planner
    reads latency from a monotone lookup table built from the LightGBM quantile models. v1 used 48
    *linear* grid points over probe ratios 0.91–131 with nearest-lower lookup. Most real readings lie
    between 1 and 5, so the table gave the same, too-low latency from idle to heavy load. ResNet's P95 was
    tabulated as 61 ms against a measured idle P95 of 129 ms. The deployed table's P95 coverage on the
    profiling data was **50.8% (33% under heavy load)**, not the 95.1% we had reported. That figure belongs
    to the raw cross-validated model. Consequences in the sealed test: adaptedge@50ms exceeded its own
    deadline in 9.6% of episodes (all under heavy load), and load had little effect on tool choice.
    **We did not re-run the test split.** The test numbers are reported exactly as measured for v1.
    **Policy v2** changes only the table: a 96-point log-spaced grid with next-higher (conservative)
    lookup, giving 98.7% coverage on the profiling data (`outputs/predictors_v2/tabulated_coverage.json`).
    v1 and v2 were compared under the identical protocol on the **validation** split
    (`outputs/val_eval_v1/`, `outputs/val_eval_v2/`). The demo page and video run v2 and say so. v2 is
    conservative because our CPU probe separates idle from heavy load poorly: their probe-ratio
    distributions overlap around 1.7. A better telemetry signal is Phase C work.
18. **Production-line view is an animation around real decisions.** The belt, its speed, the board spacing
    and the diverter are illustrative animation, not a measured line rate or real conveyor hardware. What is
    real: each board on the line is a VisA PCB1 validation image, inspected live in the browser by the same
    agent and policy (v2) as the control center, with clean images and live CPU telemetry (never the simulated
    replay). Its verdict alone decides the lane (clear / defect / human review). The ten boards are the same demo
    boards used elsewhere on the page. They are not a held-out sample, so the line's counts are not an accuracy
    estimate.

## Planned (Phase C, if qualified)

Full repeated profiling with permuted load blocks; PCB2–4; the full baseline matrix (hardware-only routing,
quality-only routing, one-shot planner, oracle); ablations (no visual context / no hardware context / no
calibration / no retry); a learned post-action verifier; a contextual bandit only if the evidence supports it;
and a new sealed test set if the policy changes.
