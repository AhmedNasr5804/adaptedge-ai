// Port of adaptedge/predictors.py (runtime part) and adaptedge/agent.py (planning + verification).
export const ACTION_IDS = ["fast_fp32", "fast_int8", "enhanced_fast", "highres_resnet"];
export const SHORT = { fast_fp32: "FAST", fast_int8: "INT8", enhanced_fast: "ENHANCED", highres_resnet: "HIGHRES" };
export const LABEL = { fast_fp32: "Fast FP32 (MobileNetV3 224)", fast_int8: "Fast INT8 (QDQ MobileNetV3 224)",
  enhanced_fast: "Enhanced (CLAHE + MobileNetV3)", highres_resnet: "High-res (ResNet-18 384)" };
const Q_FEATURES = ["brightness", "contrast", "log_blur", "noise_proxy"];

function treeEval(node, x) {
  while (node.v === undefined) {
    const xv = x[node.f];
    const left = (xv === null || Number.isNaN(xv)) ? node.d : xv <= node.t;
    node = left ? node.l : node.r;
  }
  return node.v;
}
function ensemble(model, x, k = 1) {
  const s = new Array(k).fill(0);
  model.trees.forEach((t, i) => { s[i % k] += treeEval(t, x); });
  return s;
}
const logit = p => { p = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.log(p / (1 - p)); };
function softmax(z) { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }

export class Predictors {
  constructor(outcome, latency) {
    this.o = outcome; this.l = latency; this.riskMargin = outcome.risk_margin_fn || 0;
    const [lo, hi] = latency.probe_ratio_range;
    const g = latency.grid || { kind: "linear", n: 48, lookup: "lower" }, N = g.n;   // same versioned grid as Python
    this.gridLookup = g.lookup || "lower";
    this.grid = g.kind === "log"
      ? Array.from({ length: N }, (_, i) => Math.exp(Math.log(lo) + (Math.log(1.5 * hi) - Math.log(lo)) * i / (N - 1)))
      : Array.from({ length: N }, (_, i) => lo + (1.5 * hi - lo) * i / (N - 1));
    this.tables = {};   // monotone (running-max) latency tables per tool, same as Python
    for (const a of ACTION_IDS) {
      const oh = ACTION_IDS.map(b => (b === a ? 1 : 0)); let m50 = -Infinity, m95 = -Infinity;
      this.tables[a] = this.grid.map(r => { const x = [r].concat(oh); m50 = Math.max(m50, ensemble(latency.q50, x)[0]); m95 = Math.max(m95, ensemble(latency.q95, x)[0]); return [m50, m95]; });
    }
  }
  outcomeProbs(q, a) {
    const o = this.o;
    if (o.kind === "baseline") return o.baseline[a].slice();
    const x = Q_FEATURES.map(f => q[f]).concat(ACTION_IDS.map(b => (b === a ? 1 : 0)));
    let p;
    if (o.kind === "lgbm") p = softmax(ensemble(o.lgbm, x, 4));
    else {
      const lr = o.logreg; const xi = x.slice();
      ACTION_IDS.forEach(b => Q_FEATURES.forEach(f => xi.push(q[f] * (b === a ? 1 : 0))));
      const xs = xi.map((v, i) => (v - lr.mean[i]) / lr.scale[i]);
      const z = lr.coef.map((row, k) => row.reduce((s, c, i) => s + c * xs[i], lr.intercept[k]));
      const pz = softmax(z); p = [0, 0, 0, 0]; lr.classes.forEach((c, i) => { p[c] = pz[i]; });
    }
    const cal = o.calibration.map(([A, B], k) => 1 / (1 + Math.exp(-(A * logit(p[k]) + B))));
    const s = cal.reduce((a, b) => a + b, 0);
    return cal.map(v => v / s);
  }
  latencyQ(a, probeRatio) {
    if (!Number.isFinite(probeRatio)) throw new Error("non-finite telemetry");
    let i = 0;
    if (this.gridLookup === "upper") { while (i + 1 < this.grid.length && this.grid[i] < probeRatio) i++; }
    else { while (i + 1 < this.grid.length && this.grid[i + 1] <= probeRatio) i++; }
    const [m50, m95] = this.tables[a][i], p50 = Math.max(m50, 0);
    return [p50, Math.max(m95, p50)];
  }
  cpuMs(a) { return this.l.cpu_ms_mean_by_action[a]; }
}

const finite = (...xs) => xs.every(v => typeof v === "number" && Number.isFinite(v));

export function scoreCandidates(pred, cfg, q, probeRatio, remainingMs, tried) {
  return ACTION_IDS.map(a => {
    const row = { action: a };
    if (tried.includes(a)) return { ...row, status: "excluded", reason: `${SHORT[a]}_EXCLUDED_ALREADY_TRIED` };
    let p, p50, p95, cpu;
    try {
      p = pred.outcomeProbs(q, a); [p50, p95] = pred.latencyQ(a, probeRatio);
      const s = (cfg.latency_scale && cfg.latency_scale[a]) || 1; p50 *= s; p95 *= s; cpu = pred.cpuMs(a) * s;
    } catch (e) { return { ...row, status: "excluded", reason: `${SHORT[a]}_EXCLUDED_PREDICTOR_ERROR` }; }
    const pfn = p[2], pfp = p[1];
    if (!finite(pfn, pfp, p50, p95, cpu)) return { ...row, status: "excluded", reason: `${SHORT[a]}_EXCLUDED_NAN_ESTIMATE` };
    const risk = cfg.c_fn * pfn + cfg.c_fp * pfp, riskUpper = pfn + pred.riskMargin;
    const J = risk + cfg.lambda_latency * p50 / cfg.latency_ref_ms + cfg.lambda_cpu * cpu / cfg.cpu_ref_ms;
    Object.assign(row, { p_tn: p[0], p_fp: pfp, p_fn: pfn, p_tp: p[3], risk_cost: risk, risk_upper_fn: riskUpper, p50_ms: p50, p95_ms: p95, cpu_ms: cpu, J });
    if (p95 + cfg.reserve_ms > remainingMs) return { ...row, status: "excluded", reason: `${SHORT[a]}_EXCLUDED_P95_OVER_BUDGET` };
    if (riskUpper > cfg.risk_tolerance) return { ...row, status: "excluded", reason: `${SHORT[a]}_EXCLUDED_RISK_OVER_TOLERANCE` };
    return { ...row, status: "feasible", reason: `${SHORT[a]}_FEASIBLE` };
  });
}

export function plan(cands, cfg) {
  const feas = cands.filter(r => r.status === "feasible");
  if (!feas.length) return [null, "REVIEW_NO_FEASIBLE_ACTION"];
  const best = feas.reduce((a, b) => (b.J < a.J ? b : a));
  if (best.J >= cfg.c_review) return [null, "REVIEW_CHEAPER_THAN_BEST_ACTION"];
  best.status = "selected"; best.reason = `${SHORT[best.action]}_SELECTED_MIN_COST`;
  feas.forEach(r => { if (r !== best) { r.status = "not_selected"; r.reason = `${SHORT[r.action]}_FEASIBLE_HIGHER_COST`; } });
  return [best.action, best.reason];
}

export function verify(cfg, a, p) {
  const th = (cfg.thresholds && cfg.thresholds[a]) || { pass: 0.5, defect: 0.5 };
  if (!finite(p)) return "AMBIGUOUS";
  if (p >= th.defect) return "DEFECT";
  if (p <= th.pass) return "PASS";
  return "AMBIGUOUS";
}

// Full loop. `exec(action)` must return {prob_defect, exec_ms}; `onStep` lets the UI animate.
export async function inspect({ pred, cfg, q, qMs, probeRatio, deadlineMs, exec, onStep = async () => {} }) {
  const t0 = performance.now() - qMs;
  const elapsed = () => performance.now() - t0;
  const trace = { deadline_ms: deadlineMs, state: { ...q, probe_ratio: probeRatio }, steps: [{ step: "perceive", ms: qMs }], attempts: [] };
  const codes = [], tried = [];
  await onStep({ step: "perceive", trace });
  for (let attempt = 0; attempt < cfg.max_attempts; attempt++) {
    const remaining = deadlineMs - elapsed();
    if (!finite(remaining) || remaining <= 0) { codes.push("REVIEW_BUDGET_EXHAUSTED"); return finish(trace, "REVIEW", codes, elapsed()); }
    const cands = scoreCandidates(pred, cfg, q, probeRatio, remaining, tried);
    const [action, why] = plan(cands, cfg);
    cands.filter(r => r.status === "excluded" && !r.reason.includes("ALREADY_TRIED")).forEach(r => codes.push(r.reason));
    trace.steps.push({ step: "plan", attempt, remaining_ms: remaining, candidates: cands, selected: action, reason: why });
    await onStep({ step: "plan", attempt, cands, action, why, trace });
    if (!action) { codes.push(why); return finish(trace, "REVIEW", codes, elapsed()); }
    codes.push(why);
    let res;
    try { res = await exec(action); } catch (e) {
      tried.push(action); codes.push(`${SHORT[action]}_TOOL_FAILURE`); trace.attempts.push({ action, error: String(e) }); continue;
    }
    tried.push(action);
    const v = verify(cfg, action, res.prob_defect);
    trace.attempts.push({ action, prob_defect: res.prob_defect, exec_ms: res.exec_ms, verdict: v });
    trace.steps.push({ step: "verify", attempt, action, result: v, prob_defect: res.prob_defect });
    await onStep({ step: "verify", attempt, action, v, res, trace });
    if (v === "PASS" || v === "DEFECT") { codes.push(`${v}_CONFIDENT_${SHORT[action]}`); return finish(trace, v, codes, elapsed(), action, res.prob_defect); }
    if (attempt + 1 < cfg.max_attempts) codes.push(`RETRY_${SHORT[action]}_LOW_CONFIDENCE`);
  }
  codes.push(tried.length > 1 ? "REVIEW_AMBIGUOUS_AFTER_RETRY" : "REVIEW_AMBIGUOUS_EVIDENCE");
  return finish(trace, "REVIEW", codes, elapsed());
}

function finish(trace, verdict, codes, ms, action = null, prob = null) {
  return Object.assign(trace, { verdict, reason_codes: codes, elapsed_ms: ms, final_action: action, final_prob: prob,
    deadline_violated: ms > trace.deadline_ms, actions_executed: trace.attempts.map(a => a.action) });
}
