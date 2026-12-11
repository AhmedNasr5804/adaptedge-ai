import * as ops from "./imageops.js";
import { ACTION_IDS, LABEL, SHORT, Predictors, inspect } from "./planner.js";
import { factsFromTrace, templateExplanation, validate } from "./explain.js";
import { initLine, runLine } from "./line.js";

const $ = id => document.getElementById(id);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const S = { sessions: {}, reg: {}, pred: null, policy: null, demo: [], base: null, cur: null, curId: "", workers: [],
  idleProbe: 1, scale: {}, busy: false, liveApi: false, lastTrace: null, results: null };
window.AE = S;

function setStatus(t) { $("status").textContent = t; }
// Download several files in parallel with byte-level progress (first visit ~67 MB; the browser caches them).
async function fetchWithProgress(urls, onProgress) {
  const got = urls.map(() => 0), tot = urls.map(() => 0);
  const report = () => onProgress(got.reduce((a, b) => a + b, 0), tot.reduce((a, b) => a + b, 0));
  return Promise.all(urls.map(async (u, i) => {
    const r = await fetch(u); if (!r.ok) throw new Error(`${u}: ${r.status}`);
    tot[i] = +r.headers.get("content-length") || 0;
    const reader = r.body.getReader(), chunks = [];
    for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got[i] += value.length; tot[i] = Math.max(tot[i], got[i]); report(); }
    const out = new Uint8Array(got[i]); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  }));
}
async function getJSON(u) { const r = await fetch(u, { cache: "no-cache" }); if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); }

function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}
function imageData(img) {
  const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height); return { w: d.width, h: d.height, d: d.data };
}
function draw(im) { const g = $("view").getContext("2d"); g.putImageData(new ImageData(new Uint8ClampedArray(im.d), im.w, im.h), 0, 0); }

// ------------------------------------------------------------------ model execution (the four tools)
// All CPU work in the timed region runs in the engine worker (js/engine.js), at the same priority as the
// load workers, so the CPU-load slider creates genuine contention for it.
// Build version stamped by scripts/build_web.py into every script URL, so browsers never mix cached old files
// with new ones after an update (GitHub Pages lets browsers cache scripts for 10 minutes).
const V = new URL(import.meta.url).search;
const engine = new Worker("js/engine.js" + V, { type: "module" });
let rpcId = 0; const pending = new Map();
engine.onmessage = e => { const { id, ok, result, error } = e.data; const p = pending.get(id); pending.delete(id); ok ? p.res(result) : p.rej(new Error(error)); };
function call(op, args) { return new Promise((res, rej) => { const id = ++rpcId; pending.set(id, { res, rej }); engine.postMessage({ id, op, args }); }); }
window.AEcall = call;
const setEngineImage = im => call("setImage", { w: im.w, h: im.h, d: im.d });
async function execAction(a) {
  const act = S.reg[a];
  const t0 = performance.now();
  const r = await call("exec", { size: act.size, enhance: !!act.enhance, file: act.model_file });
  return { ...r, exec_ms: performance.now() - t0 };   // includes the worker round trip
}

// ------------------------------------------------------------------ CPU load: real busy Web Workers
function setLoad(pct) {
  const hw = navigator.hardwareConcurrency || 4, n = Math.round(pct / 100 * hw);
  while (S.workers.length > n) S.workers.pop().terminate();
  while (S.workers.length < n) { const w = new Worker("js/worker.js" + V); w.postMessage("go"); S.workers.push(w); }
  $("v-load").textContent = `${pct}%`; $("v-workers").textContent = `${n} busy workers / ${hw} logical cores`;
}
// Idle reference for the CPU-contention probe: a rolling median of warmed probes taken while no load
// workers run (JIT tier-up and WASM compilation make startup probes slow, so the reference keeps learning).
const idleBuf = [];
// CPU telemetry: one probe on a warmed core (call warmCore() first, outside any timed region). The idle
// baseline is the median of recent warmed idle readings, so it tracks this machine's steady state.
async function warmCore() { await call("warm", { ms: 30 }); }
async function probeRatioNow() {
  const raw = await call("probe");
  if (S.workers.length === 0) {
    idleBuf.push(raw); if (idleBuf.length > 15) idleBuf.shift();
    const srt = [...idleBuf].sort((a, b) => a - b); S.idleProbe = srt[Math.floor((srt.length - 1) / 2)];
  }
  return raw / S.idleProbe;
}
// Telemetry used by the agent: a reading above 1.3x is confirmed by a second probe and the lower one is
// kept. Sustained CPU contention shows in both readings; a one-off stall (GC, clock ramp, core migration) does not.
async function liveProbeRatio() {
  let r = await probeRatioNow();
  if (r > 1.3) r = Math.min(r, await probeRatioNow());
  return r;
}
async function measureProbe() { await warmCore(); const v = await probeRatioNow(); $("t-probe").textContent = `${v.toFixed(2)}×`; return v; }

// ------------------------------------------------------------------ disturbances
function params() { return { blur: +$("s-blur").value, dark: +$("s-dark").value, noise: +$("s-noise").value }; }
function condName(p) {
  const parts = [];
  if (p.blur > 0) parts.push(`blur σ${p.blur}`); if (p.dark < 1) parts.push(`light ×${p.dark.toFixed(2)}`); if (p.noise > 0) parts.push(`noise σ${p.noise}`);
  return parts.length ? parts.join(" + ") : "clean";
}
function hashStr(s) { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
function refresh() {
  if (!S.base) return;
  const p = params();
  $("v-blur").textContent = p.blur.toFixed(2); $("v-dark").textContent = p.dark.toFixed(2); $("v-noise").textContent = p.noise;
  let im = S.base;
  if (p.blur > 0) im = ops.gaussianBlur(im, p.blur);
  if (p.dark < 1) im = ops.darken(im, p.dark);
  if (p.noise > 0) im = ops.addNoise(im, p.noise, hashStr(S.curId + ":" + p.noise));
  S.cur = im; draw(im); $("cond-chip").textContent = condName(p);
  const q = ops.qualityFeatures(im);
  $("t-bright").textContent = q.brightness.toFixed(3); $("t-blur").textContent = q.blur_score.toFixed(0); $("t-noise").textContent = q.noise_proxy.toFixed(4);
}
let refreshTimer = null;
function scheduleRefresh() { clearTimeout(refreshTimer); refreshTimer = setTimeout(refresh, 60); }

async function selectDemo(i) {
  const d = S.demo[i]; S.curId = d.id;
  S.base = imageData(await loadImage(`data/demo/${d.file}`));
  document.querySelectorAll(".thumbs img").forEach((el, k) => el.classList.toggle("sel", k === i));
  $("img-meta").textContent = `${d.id} · ground truth ${d.label ? "anomalous" : "normal"}`;
  refresh();
}

// ------------------------------------------------------------------ inspection
function cfgFromUI() {
  const c = structuredClone(S.policy.config);
  c.risk_tolerance = +$("c-tol").value / 100; c.c_fn = +$("c-fn").value; c.c_fp = +$("c-fp").value; c.c_review = +$("c-rev").value;
  c.latency_scale = S.scale; return c;
}

// One real inspection of an image: shared by the control center and the production line.
async function timedInspect(img, deadline, cfg, replay) {
  await setEngineImage(img);   // camera frame arrives (outside the timed region)
  await sleep(30);
  await warmCore();            // untimed: bring the core to its working clock before the telemetry probe
  // ---- timed region: telemetry probe + perception + plan + execute + verify (no UI work inside)
  const t0 = performance.now();
  const liveRatio = await liveProbeRatio();
  const probeRatio = replay ? S.pred.l.probe_ratio_by_load[replay].p50 : liveRatio;
  const q = await call("features");
  const qMs = performance.now() - t0;
  const trace = await inspect({ pred: S.pred, cfg, q, qMs, probeRatio, deadlineMs: deadline, exec: a => execAction(a) });
  // ---- end of timed region
  trace.risk_tolerance = cfg.risk_tolerance; trace.load_workers = S.workers.length;
  trace.telemetry = replay ? { source: "simulated_replay", load_level: replay, replayed_probe_ratio: probeRatio, live_probe_ratio: liveRatio,
    note: `SIMULATED: probe ratio replayed from the profiling run (${replay} load)` } : { source: "live", live_probe_ratio: liveRatio };
  return trace;
}

// Production line: inspect demo board i as captured (clean image, live CPU telemetry, never replayed).
const lineImgs = {};
async function inspectForLine(i, deadline) {
  while (S.busy) await sleep(50);
  S.busy = true;
  try {
    const d = S.demo[i];
    lineImgs[i] = lineImgs[i] || imageData(await loadImage(`data/demo/${d.file}`));
    const cfg = cfgFromUI();
    const trace = await timedInspect(lineImgs[i], deadline, cfg, "");
    trace.condition = "clean"; trace.image_id = d.id; trace.view = "production_line";
    trace.ground_truth = d.label ? "anomalous" : "normal";
    return trace;
  } finally { S.busy = false; }
}

export async function runInspection() {
  if (S.busy || !S.cur) return null;
  S.busy = true; $("run").disabled = true;
  const img = S.cur, deadline = +$("c-deadline").value, cfg = cfgFromUI();
  resetTraceUI();
  const trace = await timedInspect(img, deadline, cfg, $("s-replay").value);
  trace.condition = condName(params()); trace.image_id = S.curId;
  S.lastTrace = trace;
  const probeRatio = trace.state.probe_ratio;
  $("t-probe").textContent = `${probeRatio.toFixed(2)}×`;
  await animate(trace, cfg);
  await explainTrace(trace, cfg);
  S.busy = false; $("run").disabled = false;
  return trace;
}

function resetTraceUI() {
  document.querySelectorAll("#steps li").forEach(li => { li.classList.remove("on", "done"); li.querySelector("em")?.remove(); });
  const v = $("verdict"); v.className = "verdict idle"; v.textContent = "…";
  $("codes").innerHTML = ""; $("v-elapsed").textContent = "–"; $("v-tools").textContent = "–";
}
function stepOn(name, note) {
  document.querySelectorAll("#steps li").forEach(li => { if (li.classList.contains("on")) { li.classList.remove("on"); li.classList.add("done"); } });
  const li = document.querySelector(`#steps li[data-s=${name}]`); li.classList.add("on");
  if (note) { let em = li.querySelector("em"); if (!em) { em = document.createElement("em"); li.appendChild(em); } em.textContent = note; }
}
const fmtPct = x => (x === undefined ? "–" : `${(100 * x).toFixed(x < 0.1 ? 2 : 1)}%`);
function renderCands(cands) {
  const body = $("cand-body"); body.innerHTML = "";
  for (const c of cands) {
    const tr = document.createElement("tr"); tr.className = c.status === "selected" ? "selected" : c.status === "excluded" ? "excluded" : "";
    const st = c.status === "selected" ? "Selected" : c.status === "excluded" ? "Excluded: " + c.reason.replace(/^[A-Z0-9]+_EXCLUDED_/, "").replaceAll("_", " ").toLowerCase()
      : c.status === "not_selected" ? "Feasible, higher cost" : c.status;
    tr.innerHTML = `<td>${LABEL[c.action]}</td><td>${fmtPct(c.p_fn)}</td><td>${fmtPct(c.p_fp)}</td><td>${c.p95_ms !== undefined ? c.p95_ms.toFixed(1) + " ms" : "–"}</td><td>${c.J !== undefined ? c.J.toFixed(2) : "–"}</td><td>${st}</td>`;
    body.appendChild(tr);
  }
}
async function animate(trace, cfg) {
  const gap = S.tour ? 900 : 380;
  const st = trace.state;
  const sim = trace.telemetry && trace.telemetry.source === "simulated_replay";
  stepOn("perceive", `bright ${st.brightness.toFixed(2)} · load ${st.probe_ratio.toFixed(2)}×${sim ? ` (SIMULATED ${trace.telemetry.load_level} replay)` : ""}`); await sleep(gap);
  const plans = trace.steps.filter(s => s.step === "plan"), verifies = trace.steps.filter(s => s.step === "verify");
  for (let i = 0; i < plans.length; i++) {
    const p = plans[i];
    stepOn("predict", `${p.candidates.filter(c => c.p_fn !== undefined).length} tools scored`); renderCands(p.candidates); await sleep(gap);
    stepOn("plan", p.selected ? `→ ${SHORT[p.selected]}` : "no feasible tool"); await sleep(gap);
    if (!p.selected) break;
    const a = trace.attempts[i];
    stepOn("execute", a && a.exec_ms !== undefined ? `${SHORT[a.action]} ${a.exec_ms.toFixed(1)} ms` : "tool failure"); await sleep(gap);
    const v = verifies[i];
    stepOn("verify", v ? `p=${v.prob_defect.toFixed(2)} → ${v.result}` : "–"); await sleep(gap);
  }
  document.querySelectorAll("#steps li.on").forEach(li => { li.classList.remove("on"); li.classList.add("done"); });
  const vb = $("verdict"); vb.className = `verdict ${trace.verdict} pop`; vb.textContent = trace.verdict; setTimeout(() => vb.classList.remove("pop"), 300);
  $("v-elapsed").textContent = `${trace.elapsed_ms.toFixed(1)} ms`;
  $("v-deadline").textContent = `${trace.deadline_ms} ms ${trace.deadline_violated ? "✗" : "✓"}`;
  $("v-tools").textContent = trace.actions_executed.length ? trace.actions_executed.map(a => SHORT[a]).join(" → ") : "none";
  $("trace-meta").textContent = `${trace.condition} · ${trace.load_workers} busy workers`;
  $("codes").innerHTML = trace.reason_codes.map(c => `<span class="${/EXCLUDED|REVIEW|RETRY/.test(c) ? "warn" : "ok"}">${c}</span>`).join("");
}

async function explainTrace(trace, cfg) {
  const facts = factsFromTrace(trace, cfg.risk_tolerance);
  let e = templateExplanation(facts), src = "template · grounded by construction";
  if (S.liveApi) {
    try {
      const r = await fetch("api/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ facts }) });
      const j = await r.json();
      const [ok] = validate(j, facts);
      if (j.source && j.source !== "template" && ok) { e = j; src = `${j.source} · validated against trace`; }
      else if (j.fallback_reason) src = `template (LLM fallback: ${j.fallback_reason})`;
    } catch (err) { src = "template (live LLM unavailable)"; }
  }
  const simNote = trace.telemetry && trace.telemetry.source === "simulated_replay";
  $("expl-en").innerHTML = `<p>${e.en}</p>` + (simNote ? `<p class="small"><span class="sim-chip">SIMULATED</span> CPU-load reading replayed from the profiling run (${trace.telemetry.load_level} load); the models ran live.</p>` : "");
  $("expl-ar").innerHTML = `<p>${e.ar}</p>` + (simNote ? `<p class="small"><span class="sim-chip">محاكاة</span> قراءة حمل المعالج مُعادة من جلسة القياس (${trace.telemetry.load_level === "heavy" ? "حمل ثقيل" : "حمل متوسط"})؛ النماذج نُفِّذت فعلياً.</p>` : "");
  $("expl-src").textContent = src;
  trace.explanation = { ...e, shown_source: src };
}

// ------------------------------------------------------------------ startup calibration
function visible() { return document.hidden ? new Promise(r => { const f = () => { if (!document.hidden) { document.removeEventListener("visibilitychange", f); r(); } }; document.addEventListener("visibilitychange", f); }) : Promise.resolve(); }
async function calibrate() {
  if (document.hidden) setStatus("Waiting for this tab to be visible to calibrate latency…");
  await visible();   // a background tab is throttled and would make every tool look slower than it is
  setStatus("Calibrating latency on this device…");
  // idle baseline: untimed JIT warm-up, then 9 warmed median probes (see probeRatioNow)
  for (let i = 0; i < 10; i++) await call("probe");
  for (let i = 0; i < 9; i++) { await warmCore(); await probeRatioNow(); }
  await calibrateTools();
}
// Per-tool browser/profile latency scale, measured with real runs. Re-run automatically when the machine
// settles: just after loading 60 MB of models the browser is busy compiling, so a first calibration can read
// every tool 2x too slow, and the planner would then send every board to REVIEW.
async function calibrateTools() {
  const img = S.base, body = $("calib-body"); body.innerHTML = "";
  await setEngineImage(img);
  const qs = []; for (let i = 0; i < 5; i++) { const t = performance.now(); await call("features"); qs.push(performance.now() - t); }
  qs.sort((a, b) => a - b); const qMs = qs[2];
  for (const a of ACTION_IDS) {
    await execAction(a); await execAction(a);
    const ts = []; for (let i = 0; i < 5; i++) ts.push((await execAction(a)).exec_ms);
    ts.sort((x, y) => x - y);
    const browser = qMs + ts[2], prof = S.pred.l.idle_p50_by_action[a];
    S.scale[a] = browser / prof;
    body.insertAdjacentHTML("beforeend", `<tr><td>${SHORT[a]}</td><td>${browser.toFixed(1)} ms</td><td>${prof.toFixed(1)} ms</td><td>${S.scale[a].toFixed(2)}×</td></tr>`);
  }
  S.calibIdle = S.idleProbe; S.calibAt = performance.now(); S.calibCount = (S.calibCount || 0) + 1;
  $("calib-note") && ($("calib-note").textContent = `calibration #${S.calibCount} · ${new Date().toLocaleTimeString()}`);
}
async function maybeRecalibrate() {
  if (S.busy || S.tour || document.hidden || S.workers.length || !S.calibIdle) return;
  if (performance.now() - S.calibAt < 8000 || S.idleProbe > 0.75 * S.calibIdle) return;
  S.busy = true; $("run").disabled = true; const prev = $("status").textContent;
  setStatus("Machine has settled: recalibrating latency…");
  try { await calibrateTools(); } finally { S.busy = false; $("run").disabled = false; setStatus(prev); }
}

// ------------------------------------------------------------------ results tab
function renderResults() {
  const R = S.results; if (!R) { $("res-table").innerHTML = "<p class='muted'>Results not available.</p>"; return; }
  if (R.split !== "test") $("res-title").textContent = `Evaluation on ${R.split} split (not the sealed test split)`;
  $("res-meta").textContent = `${R.split} split · evaluated ${R.date} · ${R.images} boards (${R.defects} defective) × ${R.conditions.length} conditions × ${Object.keys(R.loads).length} CPU loads · ${R.episodes_per_policy} episodes per policy`;
  const cols = [["defect_caught_auto", "Defects auto-caught", 1], ["defect_review_rate", "Defects → review", 1], ["false_accept_rate", "False-accept", 1],
    ["false_reject_rate", "False-reject", 1], ["coverage", "Coverage", 1], ["latency_p50_ms", "P50 ms", 0], ["latency_p95_ms", "P95 ms", 0], ["cpu_ms_mean", "CPU ms", 0]];
  const fmt = (v, pct) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : pct ? `${(100 * v).toFixed(1)}%` : v.toFixed(1);
  let h = "<table class='restable'><thead><tr><th>Policy</th>" + cols.map(c => `<th>${c[1]}</th>`).join("") + "</tr></thead><tbody>";
  for (const [p, m] of Object.entries(R.overall)) {
    h += `<tr${p.startsWith("adaptedge") ? " class='ours'" : ""}><td>${p}</td>` + cols.map(([k, , pct]) => {
      const ci = m.ci95 && m.ci95[k];
      return `<td>${fmt(m[k], pct)}${ci && ci[0] !== null ? `<br><span class="muted small">[${fmt(ci[0], pct)}, ${fmt(ci[1], pct)}]</span>` : ""}</td>`;
    }).join("") + "</tr>";
  }
  $("res-table").innerHTML = h + "</tbody></table><p class='muted small'>Brackets: 95% cluster-bootstrap CI (resampling boards). Defect rates are over defective episodes; false-reject over normal episodes.</p>";
  $("res-plots").innerHTML = (R.plots || []).map(p => `<figure><img src="${p.file}" alt="${p.caption}"><figcaption>${p.caption}</figcaption></figure>`).join("");
  $("res-notes").innerHTML = (R.notes || []).map(n => `<p>${n}</p>`).join("");
  $("limits").innerHTML = (R.limitations || []).map(l => `<li>${l}</li>`).join("");
}
async function renderLLMExamples() {
  try {
    const ex = await getJSON("data/llm_examples.json");
    $("llm-meta").textContent = `${ex.model} · ${ex.items.length} recorded test traces · validator pass ${ex.pass}/${ex.items.length}`;
    $("llm-examples").innerHTML = ex.items.slice(0, 6).map(it => `<div class="llm-ex"><div class="muted small">${it.context}</div><p>${it.en}</p><p class="ar">${it.ar}</p></div>`).join("");
  } catch {
    $("llm-meta").textContent = "template · grounded by construction";
    $("llm-examples").innerHTML = `<p>Every English and Arabic explanation on this page is filled in from a fixed bilingual template using only the
      decision trace: the verdict, the reason codes and the predicted numbers. It cannot change a verdict or add a number that is not in the trace.</p>
      <p class="muted small">An optional local LLM mode (FastAPI + Gemini) exists in the code. It is grounded in the same trace and checked by a validator
      that rejects any number or verdict not in the trace, falling back to the template. It was <b>not used</b> for this submission: the Gemini API
      project required paid billing, which we did not enable. No LLM output appears in this demo or video.</p>`;
  }
}

// ------------------------------------------------------------------ boot
async function boot() {
  document.querySelectorAll(".tab").forEach(b => b.onclick = () => showTab(b.dataset.tab));
  ["s-blur", "s-dark", "s-noise"].forEach(id => $(id).addEventListener("input", scheduleRefresh));
  $("s-load").addEventListener("input", e => setLoad(+e.target.value));
  $("s-replay").addEventListener("change", e => $("sim-chip").classList.toggle("hidden", !e.target.value));
  $("run").onclick = () => runInspection();
  setStatus("Loading registry and predictors…");
  const [policy, outcome, latency, demo, registry] = await Promise.all(["data/policy.json", "data/outcome.json", "data/latency.json", "data/demo.json", "data/registry.json"].map(getJSON));
  S.policy = policy; S.pred = new Predictors(outcome, latency); S.demo = demo.items;
  if (policy.version) {
    $("pol-ver").textContent = policy.version === "v2" ? "policy v2 · post-test latency-table fix (validated on val only)" : "policy v1 · evaluated on sealed test";
    $("pol-ver").title = policy.version_note || "";
  }
  registry.actions.forEach(a => { S.reg[a.id] = a; });
  $("about-hashes").textContent = "Model SHA-256: " + registry.actions.map(a => `${a.id} ${a.model_sha256.slice(0, 12)}…`).join(" · ");
  $("c-tol").value = (100 * policy.config.risk_tolerance).toFixed(1); $("c-fn").value = policy.config.c_fn; $("c-fp").value = policy.config.c_fp; $("c-rev").value = policy.config.c_review;
  $("thumbs").innerHTML = S.demo.map((d, i) => `<img src="data/demo/${d.file}" title="${d.id}" data-i="${i}">`).join("");
  document.querySelectorAll(".thumbs img").forEach(el => el.onclick = () => selectDemo(+el.dataset.i));
  const files = [...new Set(registry.actions.map(a => a.model_file))];
  const MB = x => (x / 1048576).toFixed(0);
  const bufs = await fetchWithProgress([...files.map(f => `models/${f}`), "vendor/ort/ort-wasm-simd-threaded.wasm"], (g, t) => {
    const pct = t ? Math.min(99, Math.floor(100 * g / t)) : 0;
    setStatus(`Downloading 4 models + ONNX Runtime… ${MB(g)} / ${t ? MB(t) : "~67"} MB (first visit only)`);
    $("run").textContent = `Loading models… ${pct}%`;
  });
  setStatus("Starting the inference worker…"); $("run").textContent = "Starting inference worker…";
  await call("init", { wasmPaths: new URL("vendor/ort/", location.href).href, wasmBinary: bufs[files.length],
    models: files.map((f, i) => ({ file: f, bytes: bufs[i] })) });
  $("run").textContent = "Calibrating…";
  await selectDemo(0);
  await calibrate();
  try { S.results = await getJSON("data/results.json"); } catch { S.results = null; }
  renderResults(); renderLLMExamples();
  try { const r = await fetch("api/health"); S.liveApi = r.ok && (await r.json()).llm === true; } catch { S.liveApi = false; }
  setStatus(`Ready · ${navigator.hardwareConcurrency} cores · WASM 1 thread${S.liveApi ? " · live LLM" : ""}`);
  $("run").disabled = false; $("run").textContent = "Inspect board";
  setInterval(async () => { if (!S.busy) { await measureProbe(); await maybeRecalibrate(); } }, 1500);
  initLine({ S, $, inspectForLine, sleep });
  if (new URLSearchParams(location.search).get("tour") === "1") { const m = await import("./tour.js"); m.runTour({ S, $, selectDemo, setLoad, refresh, runInspection, showTab, sleep, runLine }); }
}
export function showTab(t) {
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === t));
  document.querySelectorAll(".tabpane").forEach(p => p.classList.toggle("active", p.id === `tab-${t}`));
}
boot().catch(e => { console.error(e); setStatus("Error: " + e.message); });
