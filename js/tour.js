// Autoplay tour (?tour=1). Scene start times come from tour/timings.json (measured narration durations),
// so the page follows the voice track. Every inspection in the tour is a real, live run.
export async function runTour(ctx) {
  const { S, $, selectDemo, setLoad, refresh, runInspection, showTab, sleep, runLine } = ctx;
  S.tour = true; document.body.classList.add("tour");
  const T = await (await fetch("tour/timings.json", { cache: "no-cache" })).json();
  const sc = await (await fetch("tour/scenario.json", { cache: "no-cache" })).json();
  const ov = $("overlay"), cap = $("caption");
  const start = performance.now();
  window.__tourT0 = performance.timeOrigin + start; window.__tourTraces = [];
  const inspectNow = async () => { const t = await runInspection(); if (t) window.__tourTraces.push(JSON.parse(JSON.stringify(t))); return t; };
  const at = async sec => { const w = start + sec * 1000 - performance.now(); if (w > 0) await sleep(w); };
  const caption = (en, ar) => { cap.innerHTML = `${en}${ar ? `<span class="ar">${ar}</span>` : ""}`; cap.classList.remove("hidden"); };
  const slide = html => { ov.innerHTML = `<div class="slide">${html}</div>`; ov.classList.remove("hidden"); };
  const hide = () => ov.classList.add("hidden");
  const setSlider = async (id, to, ms = 1600) => {
    const el = $(id), from = +el.value, n = 16;
    for (let i = 1; i <= n; i++) { el.value = from + (to - from) * i / n; el.dispatchEvent(new Event("input")); await sleep(ms / n); }
  };
  const setVal = (id, v) => { $(id).value = v; };
  const scene = id => T.scenes.find(s => s.id === id);
  window.__tourState = "running";

  // 1. hook
  let s = scene("hook"); await at(s.start);
  slide(`<h2>AI SUMMIT 2026 · AGENTIC AI &amp; AUTONOMOUS SYSTEMS</h2><h1>AdaptEdge AI</h1><p>Risk-aware autonomous edge inspection for printed circuit boards</p>
    <p class="team">Ahmed Nasr · Youssef Allam · Omar Tamer<br>Supervisor: Dr. Mohamed Tolba</p>`);
  caption(s.caption_en, s.caption_ar);

  // 2. idea: architecture loop
  s = scene("idea"); await at(s.start);
  slide(`<h2>THE MODEL IS A TOOL · THE AGENT DECIDES</h2><div class="loop" id="tl"><div>Observe</div><i>→</i><div>Predict</div><i>→</i><div>Plan</div><i>→</i><div>Execute</div><i>→</i><div>Verify</div></div>
    <p>Four real ONNX tools: Fast FP32 · Fast INT8 · CLAHE-enhanced · High-res ResNet-18</p><p class="team">PASS · DEFECT · or REVIEW by a human</p>`);
  caption(s.caption_en, s.caption_ar);
  const boxes = [...document.querySelectorAll("#tl div")];
  for (let k = 0; k < 2 * boxes.length; k++) { boxes.forEach((b, i) => b.classList.toggle("lit", i === k % boxes.length)); await sleep(Math.min(1400, (s.duration * 1000) / (2 * boxes.length + 1))); }

  // 3. normal board, low load
  s = scene("normal"); await at(s.start);
  hide(); showTab("control"); caption(s.caption_en, s.caption_ar);
  await selectDemo(sc.normal.demo_index); setVal("c-deadline", sc.normal.deadline_ms); setLoad(0); $("s-load").value = 0;
  await sleep(1200); await inspectNow();
  await sleep(2500); await inspectNow();

  // 4. low light
  s = scene("lowlight"); await at(s.start);
  caption(s.caption_en, s.caption_ar);
  await setSlider("s-dark", sc.lowlight.dark, 2500); refresh();
  await sleep(600); await inspectNow();

  // 5. CPU contention: first live (idle), then the SIMULATED replay of the heavy load recorded while profiling
  s = scene("contention"); await at(s.start);
  caption(s.caption_en, s.caption_ar);
  await setSlider("s-dark", 1.0, 800); refresh();
  setVal("c-deadline", sc.contention.deadline_ms); $("s-replay").value = ""; $("sim-chip").classList.add("hidden");
  await sleep(800); await inspectNow();
  await sleep(2500);
  $("s-replay").value = sc.contention.replay || "heavy"; $("s-replay").dispatchEvent(new Event("change"));
  document.querySelector("#s-replay").closest("label").classList.add("flash");
  await sleep(1500); await inspectNow();
  document.querySelector("#s-replay").closest("label").classList.remove("flash");

  // 6. ambiguous / impossible -> REVIEW, Arabic explanation highlighted
  s = scene("review"); await at(s.start);
  caption(s.caption_en, s.caption_ar);
  setLoad(0); $("s-load").value = 0; $("s-replay").value = ""; $("s-replay").dispatchEvent(new Event("change"));
  if (sc.review.demo_index !== undefined) await selectDemo(sc.review.demo_index);
  await setSlider("s-blur", sc.review.blur, 1500);
  if (sc.review.dark !== undefined) await setSlider("s-dark", sc.review.dark, 1200);
  if (sc.review.noise) await setSlider("s-noise", sc.review.noise, 1000);
  setVal("c-deadline", sc.review.deadline_ms); refresh();
  await sleep(500); await inspectNow();
  document.querySelector(".card.expl").classList.add("flash");
  document.querySelector(".card.expl").scrollIntoView({ behavior: "smooth", block: "center" });

  // 7. production line: the belt is animation; every routing decision is a live inspection of that board
  let lineDone = Promise.resolve();
  s = scene("line");
  if (s && runLine) {
    await at(s.start);
    document.querySelector(".card.expl").classList.remove("flash");
    caption(s.caption_en, s.caption_ar); hide();
    setLoad(0); $("s-load").value = 0; $("s-replay").value = ""; $("s-replay").dispatchEvent(new Event("change"));
    showTab("line"); window.scrollTo(0, 0);
    await sleep(700);
    const L = sc.line || {};
    lineDone = runLine({ order: L.order, deadline: L.deadline_ms || 120, onTrace: t => window.__tourTraces.push(JSON.parse(JSON.stringify(t))) });
  }

  // 8. results
  s = scene("results"); await at(s.start);
  document.querySelector(".card.expl").classList.remove("flash");
  caption(s.caption_en, s.caption_ar);
  slide(resultsSlide(S.results));
  if (scene("limits")) { s = scene("limits"); await at(s.start); caption(s.caption_en, s.caption_ar); slide(limitsSlide(S.results)); }

  // 9. close
  s = scene("close"); await at(s.start);
  caption(s.caption_en, s.caption_ar);
  slide(`<h2>SUSTAINABLE · ACCOUNTABLE · LOCAL</h2><h1>AdaptEdge AI</h1><p>Spend computation only where a board needs it. Defer to people when evidence is weak.</p>
    <p class="team">Ahmed Nasr · Youssef Allam · Omar Tamer · Supervisor: Dr. Mohamed Tolba<br>Demo: ${sc.demo_url}<br>Code: ${sc.repo_url}</p>
    <p class="team" style="font-size:15px">VisA dataset © Amazon Science, CC BY 4.0. Research prototype; humans remain responsible for production decisions.</p>`);
  await at(T.total_s);
  await Promise.race([lineDone, sleep(1000)]);
  window.__tourState = "done";
}

function resultsSlide(R) {
  if (!R) return "<h2>RESULTS</h2><p>Results unavailable</p>";
  const pct = v => (v === null || v === undefined) ? "–" : `${(100 * v).toFixed(1)}%`;
  const rows = Object.entries(R.overall).map(([p, m]) => {
    const ci = m.ci95 && m.ci95.false_accept_rate;
    return `<tr${p.startsWith("adaptedge") ? ' class="ours"' : ""}><td style="text-align:left">${p}</td><td>${pct(m.false_accept_rate)}<span style="font-size:14px;opacity:.7"> [${pct(ci && ci[0])}–${pct(ci && ci[1])}]</span></td>` +
      `<td>${pct(1 - m.coverage)}</td><td>${pct(m.false_reject_rate)}</td><td>${m.latency_p50_ms.toFixed(1)}</td><td>${m.latency_p95_ms.toFixed(1)}</td></tr>`;
  }).join("");
  return `<h2>SEALED TEST SPLIT · POLICY v1 · EVALUATED ONCE · ${R.date}</h2>
    <table><thead><tr><th style="text-align:left">Policy</th><th>Defects auto-passed [95% CI]</th><th>To human review</th><th>False-reject</th><th>P50 ms</th><th>P95 ms</th></tr></thead><tbody>${rows}</tbody></table>
    <p style="font-size:16px">${R.images} test boards (${R.defects} defective) × ${R.conditions.length} visual conditions × ${Object.keys(R.loads).length} CPU loads, real native inference on a laptop CPU.
    INT8 tool is broken (flags almost everything). Source: outputs/eval/summary.json.</p>`;
}
function limitsSlide(R) {
  const L = (R && R.limitations) || [];
  return `<h2>HONEST LIMITATIONS</h2><ul>${L.slice(0, 6).map(l => `<li>${l}</li>`).join("")}</ul>`;
}
