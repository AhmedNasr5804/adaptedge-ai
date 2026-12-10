// Animated production line. The belt, its speed and the board spacing are illustrative animation, not a
// measured line rate. Every routing decision is real: when a board reaches the inspection station, the
// AdaptEdge agent inspects that board image live (real ONNX inference in this browser), and its verdict
// (PASS / DEFECT / REVIEW) sets the diverter. Ground truth is shown in the feed for transparency only.
import { SHORT } from "./planner.js";

const W = 1600, H = 640, BELT_Y = 320, STATION_X = 690, DIVERT_X = 930, BIN_X = 1400, BIN_W = 180, BOARD = 104;
const SPEED = 300, SPACING = 200, MIN_SCAN_MS = 950;
const LANES = {
  REVIEW: { y: 126, color: "#f5b14c", label: "HUMAN REVIEW", ar: "مراجعة بشرية" },
  PASS: { y: 320, color: "#4ade80", label: "CLEAR · PASS", ar: "سليمة" },
  DEFECT: { y: 514, color: "#f87171", label: "DEFECT", ar: "معيبة" },
};
const DEFAULT_ORDER = [0, 1, 7, 2, 4, 3, 8, 9, 5, 6];

let C, cv, g, imgs = [], L = null, raf = 0;

const lanePath = k => [[STATION_X, BELT_Y], [DIVERT_X, BELT_Y], [DIVERT_X + 170, LANES[k].y], [BIN_X - 10, LANES[k].y]];
function pathLen(p) { let s = 0; for (let i = 1; i < p.length; i++) s += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); return s; }
function pointAt(p, s) {
  for (let i = 1; i < p.length; i++) {
    const d = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    if (s <= d) { const f = s / d; return [p[i - 1][0] + f * (p[i][0] - p[i - 1][0]), p[i - 1][1] + f * (p[i][1] - p[i - 1][1])]; }
    s -= d;
  }
  return p[p.length - 1];
}

export function initLine(ctx) {
  C = ctx; cv = ctx.$("line-canvas"); if (!cv) return;
  g = cv.getContext("2d");
  imgs = ctx.S.demo.map(d => { const im = new Image(); im.src = `data/demo/${d.file}`; return im; });
  ctx.$("line-start").onclick = () => runLine({ deadline: +ctx.$("line-deadline").value });
  ctx.$("line-start").disabled = false;
  reset(DEFAULT_ORDER, +ctx.$("line-deadline").value);
  draw(performance.now());
}

function reset(order, deadline) {
  L = { order, deadline, t: 0, belt: 0, counts: { PASS: 0, DEFECT: 0, REVIEW: 0 }, lit: {}, lastLane: "PASS", msg: null,
    boards: order.map((i, k) => ({ i, k, x: -BOARD / 2 - k * SPACING, phase: "belt", s: 0, trace: null, err: null })) };
  C.$("line-feed").innerHTML = "";
  C.$("line-stat").textContent = `${order.length} boards queued · deadline ${deadline} ms`;
}

export function runLine({ order = DEFAULT_ORDER, deadline = 120, onTrace = null } = {}) {
  cancelAnimationFrame(raf);
  reset(order, deadline);
  C.$("line-start").disabled = true;
  return new Promise(resolve => {
    let prev = performance.now();
    const frame = now => {
      const dt = Math.min(0.05, (now - prev) / 1000); prev = now;
      update(dt, now, onTrace);
      draw(now);
      if (L.boards.every(b => b.phase === "done")) {
        C.$("line-start").disabled = false;
        C.$("line-stat").textContent = `Done · ${L.counts.PASS} clear · ${L.counts.DEFECT} defect · ${L.counts.REVIEW} human review`;
        resolve(L.boards.map(b => b.trace));
        return;
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  });
}

function update(dt, now, onTrace) {
  L.t += dt;
  const B = L.boards;
  let moving = false;
  for (let k = 0; k < B.length; k++) {
    const b = B[k], p = B[k - 1];
    if (b.phase === "belt") {
      let limit = STATION_X;
      if (p && (p.phase === "belt" || p.phase === "scan")) limit = Math.min(limit, p.x - SPACING);
      const nx = Math.min(limit, b.x + SPEED * dt);
      if (nx > b.x) moving = true;
      b.x = nx;
      if (b.x >= STATION_X && (!p || p.phase === "route" || p.phase === "done")) {
        b.phase = "scan"; b.scanT = now; L.msg = { text: `Inspecting ${C.S.demo[b.i].id} · live agent…`, color: "#8aa1b4" };
        C.inspectForLine(b.i, L.deadline).then(t => { b.trace = t; }).catch(e => { b.err = e; });
      }
    } else if (b.phase === "scan") {
      if ((b.trace || b.err) && now - b.scanT >= MIN_SCAN_MS) {
        const lane = b.trace ? b.trace.verdict : "REVIEW";
        b.lane = lane; b.path = lanePath(lane); b.len = pathLen(b.path); b.phase = "route"; b.s = 0;
        L.lit[lane] = now; L.lastLane = lane; L.counts[lane]++; b.slot = L.counts[lane] - 1;
        const t = b.trace;
        L.msg = t ? { text: `${t.actions_executed.length ? t.actions_executed.map(a => SHORT[a]).join(" → ") : "no tool run"}` +
          `${t.attempts.length ? ` · P(defect) ${t.attempts[t.attempts.length - 1].prob_defect.toFixed(2)}` : ""} · ${t.elapsed_ms.toFixed(0)} ms  →  ${lane}`,
          color: LANES[lane].color } : { text: `Inspection error → REVIEW`, color: LANES.REVIEW.color };
        feed(b);
        if (onTrace && t) onTrace(t);
      }
    } else if (b.phase === "route") {
      b.s += SPEED * 1.15 * dt; moving = true;
      if (b.s >= b.len) b.phase = "done";
    }
  }
  if (moving) L.belt = (L.belt + SPEED * dt) % 40;
}

function feed(b) {
  const t = b.trace, d = C.S.demo[b.i], lane = b.lane;
  const li = document.createElement("li");
  const gt = d.label ? "defective" : "normal";
  const code = t ? t.reason_codes[t.reason_codes.length - 1] : "ERROR";
  li.innerHTML = `<img src="data/demo/${d.file}"><div><b class="v-${lane}">${lane}</b> <span class="mono">${d.id}</span><br>` +
    `<span class="muted small">ground truth: ${gt} · ${t ? (t.actions_executed.map(a => SHORT[a]).join(" → ") || "no tool run") + ` · ${t.elapsed_ms.toFixed(0)} ms` : ""} · ${code}</span></div>`;
  const ol = C.$("line-feed"); ol.prepend(li);
  C.$("line-stat").textContent = `${L.counts.PASS} clear · ${L.counts.DEFECT} defect · ${L.counts.REVIEW} human review · deadline ${L.deadline} ms · live CPU probe ${t ? t.state.probe_ratio.toFixed(2) : "–"}×`;
}

// ------------------------------------------------------------------ drawing
function rr(x, y, w, h, r) { g.beginPath(); g.roundRect(x, y, w, h, r); }
function text(s, x, y, size, color, align = "left", weight = 600, font = "Segoe UI") {
  g.font = `${weight} ${size}px ${font}`; g.fillStyle = color; g.textAlign = align; g.textBaseline = "middle"; g.fillText(s, x, y);
}

function draw(now) {
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#0b1620"; g.fillRect(0, 0, W, H);
  // lanes after the diverter
  for (const [k, ln] of Object.entries(LANES)) {
    const p = lanePath(k).slice(1);
    g.lineCap = "round"; g.lineJoin = "round";
    g.strokeStyle = "#16293b"; g.lineWidth = 118; g.beginPath(); p.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    const lit = L && L.lit[k] && now - L.lit[k] < 1100;
    g.strokeStyle = ln.color; g.globalAlpha = lit ? 0.95 : 0.28; g.lineWidth = lit ? 5 : 3; g.setLineDash([18, 14]);
    g.lineDashOffset = -(L ? L.belt : 0) * 1.5;
    g.beginPath(); p.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    g.setLineDash([]); g.globalAlpha = 1;
  }
  // main belt with moving rollers
  rr(0, BELT_Y - 64, DIVERT_X + 10, 128, 10); g.fillStyle = "#16293b"; g.fill();
  g.strokeStyle = "#23384c"; g.lineWidth = 2;
  for (let x = -40 + (L ? L.belt : 0); x < DIVERT_X; x += 40) { g.beginPath(); g.moveTo(x, BELT_Y - 60); g.lineTo(x, BELT_Y + 60); g.stroke(); }
  g.fillStyle = "#23384c"; g.fillRect(0, BELT_Y - 68, DIVERT_X + 10, 4); g.fillRect(0, BELT_Y + 64, DIVERT_X + 10, 4);
  // diverter flap
  const ang = { REVIEW: -0.62, PASS: 0, DEFECT: 0.62 }[L ? L.lastLane : "PASS"];
  g.save(); g.translate(DIVERT_X, BELT_Y); g.rotate(ang);
  rr(-6, -8, 86, 16, 8); g.fillStyle = L && L.lit[L.lastLane] && now - L.lit[L.lastLane] < 1100 ? LANES[L.lastLane].color : "#8aa1b4"; g.fill();
  g.restore();
  g.beginPath(); g.arc(DIVERT_X, BELT_Y, 13, 0, 7); g.fillStyle = "#0b1620"; g.fill(); g.strokeStyle = "#8aa1b4"; g.lineWidth = 3; g.stroke();
  text("DIVERTER", DIVERT_X, BELT_Y + 92, 13, "#8aa1b4", "center", 700);
  // bins
  for (const [k, ln] of Object.entries(LANES)) {
    const y0 = ln.y - 86;
    rr(BIN_X, y0, BIN_W, 172, 12); g.fillStyle = "#112130"; g.fill(); g.strokeStyle = ln.color; g.lineWidth = 2.5; g.stroke();
    text(ln.label, BIN_X + 14, y0 + 20, 15, ln.color, "left", 800);
    text(ln.ar, BIN_X + 14, y0 + 42, 14, ln.color, "left", 600, "Segoe UI");
    text(String(L ? L.counts[k] : 0), BIN_X + BIN_W - 16, y0 + 145, 34, "#e6eef5", "right", 800);
  }
  // boards: belt / scanning / routing / binned
  const B = L ? L.boards : [];
  for (const b of B) {
    const im = imgs[b.i];
    let x, y, size = BOARD;
    if (b.phase === "belt" || b.phase === "scan") { x = b.x; y = BELT_Y; }
    else if (b.phase === "route") { [x, y] = pointAt(b.path, b.s); size = BOARD - (BOARD - 44) * Math.min(1, b.s / b.len); }
    else { const col = b.slot % 3, row = Math.floor(b.slot / 3); x = BIN_X + 34 + col * 48; y = LANES[b.lane].y - 22 + row * 46; size = 40; }
    if (x < -BOARD) continue;
    g.save();
    if (b.phase === "scan") { g.shadowColor = "#2dd4bf"; g.shadowBlur = 26; }
    if (im && im.complete) g.drawImage(im, x - size / 2, y - size / 2, size, size);
    g.restore();
    g.strokeStyle = b.lane ? LANES[b.lane].color : "#23384c"; g.lineWidth = b.lane ? 3 : 2; g.strokeRect(x - size / 2, y - size / 2, size, size);
  }
  // inspection station (gantry over the belt)
  const scanning = B.find(b => b.phase === "scan");
  g.fillStyle = "#23384c"; g.fillRect(STATION_X - 92, 168, 14, 226); g.fillRect(STATION_X + 78, 168, 14, 226);
  rr(STATION_X - 100, 150, 200, 30, 6); g.fillStyle = "#16293b"; g.fill(); g.strokeStyle = "#2dd4bf"; g.lineWidth = 2; g.stroke();
  rr(STATION_X - 26, 176, 52, 30, 6); g.fillStyle = "#0f766e"; g.fill();
  g.beginPath(); g.arc(STATION_X, 206, 9, 0, 7); g.fillStyle = scanning ? "#2dd4bf" : "#0b1620"; g.fill();
  text("AdaptEdge AI agent", STATION_X, 165, 13, "#e6eef5", "center", 700);
  if (scanning) {
    g.fillStyle = "rgba(45,212,191,0.13)"; g.beginPath(); g.moveTo(STATION_X - 10, 212); g.lineTo(STATION_X + 10, 212);
    g.lineTo(STATION_X + BOARD / 2 + 8, BELT_Y + BOARD / 2); g.lineTo(STATION_X - BOARD / 2 - 8, BELT_Y + BOARD / 2); g.closePath(); g.fill();
    const sy = BELT_Y - BOARD / 2 + ((now - scanning.scanT) / 600 % 1) * BOARD;
    g.strokeStyle = "#2dd4bf"; g.lineWidth = 3; g.beginPath(); g.moveTo(STATION_X - BOARD / 2 - 6, sy); g.lineTo(STATION_X + BOARD / 2 + 6, sy); g.stroke();
  }
  text("INSPECTION STATION", STATION_X, BELT_Y + 92, 13, "#8aa1b4", "center", 700);
  // status line + HUD
  if (L && L.msg) text(L.msg.text, STATION_X, 112, 20, L.msg.color, "center", 700, "Cascadia Mono, Consolas, monospace");
  text("LIVE AGENT DECISIONS · animated belt", 20, 30, 15, "#2dd4bf", "left", 800);
  text(`deadline ${L ? L.deadline : "–"} ms · clean board images · live CPU telemetry · real ONNX inference in this browser`, 20, 54, 13, "#8aa1b4", "left", 500);
  text("CAMERA →", 20, BELT_Y - 88, 13, "#8aa1b4", "left", 700);
}
