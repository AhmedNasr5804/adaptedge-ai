// Port of adaptedge/explain.py: fact sheet + template explanation (EN/AR) + number-grounding validator.
const ACTION_EN = { fast_fp32: "the fast model (MobileNetV3, FP32)", fast_int8: "the fast quantized model (INT8)",
  enhanced_fast: "the fast model with low-light enhancement (CLAHE)", highres_resnet: "the high-resolution model (ResNet-18 at 384 px)" };
const ACTION_AR = { fast_fp32: "النموذج السريع (MobileNetV3، دقة FP32)", fast_int8: "النموذج السريع المكمَّم (INT8)",
  enhanced_fast: "النموذج السريع مع تحسين الإضاءة (CLAHE)", highres_resnet: "نموذج الدقة العالية (ResNet-18 بدقة 384 بكسل)" };
const VERDICT_AR = { PASS: "سليمة (PASS)", DEFECT: "معيبة (DEFECT)", REVIEW: "تُحال إلى مراجعة بشرية (REVIEW)" };
const NAME_NUMBERS = [3, 18, 384, 224, 8, 32, 50, 95];
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const r1 = x => Math.round(x * 10) / 10, r2 = x => Math.round(x * 100) / 100;
const pct = x => `${x.toFixed(1)}%`;

export function factsFromTrace(t, riskTol) {
  const plans = t.steps.filter(s => s.step === "plan"), first = plans[0] || {};
  const cands = (first.candidates || []).map(c => {
    const d = { action: c.action, status: c.status, reason: c.reason };
    if (c.p_fn !== undefined) { d.miss_risk_pct = r1(100 * c.p_fn); d.p95_ms = Math.round(c.p95_ms); }
    return d;
  });
  const attempts = t.attempts.filter(a => a.prob_defect !== undefined).map(a => ({ action: a.action, defect_probability: r2(a.prob_defect), verdict: a.verdict }));
  return { verdict: t.verdict, deadline_ms: Math.round(t.deadline_ms), remaining_budget_ms_at_plan: Math.round(first.remaining_ms ?? t.deadline_ms),
    risk_tolerance_pct: r1(100 * riskTol), candidates_first_plan: cands, attempts, retried: attempts.length > 1,
    reason_codes: t.reason_codes, total_time_ms: Math.round(t.elapsed_ms), deadline_violated: !!t.deadline_violated };
}

export function templateExplanation(f) {
  const v = f.verdict, en = [`Verdict: ${v}.`], ar = [`الحكم: اللوحة ${VERDICT_AR[v]}.`];
  const sel = f.candidates_first_plan.find(c => c.status === "selected");
  const excl = f.candidates_first_plan.filter(c => c.status === "excluded" && c.p95_ms !== undefined);
  if (sel) {
    en.push(`The agent chose ${ACTION_EN[sel.action]}: lowest expected cost among feasible options, with predicted miss risk ${pct(sel.miss_risk_pct)} and predicted P95 time ${sel.p95_ms} ms within the ${f.remaining_budget_ms_at_plan} ms budget.`);
    ar.push(`اختار الوكيل ${ACTION_AR[sel.action]} لأنه الأقل تكلفة متوقعة بين الخيارات الممكنة، باحتمال تفويت عيب متوقع ${pct(sel.miss_risk_pct)} وزمن P95 متوقع ${sel.p95_ms} مللي ثانية ضمن الميزانية المتاحة ${f.remaining_budget_ms_at_plan} مللي ثانية.`);
  }
  excl.slice(0, 2).forEach(c => {
    if (c.reason.endsWith("P95_OVER_BUDGET")) {
      en.push(`${cap(ACTION_EN[c.action])} was excluded: its predicted P95 time (${c.p95_ms} ms) exceeds the remaining budget.`);
      ar.push(`استُبعد ${ACTION_AR[c.action]} لأن زمنه المتوقع P95 (${c.p95_ms} مللي ثانية) يتجاوز الميزانية المتبقية.`);
    } else if (c.reason.endsWith("RISK_OVER_TOLERANCE")) {
      en.push(`${cap(ACTION_EN[c.action])} was excluded: predicted miss risk ${pct(c.miss_risk_pct)} is above the ${pct(f.risk_tolerance_pct)} tolerance.`);
      ar.push(`استُبعد ${ACTION_AR[c.action]} لأن خطر تفويت العيب المتوقع ${pct(c.miss_risk_pct)} أعلى من الحد المسموح ${pct(f.risk_tolerance_pct)}.`);
    }
  });
  const att = f.attempts;
  if (f.retried) {
    en.push(`The first result was inconclusive (defect probability ${att[0].defect_probability.toFixed(2)}), so the agent retried once with ${ACTION_EN[att[1].action]}.`);
    ar.push(`كانت النتيجة الأولى غير حاسمة (احتمال العيب ${att[0].defect_probability.toFixed(2)})، فأعاد الوكيل المحاولة مرة واحدة باستخدام ${ACTION_AR[att[1].action]}.`);
  }
  if (v === "REVIEW") {
    if (f.reason_codes.some(c => c.startsWith("REVIEW_NO_FEASIBLE") || c === "REVIEW_BUDGET_EXHAUSTED")) {
      en.push("No automatic option met both the deadline and the risk tolerance, so the board goes to a human inspector instead of a guess.");
      ar.push("لم يحقق أي خيار تلقائي شرطَي الزمن والخطر معاً، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.");
    } else if (f.reason_codes.includes("REVIEW_CHEAPER_THAN_BEST_ACTION")) {
      en.push("Every remaining automatic option had a higher expected cost than a human review, so the board goes to a human inspector instead of a guess.");
      ar.push("كانت التكلفة المتوقعة لكل خيار تلقائي متبقٍّ أعلى من تكلفة المراجعة البشرية، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.");
    } else {
      en.push("The evidence stayed inconclusive, so the board goes to a human inspector instead of a guess.");
      ar.push("بقيت الأدلة غير حاسمة، لذلك أُحيلت اللوحة إلى مفتش بشري بدلاً من التخمين.");
    }
  } else if (att.length) {
    en.push(`Final defect probability ${att[att.length - 1].defect_probability.toFixed(2)}; total time ${f.total_time_ms} ms.`);
    ar.push(`احتمال العيب النهائي ${att[att.length - 1].defect_probability.toFixed(2)}، والزمن الكلي ${f.total_time_ms} مللي ثانية.`);
  }
  return { en: en.join(" "), ar: ar.join(" "), source: "template" };
}

export function validate(expl, f) {
  const allowed = new Set(NAME_NUMBERS.map(n => n.toFixed(2)));
  (function walk(x) {
    if (typeof x === "boolean" || x === null || x === undefined) return;
    if (typeof x === "number") allowed.add(r2(x).toFixed(2));
    else if (Array.isArray(x)) x.forEach(walk);
    else if (typeof x === "object") Object.values(x).forEach(walk);
  })(f);
  const problems = [];
  for (const lang of ["en", "ar"]) {
    const txt = (expl[lang] || "").replace(/[٠-٩]/g, d => "٠١٢٣٤٥٦٧٨٩".indexOf(d)).replace(/٫/g, ".");
    if (!txt.trim()) { problems.push(`${lang}: empty`); continue; }
    if (!txt.includes(f.verdict)) problems.push(`${lang}: verdict missing`);
    ["PASS", "DEFECT", "REVIEW"].filter(o => o !== f.verdict).forEach(o => { if (new RegExp(`\\b${o}\\b`).test(txt)) problems.push(`${lang}: other verdict ${o}`); });
    (txt.match(/\d+(?:\.\d+)?/g) || []).forEach(n => { if (!allowed.has(r2(parseFloat(n)).toFixed(2))) problems.push(`${lang}: ungrounded ${n}`); });
  }
  return [problems.length === 0, problems];
}
