// Node check: browser image ops vs Python reference. Run: node scripts/js_parity.mjs
import fs from "fs";
import * as ops from "../web/js/imageops.js";
const D = "outputs/parity/", items = JSON.parse(fs.readFileSync(D + "items.json"));
const load = k => ({ w: 512, h: 512, d: new Uint8ClampedArray(fs.readFileSync(D + k + ".rgba")) });
const rep = { features_max_rel_diff: 0, tensor_max_abs: 0, tensor_mean_abs: 0, clahe_mean_abs: 0, clahe_max_abs: 0, blur_mean_abs: 0, blur_max_abs: 0, n: items.length };
let tm = 0, cm = 0;
for (const it of items) {
  const im = load(it.key);
  const f = ops.qualityFeatures(im);
  for (const k of ["brightness", "contrast", "blur_score", "noise_proxy"]) rep.features_max_rel_diff = Math.max(rep.features_max_rel_diff, Math.abs(f[k] - it.features[k]) / Math.max(1e-9, Math.abs(it.features[k])));
  const t = ops.toTensorData(im, 224), ref = new Float32Array(fs.readFileSync(D + it.key + ".t224").buffer.slice(0));
  let s = 0; for (let i = 0; i < t.length; i++) { const e = Math.abs(t[i] - ref[i]); s += e; rep.tensor_max_abs = Math.max(rep.tensor_max_abs, e); } tm += s / t.length;
  const c = ops.claheLab(im), cref = fs.readFileSync(D + it.key + ".clahe");
  let cs = 0; for (let i = 0, j = 0; i < c.d.length; i += 4, j += 3) for (let ch = 0; ch < 3; ch++) { const e = Math.abs(c.d[i + ch] - cref[j + ch]); cs += e; rep.clahe_max_abs = Math.max(rep.clahe_max_abs, e); } cm += cs / (512 * 512 * 3);
  if (it.blur_ref) {
    const b = ops.gaussianBlur(load(it.clean_key), 2.0), bref = fs.readFileSync(D + it.blur_ref);
    let bs = 0; for (let i = 0, j = 0; i < b.d.length; i += 4, j += 3) for (let ch = 0; ch < 3; ch++) { const e = Math.abs(b.d[i + ch] - bref[j + ch]); bs += e; rep.blur_max_abs = Math.max(rep.blur_max_abs, e); }
    rep.blur_mean_abs = Math.max(rep.blur_mean_abs, bs / (512 * 512 * 3));
  }
}
rep.tensor_mean_abs = tm / items.length; rep.clahe_mean_abs = cm / items.length;
fs.writeFileSync(D + "parity_report.json", JSON.stringify(rep, null, 2)); console.log(rep);
