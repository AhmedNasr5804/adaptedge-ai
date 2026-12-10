// Browser ports of adaptedge/corruptions.py. Images are {w, h, d: Uint8ClampedArray RGBA}.
// quality features are an exact port; blur/resize/CLAHE follow OpenCV's algorithms (+-1 level rounding).

export function cloneImg(im) { return { w: im.w, h: im.h, d: new Uint8ClampedArray(im.d) }; }

// ---------------------------------------------------------------- disturbances
function gaussKernel(sigma) {
  const k = (Math.round(sigma * 3 * 2 + 1)) | 1;           // OpenCV ksize rule for 8U
  const r = (k - 1) / 2, w = new Float64Array(k);
  let s = 0;
  for (let i = 0; i < k; i++) { const x = i - r; w[i] = Math.exp(-(x * x) / (2 * sigma * sigma)); s += w[i]; }
  for (let i = 0; i < k; i++) w[i] /= s;
  return { w, r };
}
const reflect101 = (i, n) => { while (i < 0 || i >= n) { i = i < 0 ? -i : 2 * n - 2 - i; } return i; };

export function gaussianBlur(im, sigma) {
  if (sigma <= 0) return cloneImg(im);
  const { w, r } = gaussKernel(sigma), W = im.w, H = im.h, src = im.d;
  const tmp = new Float32Array(W * H * 3), out = cloneImg(im);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0, b = 0, c = 0;
    for (let k = -r; k <= r; k++) { const p = (y * W + reflect101(x + k, W)) * 4, wk = w[k + r]; a += src[p] * wk; b += src[p + 1] * wk; c += src[p + 2] * wk; }
    const q = (y * W + x) * 3; tmp[q] = a; tmp[q + 1] = b; tmp[q + 2] = c;
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0, b = 0, c = 0;
    for (let k = -r; k <= r; k++) { const q = (reflect101(y + k, H) * W + x) * 3, wk = w[k + r]; a += tmp[q] * wk; b += tmp[q + 1] * wk; c += tmp[q + 2] * wk; }
    const p = (y * W + x) * 4; out.d[p] = Math.round(a); out.d[p + 1] = Math.round(b); out.d[p + 2] = Math.round(c);
  }
  return out;
}

export function darken(im, f) {
  const out = cloneImg(im);
  for (let i = 0; i < out.d.length; i += 4) { out.d[i] = Math.round(im.d[i] * f); out.d[i + 1] = Math.round(im.d[i + 1] * f); out.d[i + 2] = Math.round(im.d[i + 2] * f); }
  return out;
}

function mulberry32(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

export function addNoise(im, sigma, seed = 1234) {
  if (sigma <= 0) return cloneImg(im);
  const out = cloneImg(im), rnd = mulberry32(seed);
  for (let i = 0; i < out.d.length; i += 4) for (let c = 0; c < 3; c++) {
    const u = Math.max(rnd(), 1e-12), v = rnd();
    out.d[i + c] = Math.round(im.d[i + c] + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v));
  }
  return out;
}

// ---------------------------------------------------------------- quality features (exact port)
export function grayU8Half(im) {
  const W = im.w / 2, H = im.h / 2, g = new Uint8Array(W * H), d = im.d, w2 = im.w;
  const gv = (x, y) => { const p = (y * w2 + x) * 4; return 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const m = (gv(2 * x, 2 * y) + gv(2 * x + 1, 2 * y) + gv(2 * x, 2 * y + 1) + gv(2 * x + 1, 2 * y + 1)) / 4;
    g[y * W + x] = Math.floor(m + 0.5);
  }
  return { g, W, H };
}

function median9(a) { a.sort((x, y) => x - y); return a[4]; }

export function qualityFeatures(im) {
  const { g, W, H } = grayU8Half(im);
  let s = 0, s2 = 0;
  for (let i = 0; i < g.length; i++) { s += g[i]; s2 += g[i] * g[i]; }
  const n = g.length, mean = s / n, std = Math.sqrt(Math.max(s2 / n - mean * mean, 0));
  let ls = 0, ls2 = 0, nr = 0, m = 0;
  const buf = new Array(9);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const c = g[y * W + x];
    const lap = g[(y - 1) * W + x] + g[(y + 1) * W + x] + g[y * W + x - 1] + g[y * W + x + 1] - 4 * c;
    ls += lap; ls2 += lap * lap;
    let k = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) buf[k++] = g[(y + dy) * W + x + dx];
    nr += Math.abs(c - median9(buf)); m++;
  }
  const lm = ls / m, blur = ls2 / m - lm * lm;
  return { brightness: mean / 255, contrast: std / 255, blur_score: blur, log_blur: Math.log1p(blur), noise_proxy: nr / m / 255 };
}

// ---------------------------------------------------------------- CLAHE on Lab L (OpenCV algorithm)
const srgb2lin = new Float64Array(256).map((_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
const lin2srgb = v => { v = v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055; return Math.min(255, Math.max(0, Math.round(v * 255))); };
const Xn = 0.950456, Zn = 1.088754;
const fLab = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
const fInv = t => { const t3 = t * t * t; return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787; };

export function claheLab(im, clip = 2.0, grid = 8) {
  const W = im.w, H = im.h, N = W * H, L = new Uint8Array(N), A = new Float32Array(N), B = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const r = srgb2lin[im.d[4 * i]], g = srgb2lin[im.d[4 * i + 1]], b = srgb2lin[im.d[4 * i + 2]];
    const X = (0.412453 * r + 0.357580 * g + 0.180423 * b) / Xn, Y = 0.212671 * r + 0.715160 * g + 0.072169 * b, Z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / Zn;
    const fx = fLab(X), fy = fLab(Y), fz = fLab(Z);
    const l = Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y;
    L[i] = Math.min(255, Math.max(0, Math.round(l * 255 / 100)));
    A[i] = 500 * (fx - fy); B[i] = 200 * (fy - fz);
  }
  const tw = W / grid, th = H / grid, area = tw * th;
  const limit = Math.max(1, Math.floor(clip * area / 256)), luts = new Uint8Array(grid * grid * 256), hist = new Int32Array(256);
  for (let ty = 0; ty < grid; ty++) for (let tx = 0; tx < grid; tx++) {
    hist.fill(0);
    for (let y = ty * th; y < (ty + 1) * th; y++) for (let x = tx * tw; x < (tx + 1) * tw; x++) hist[L[y * W + x]]++;
    let excess = 0;
    for (let i = 0; i < 256; i++) if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
    const batch = Math.floor(excess / 256); let resid = excess - batch * 256;
    for (let i = 0; i < 256; i++) hist[i] += batch;
    if (resid > 0) { const step = Math.max(Math.floor(256 / resid), 1); for (let i = 0; i < 256 && resid > 0; i += step, resid--) hist[i]++; }
    let s = 0; const sc = 255 / area, base = (ty * grid + tx) * 256;
    for (let i = 0; i < 256; i++) { s += hist[i]; luts[base + i] = Math.min(255, Math.round(s * sc)); }
  }
  const out = cloneImg(im);
  for (let y = 0; y < H; y++) {
    const tyf = y / th - 0.5; let ty1 = Math.floor(tyf), ty2 = ty1 + 1; const ya = tyf - ty1, ya1 = 1 - ya;
    ty1 = Math.max(ty1, 0); ty2 = Math.min(ty2, grid - 1);
    for (let x = 0; x < W; x++) {
      const txf = x / tw - 0.5; let tx1 = Math.floor(txf), tx2 = tx1 + 1; const xa = txf - tx1, xa1 = 1 - xa;
      tx1 = Math.max(tx1, 0); tx2 = Math.min(tx2, grid - 1);
      const i = y * W + x, v = L[i];
      const l1 = luts[(ty1 * grid + tx1) * 256 + v] * xa1 + luts[(ty1 * grid + tx2) * 256 + v] * xa;
      const l2 = luts[(ty2 * grid + tx1) * 256 + v] * xa1 + luts[(ty2 * grid + tx2) * 256 + v] * xa;
      const nl = Math.min(255, Math.max(0, Math.round(l1 * ya1 + l2 * ya))) * 100 / 255;
      const fy = (nl + 16) / 116, fx = fy + A[i] / 500, fz = fy - B[i] / 200;
      const Y = nl > 7.9996 ? fy * fy * fy : nl / 903.3, X = fInv(fx) * Xn, Z = fInv(fz) * Zn;
      out.d[4 * i] = lin2srgb(3.240479 * X - 1.537150 * Y - 0.498535 * Z);
      out.d[4 * i + 1] = lin2srgb(-0.969256 * X + 1.875992 * Y + 0.041556 * Z);
      out.d[4 * i + 2] = lin2srgb(0.055648 * X - 0.204043 * Y + 1.057311 * Z);
    }
  }
  return out;
}

// ---------------------------------------------------------------- model input (cv2.INTER_LINEAR + ImageNet norm, NCHW)
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
export function toTensorData(im, S) {
  const W = im.w, H = im.h, out = new Float32Array(3 * S * S), sx = W / S, sy = H / S, plane = S * S;
  for (let y = 0; y < S; y++) {
    let fy = (y + 0.5) * sy - 0.5, y0 = Math.floor(fy); let wy = fy - y0;
    if (y0 < 0) { y0 = 0; wy = 0; } let y1 = Math.min(y0 + 1, H - 1); if (y0 >= H - 1) { y0 = H - 1; y1 = H - 1; wy = 0; }
    for (let x = 0; x < S; x++) {
      let fx = (x + 0.5) * sx - 0.5, x0 = Math.floor(fx); let wx = fx - x0;
      if (x0 < 0) { x0 = 0; wx = 0; } let x1 = Math.min(x0 + 1, W - 1); if (x0 >= W - 1) { x0 = W - 1; x1 = W - 1; wx = 0; }
      for (let c = 0; c < 3; c++) {
        const p00 = im.d[(y0 * W + x0) * 4 + c], p01 = im.d[(y0 * W + x1) * 4 + c], p10 = im.d[(y1 * W + x0) * 4 + c], p11 = im.d[(y1 * W + x1) * 4 + c];
        const v = Math.round((p00 * (1 - wx) + p01 * wx) * (1 - wy) + (p10 * (1 - wx) + p11 * wx) * wy);
        out[c * plane + y * S + x] = (v / 255 - MEAN[c]) / STD[c];
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- portable CPU-availability probe
export const PROBE_ITERS = 3000000;
export function loadProbe() {
  const t0 = performance.now(); let x = 0;
  for (let i = 0; i < PROBE_ITERS; i++) x = (Math.imul(x, 1103515245) + i) & 0x7fffffff;
  const dt = performance.now() - t0; if (x === -1) console.log(x); return dt;
}
