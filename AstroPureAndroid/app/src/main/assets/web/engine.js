/* AstroPure AI — browser engine (Web Worker).
 * Port of astro_ai/{io_utils,calibration,background,stretch,models_arch,pipeline}.py.
 * Images are {h, w, data: Float32Array(h*w*3)} in HWC order, values in [0, 1]. */
'use strict';
const BASE = self.location.href.replace(/[^/]*$/, '');
let cv = null, ORT = null, denoiser = null, trailNet = null;

function post(type, payload, transfer) { self.postMessage(Object.assign({ type }, payload), transfer || []); }
function progress(stage, frac) { post('progress', { stage, frac }); }

/* ---------------- boot ---------------- */
async function boot() {
  progress('Loading image toolkit (OpenCV, 10 MB)', 0.02);
  importScripts(BASE + 'lib/pako.min.js', BASE + 'lib/utif.js');
  importScripts(BASE + 'lib/opencv.js');
  let c = self.cv;
  if (c instanceof Promise) c = await c; // some builds export a real Promise of the module
  // Emscripten modules are thenables that resolve to themselves, so never `await` them directly.
  if (!c.Mat || !c.matFromArray) await new Promise(r => { const t0 = Date.now(); (function poll() { if (c.Mat && c.matFromArray) r(); else if (Date.now() - t0 > 60000) r(); else setTimeout(poll, 50); })(); });
  if (!c.Mat) throw new Error('OpenCV failed to initialise in this browser.');
  cv = c;
  progress('Loading neural network runtime', 0.45);
  importScripts(BASE + 'lib/ort.wasm.min.js');
  ORT = self.ort;
  ORT.env.wasm.wasmPaths = BASE + 'lib/';
  const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ORT.env.wasm.numThreads = threads;
  // Model weights ship as base64 inside .js files (the host does not serve .onnx)
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
  progress('Loading AstroN2NNet denoiser', 0.6);
  importScripts(BASE + 'models/denoiser.js');
  denoiser = await ORT.InferenceSession.create(b64(self.ASTRO_MODEL_DENOISER), { executionProviders: ['wasm'] });
  delete self.ASTRO_MODEL_DENOISER;
  progress('Loading TrailSegNet detector', 0.85);
  importScripts(BASE + 'models/trail.js');
  trailNet = await ORT.InferenceSession.create(b64(self.ASTRO_MODEL_TRAIL), { executionProviders: ['wasm'] });
  delete self.ASTRO_MODEL_TRAIL;
  post('ready', { threads });
}

/* ---------------- numeric helpers ---------------- */
function selectK(a, k) { // in-place quickselect, returns a[k] of sorted order
  let lo = 0, hi = a.length - 1;
  while (hi > lo) {
    const p = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < p) i++;
      while (a[j] > p) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else break;
  }
  return a[k];
}
function percentile(src, q) { // numpy 'linear' interpolation
  const n = src.length;
  if (n === 0) return 0;
  const a = Float32Array.from(src);
  const pos = (n - 1) * q / 100, lo = Math.floor(pos), frac = pos - lo;
  const v0 = selectK(a, lo);
  if (frac === 0 || lo + 1 >= n) return v0;
  let v1 = Infinity;
  for (let i = lo + 1; i < n; i++) if (a[i] < v1) v1 = a[i];
  return v0 + (v1 - v0) * frac;
}
const median = a => percentile(a, 50);
function madOf(a, med) { const d = new Float32Array(a.length); for (let i = 0; i < a.length; i++) d[i] = Math.abs(a[i] - med); return median(d); }
function lumOf(img) {
  const n = img.h * img.w, L = new Float32Array(n), d = img.data;
  for (let i = 0, j = 0; i < n; i++, j += 3) L[i] = 0.2126 * d[j] + 0.7152 * d[j + 1] + 0.0722 * d[j + 2];
  return L;
}
function channel(img, c) { const n = img.h * img.w, o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = img.data[i * 3 + c]; return o; }
function setChannel(img, c, arr) { const n = img.h * img.w; for (let i = 0; i < n; i++) img.data[i * 3 + c] = arr[i]; }
function clip01(d) { for (let i = 0; i < d.length; i++) { const v = d[i]; d[i] = v < 0 ? 0 : v > 1 ? 1 : (v !== v ? 0 : v); } return d; }
const cloneImg = img => ({ h: img.h, w: img.w, data: img.data.slice() });
function solveLstsq(rows, z, wts, ncol) { // weighted least squares via normal equations (float64)
  const A = new Float64Array(ncol * ncol), b = new Float64Array(ncol);
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r], w2 = wts[r] * wts[r];
    for (let i = 0; i < ncol; i++) { b[i] += w2 * row[i] * z[r]; for (let j = 0; j < ncol; j++) A[i * ncol + j] += w2 * row[i] * row[j]; }
  }
  // Gaussian elimination with partial pivoting (+ tiny ridge for rank-deficient grids)
  for (let i = 0; i < ncol; i++) A[i * ncol + i] += 1e-12;
  const x = new Float64Array(ncol);
  for (let k = 0; k < ncol; k++) {
    let p = k; for (let i = k + 1; i < ncol; i++) if (Math.abs(A[i * ncol + k]) > Math.abs(A[p * ncol + k])) p = i;
    if (p !== k) { for (let j = 0; j < ncol; j++) { const t = A[k * ncol + j]; A[k * ncol + j] = A[p * ncol + j]; A[p * ncol + j] = t; } const t = b[k]; b[k] = b[p]; b[p] = t; }
    const piv = A[k * ncol + k] || 1e-30;
    for (let i = k + 1; i < ncol; i++) { const f = A[i * ncol + k] / piv; if (!f) continue; for (let j = k; j < ncol; j++) A[i * ncol + j] -= f * A[k * ncol + j]; b[i] -= f * b[k]; }
  }
  for (let i = ncol - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < ncol; j++) s -= A[i * ncol + j] * x[j]; x[i] = s / (A[i * ncol + i] || 1e-30); }
  return x;
}
let rngState = 42;
function randn() { // seeded Box-Muller
  rngState = (rngState * 1664525 + 1013904223) >>> 0; const u = (rngState + 1) / 4294967297;
  rngState = (rngState * 1664525 + 1013904223) >>> 0; const v = (rngState + 1) / 4294967297;
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ---------------- OpenCV bridges ---------------- */
function mat32(data, h, w, ch) { return cv.matFromArray(h, w, ch === 3 ? cv.CV_32FC3 : cv.CV_32FC1, data); }
function take32(m) { const o = new Float32Array(m.data32F); m.delete(); return o; }
function resize(data, h, w, ch, nw, nh, interp) {
  const s = mat32(data, h, w, ch), d = new cv.Mat();
  cv.resize(s, d, new cv.Size(nw, nh), 0, 0, interp); s.delete(); return take32(d);
}
function medianBlur3(arr, h, w) { const s = mat32(arr, h, w, 1), d = new cv.Mat(); cv.medianBlur(s, d, 3); s.delete(); return take32(d); }
function gaussBlur(arr, h, w, k, sigma) { const s = mat32(arr, h, w, 1), d = new cv.Mat(); cv.GaussianBlur(s, d, new cv.Size(k, k), sigma, sigma, cv.BORDER_DEFAULT); s.delete(); return take32(d); }
function ellipse(k) { return cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k)); }
function dilateU8(u8, h, w, k) {
  const s = cv.matFromArray(h, w, cv.CV_8UC1, u8), d = new cv.Mat(), K = ellipse(k);
  cv.dilate(s, d, K, new cv.Point(-1, -1), 1); const o = new Uint8Array(d.data); s.delete(); d.delete(); K.delete(); return o;
}

/* ---------------- io_utils ---------------- */
const srgbToLinear = x => x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
const linearToSrgb = x => x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
function mapImg(img, f) { const o = new Float32Array(img.data.length); for (let i = 0; i < o.length; i++) { let v = img.data[i]; v = v < 0 ? 0 : v > 1 ? 1 : v; o[i] = f(v); } return { h: img.h, w: img.w, data: o }; }

function parseFITS(buf) {
  const u8 = new Uint8Array(buf), dv = new DataView(buf);
  let off = 0;
  while (off + 2880 <= u8.length) {
    const hdr = {}; let end = false;
    while (!end && off + 2880 <= u8.length) {
      for (let c = 0; c < 36; c++) {
        const card = String.fromCharCode.apply(null, u8.subarray(off + c * 80, off + c * 80 + 80));
        const key = card.slice(0, 8).trim();
        if (key === 'END') { end = true; break; }
        if (card[8] === '=' && key && key !== 'HISTORY' && key !== 'COMMENT') {
          let v = card.slice(10).trim();
          if (v.startsWith("'")) { const m = v.match(/^'((?:[^']|'')*)'/); hdr[key] = m ? m[1].replace(/''/g, "'").replace(/\s+$/, '') : v; }
          else { v = v.split('/')[0].trim(); if (v === 'T') hdr[key] = true; else if (v === 'F') hdr[key] = false; else { const n = Number(v.replace('D', 'E')); hdr[key] = isNaN(n) ? v : n; } }
        }
      }
      off += 2880;
    }
    const naxis = hdr.NAXIS | 0, bitpix = hdr.BITPIX | 0;
    const dims = []; for (let i = 1; i <= naxis; i++) dims.push(hdr['NAXIS' + i] | 0);
    let count = naxis ? dims.reduce((a, b) => a * b, 1) : 0;
    if (hdr.XTENSION && hdr.XTENSION !== 'IMAGE') count = 0; // tables (incl. tile-compressed) are skipped
    const bytes = Math.abs(bitpix) / 8, size = (naxis ? dims.reduce((a, b) => a * b, 1) : 0) * bytes * Math.max(1, hdr.GCOUNT || 1) + (hdr.PCOUNT || 0) * 0;
    if (count > 0) {
      const bz = hdr.BZERO || 0, bs = hdr.BSCALE === undefined ? 1 : hdr.BSCALE;
      let unsigned = bitpix === 8 || (bitpix === 16 && bz === 32768 && bs === 1) || (bitpix === 32 && bz === 2147483648 && bs === 1);
      const arr = new Float32Array(count); let mx = -Infinity;
      for (let i = 0; i < count; i++) {
        const p = off + i * bytes; let v;
        switch (bitpix) {
          case 8: v = u8[p]; break; case 16: v = dv.getInt16(p); break; case 32: v = dv.getInt32(p); break;
          case -32: v = dv.getFloat32(p); break; case -64: v = dv.getFloat64(p); break; default: throw new Error('Unsupported FITS BITPIX ' + bitpix);
        }
        if (bitpix > 0 && bitpix !== 8) v = v * bs + bz; else if (bitpix < 0 && (bs !== 1 || bz !== 0)) v = v * bs + bz;
        arr[i] = v; if (v === v && v > mx) mx = v;
      }
      // _normalize_fits_array
      if (unsigned) { for (let i = 0; i < count; i++) arr[i] /= 65535; }
      else {
        let div = 1; if (mx > 1.5) div = mx <= 255 ? 255 : mx <= 65535 ? 65535 : mx;
        for (let i = 0; i < count; i++) { let v = arr[i] / div; if (v !== v) v = 0; else if (v === Infinity) v = 1; else if (v === -Infinity) v = 0; arr[i] = v; }
      }
      const w = dims[0], h = dims[1] || 1, nc = naxis >= 3 ? dims[2] : 1;
      if (naxis === 2) return { mono: arr, h, w, header: hdr };
      if (nc >= 3 && !(w === 3 || w === 4)) { // (C,H,W) planes -> HWC
        const data = new Float32Array(h * w * 3), plane = h * w;
        for (let c = 0; c < 3; c++) for (let i = 0; i < plane; i++) data[i * 3 + c] = arr[c * plane + i];
        return { rgb: { h, w, data }, header: hdr };
      }
      if (w === 3 || w === 4) { // stored HWC with NAXIS1 = channels
        const H = nc, W = h, data = new Float32Array(H * W * 3);
        for (let i = 0; i < H * W; i++) for (let c = 0; c < 3; c++) data[i * 3 + c] = arr[i * w + c];
        return { rgb: { h: H, w: W, data }, header: hdr };
      }
      return { mono: arr.subarray(0, h * w), h, w, header: hdr }; // odd plane count: first plane
    }
    off += Math.ceil(size / 2880) * 2880;
  }
  throw new Error('No image data found in this FITS file (tile-compressed .fz images are not supported).');
}

const BAYER = { RGGB: 'COLOR_BayerBG2RGB', BGGR: 'COLOR_BayerRG2RGB', GRBG: 'COLOR_BayerGB2RGB', GBRG: 'COLOR_BayerGR2RGB' };
function debayer(mono, h, w, pattern) {
  const u16 = new Uint16Array(h * w);
  for (let i = 0; i < u16.length; i++) { const v = mono[i] * 65535; u16[i] = v < 0 ? 0 : v > 65535 ? 65535 : v; }
  const s = cv.matFromArray(h, w, cv.CV_16UC1, u16), d = new cv.Mat();
  cv.cvtColor(s, d, cv[BAYER[(pattern || 'RGGB').toUpperCase()] || 'COLOR_BayerBG2RGB']);
  const o = new Float32Array(h * w * 3), src = d.data16U;
  for (let i = 0; i < o.length; i++) o[i] = src[i] / 65535;
  s.delete(); d.delete(); return { h, w, data: o };
}

async function loadAstroImage(name, buf, cameraHint) {
  const ext = (name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
  if (['.fits', '.fit', '.fts'].includes(ext)) {
    const f = parseFITS(buf), hdr = f.header, prof = cameraHint === 'auto' ? 'astro_fits' : cameraHint;
    let bayer = typeof hdr.BAYERPAT === 'string' ? hdr.BAYERPAT.trim().toUpperCase() : null;
    if (f.mono) {
      if (bayer && BAYER[bayer]) return { mono: f.mono, h: f.h, w: f.w, isBayer: true, bayer, profile: prof, wasSrgb: false, header: hdr };
      const d = new Float32Array(f.h * f.w * 3); for (let i = 0; i < f.mono.length; i++) d[i * 3] = d[i * 3 + 1] = d[i * 3 + 2] = f.mono[i];
      return { rgb: { h: f.h, w: f.w, data: d }, isBayer: false, profile: prof, wasSrgb: false, header: hdr };
    }
    return { rgb: f.rgb, isBayer: false, profile: prof, wasSrgb: false, header: hdr };
  }
  if (ext === '.tif' || ext === '.tiff') {
    const ifds = UTIF.decode(buf); const ifd = ifds[0]; UTIF.decodeImage(buf, ifd);
    const bps = ifd.t258 ? ifd.t258[0] : 8, spp = ifd.t277 ? ifd.t277[0] : 1, w = ifd.width, h = ifd.height;
    const le = new Uint8Array(buf)[0] === 0x49;
    if (bps === 16 && (ifd.t262 ? ifd.t262[0] : 2) >= 1) {
      const dv = new DataView(ifd.data.buffer, ifd.data.byteOffset, ifd.data.byteLength), d = new Float32Array(h * w * 3);
      for (let i = 0; i < h * w; i++) for (let c = 0; c < 3; c++) d[i * 3 + c] = dv.getUint16((i * spp + (spp >= 3 ? c : 0)) * 2, le) / 65535;
      return { rgb: { h, w, data: d }, isBayer: false, profile: cameraHint === 'auto' ? 'dslr_rgb' : cameraHint, wasSrgb: false, header: {} };
    }
    const rgba = new Uint8Array(UTIF.toRGBA8(ifd)), d = new Float32Array(h * w * 3);
    for (let i = 0; i < h * w; i++) for (let c = 0; c < 3; c++) d[i * 3 + c] = srgbToLinear(rgba[i * 4 + c] / 255);
    return { rgb: { h, w, data: d }, isBayer: false, profile: cameraHint === 'auto' ? 'dslr_rgb' : cameraHint, wasSrgb: true, header: {} };
  }
  let bmp;
  try { bmp = await createImageBitmap(new Blob([buf]), { imageOrientation: 'from-image', colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); }
  catch (e) { throw new Error(`This browser could not decode "${name}". Use FITS, PNG, JPEG, WebP or TIFF (convert HEIC to JPEG first).`); }
  const { width: w, height: h } = bmp, oc = new OffscreenCanvas(w, h), ctx = oc.getContext('2d');
  ctx.drawImage(bmp, 0, 0); const px = ctx.getImageData(0, 0, w, h).data; bmp.close();
  const lut = new Float32Array(256); for (let i = 0; i < 256; i++) lut[i] = srgbToLinear(i / 255);
  const d = new Float32Array(h * w * 3);
  for (let i = 0; i < h * w; i++) { d[i * 3] = lut[px[i * 4]]; d[i * 3 + 1] = lut[px[i * 4 + 1]]; d[i * 3 + 2] = lut[px[i * 4 + 2]]; }
  const prof = ['.jpg', '.jpeg', '.webp', '.heic'].includes(ext) ? 'phone_photo' : 'dslr_rgb';
  return { rgb: { h, w, data: d }, isBayer: false, profile: cameraHint === 'auto' ? prof : cameraHint, wasSrgb: true, header: {} };
}
function maybeDownscale(a, maxDim) {
  if (!maxDim || a.isBayer || !a.rgb) return a;
  const { h, w } = a.rgb; if (Math.max(h, w) <= maxDim) return a;
  const s = maxDim / Math.max(h, w), nw = Math.floor(w * s), nh = Math.floor(h * s);
  a.rgb = { h: nh, w: nw, data: resize(a.rgb.data, h, w, 3, nw, nh, cv.INTER_AREA) }; a.downscaledFrom = [w, h];
  return a;
}
function loadMasterRaw(frame) { if (!frame) return null; const f = parseFITS(frame.buf); return f.mono ? { arr: f.mono, h: f.h, w: f.w } : { arr: null, h: f.rgb.h, w: f.rgb.w }; }

/* ---------------- calibration ---------------- */
function cornerCenterRatio(mono, h, w) {
  const ch = Math.max(32, h >> 3), cw = Math.max(32, w >> 3);
  const center = [], corners = [];
  const y0 = Math.max(0, (h >> 1) - ch), y1 = Math.min(h, (h >> 1) + ch), x0 = Math.max(0, (w >> 1) - cw), x1 = Math.min(w, (w >> 1) + cw);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) center.push(mono[y * w + x]);
  const ys = [[0, Math.min(ch, h)], [Math.max(0, h - ch), h]], xs = [[0, Math.min(cw, w)], [Math.max(0, w - cw), w]];
  for (const [a, b] of ys) for (const [c, d] of xs) for (let y = a; y < b; y++) for (let x = c; x < d; x++) corners.push(mono[y * w + x]);
  return median(corners) / Math.max(median(center), 1e-6);
}
const grayMean = img => { const n = img.h * img.w, o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = (img.data[i * 3] + img.data[i * 3 + 1] + img.data[i * 3 + 2]) / 3; return o; };

function repairHotPixels2d(img, h, w, sig) {
  const med = medianBlur3(img, h, w), n = h * w, diff = new Float32Array(n);
  for (let i = 0; i < n; i++) diff[i] = img[i] - med[i];
  const md = median(diff), sigma = 1.4826 * (madOf(diff, md) + 1e-6);
  const out = img.slice(); let count = 0;
  for (let y = 0; y < h; y++) {
    const yu = (y - 1 + h) % h, yd = (y + 1) % h;
    for (let x = 0; x < w; x++) {
      const i = y * w + x, xl = (x - 1 + w) % w, xr = (x + 1) % w;
      const nm = Math.max(img[yu * w + x], img[yd * w + x], img[y * w + xl], img[y * w + xr]);
      if ((img[i] - nm) > sig * sigma * 0.7 && Math.abs(diff[i]) > sig * sigma) { out[i] = med[i]; count++; }
    }
  }
  return [out, count];
}
function repairHotPixelsRgb(img, sig) {
  const out = cloneImg(img); let total = 0;
  for (let c = 0; c < 3; c++) { const [o, n] = repairHotPixels2d(channel(img, c), img.h, img.w, sig); setChannel(out, c, o); total += n; }
  return [out, total];
}
function blindVignetting(img, strength = 0.85) {
  const { h, w } = img, L = lumOf(img), scale = Math.max(1, Math.floor(Math.max(h, w) / 256));
  const sw = Math.floor(w / scale), sh = Math.floor(h / scale), small = resize(L, h, w, 1, sw, sh, cv.INTER_AREA);
  const thr = percentile(small, 65), rows = [], z = [];
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    const v = small[y * sw + x]; if (!(v <= thr && v > 1e-5)) continue;
    const yn = (y - sh / 2) / (sh / 2), xn = (x - sw / 2) / (sw / 2), r2 = xn * xn + yn * yn;
    rows.push([1, r2, r2 * r2]); z.push(v);
  }
  if (z.length < 200) return [img, false];
  let wts = new Float64Array(z.length).fill(1), coef;
  for (let it = 0; it < 3; it++) {
    coef = solveLstsq(rows, z, wts, 3);
    const res = z.map((v, i) => Math.abs(v - (coef[0] + coef[1] * rows[i][1] + coef[2] * rows[i][2])));
    const m = median(res) + 1e-6; wts = Float64Array.from(res, r => Math.min(1, (2 * m) / (r + 1e-6)));
  }
  const [c0, c1, c2] = coef;
  if (c0 <= 1e-5) return [img, false];
  const er = (c0 + c1 + c2) / c0; if (er >= 0.96 || er <= 0.25) return [img, false];
  const out = new Float32Array(img.data.length);
  for (let y = 0; y < h; y++) { const yn = (y - h / 2) / (h / 2); for (let x = 0; x < w; x++) {
    const xn = (x - w / 2) / (w / 2), r2 = xn * xn + yn * yn;
    let fn = (c0 + c1 * r2 + c2 * r2 * r2) / c0; fn = fn < 0.35 ? 0.35 : fn > 1.25 ? 1.25 : fn;
    const f = 1 - strength * (1 - fn), i = (y * w + x) * 3;
    for (let c = 0; c < 3; c++) { const v = img.data[i + c] / f; out[i + c] = v < 0 ? 0 : v > 1 ? 1 : v; }
  } }
  return [{ h, w, data: out }, true];
}
function calibrateImage(a, masters) {
  const rep = { mode: 'master_frames', dark: false, bias: false, flat: false, hot: 0, vignetting: false, ccBefore: 1, ccAfter: 1, skipped: [] };
  if (a.isBayer) {
    const { h, w } = a; let data = a.mono.slice(); let used = false;
    rep.ccBefore = cornerCenterRatio(data, h, w);
    const fit = (m, nm) => { if (!m) return null; const r = loadMasterRaw(m); if (r.arr && r.h === h && r.w === w) return r.arr; rep.skipped.push(nm); return null; };
    const dark = fit(masters.dark, 'dark'), bias = fit(masters.bias, 'bias'), flat = fit(masters.flat, 'flat');
    if (dark) { rep.dark = true; used = true; } if (bias) rep.bias = true; if (flat) { rep.flat = true; used = true; }
    if (dark) for (let i = 0; i < data.length; i++) data[i] -= dark[i];
    else if (bias) { for (let i = 0; i < data.length; i++) data[i] -= bias[i]; used = true; }
    const [hp, n] = repairHotPixels2d(data, h, w, 7.5); data = hp; rep.hot = n;
    if (flat) {
      let fc = flat; let fmin = Infinity; for (const v of flat) if (v < fmin) fmin = v;
      if (bias && fmin > median(bias) * 1.1) { fc = new Float32Array(flat.length); for (let i = 0; i < fc.length; i++) fc[i] = flat[i] - bias[i]; }
      const mf = median(fc);
      if (mf > 1e-5) for (let i = 0; i < data.length; i++) { let fnv = fc[i] / mf; fnv = fnv < 0.15 ? 0.15 : fnv > 3 ? 3 : fnv; data[i] /= fnv; }
    }
    clip01(data);
    let rgb = debayer(data, h, w, a.bayer);
    if (!rep.flat) { const [o, v] = blindVignetting(rgb); rgb = o; rep.vignetting = v; }
    rep.ccAfter = cornerCenterRatio(grayMean(rgb), h, w);
    if (!used) rep.mode = 'blind_self_calibration';
    return [rgb, rep];
  }
  rep.mode = 'blind_self_calibration';
  for (const k of ['dark', 'flat', 'bias']) if (masters[k]) rep.skipped.push(k);
  rep.ccBefore = cornerCenterRatio(grayMean(a.rgb), a.rgb.h, a.rgb.w);
  let [rgb, n] = repairHotPixelsRgb(a.rgb, 7.5); rep.hot = n;
  const [o, v] = blindVignetting(rgb); rgb = o; rep.vignetting = v;
  rep.ccAfter = cornerCenterRatio(grayMean(rgb), rgb.h, rgb.w);
  clip01(rgb.data);
  return [rgb, rep];
}

/* ---------------- background ---------------- */
function polyRow(x, y, deg) { const r = []; for (let i = 0; i <= deg; i++) for (let j = 0; j <= deg - i; j++) r.push(Math.pow(x, i) * Math.pow(y, j)); return r; }
function removeBackground(img, gridSize = 24, deg = 3, target = 0.015, strength = 0.95) {
  const { h, w } = img;
  const cellH = Math.max(8, Math.floor(h / gridSize)), cellW = Math.max(8, Math.floor(w / gridSize));
  const gh = Math.max(4, Math.floor(h / cellH)), gw = Math.max(4, Math.floor(w / cellW));
  const L = lumOf(img), smallL = resize(L, h, w, 1, Math.min(512, w), Math.min(512, h), cv.INTER_AREA);
  const skyUpper = percentile(smallL, 68);
  const bg = new Float32Array(h * w * 3), ped = [];
  for (let c = 0; c < 3; c++) {
    const rows = [], z = [];
    for (let iy = 0; iy < gh; iy++) { const y0 = iy * cellH, y1 = Math.min(h, (iy + 1) * cellH); if (y0 >= y1) continue;
      for (let ix = 0; ix < gw; ix++) { const x0 = ix * cellW, x1 = Math.min(w, (ix + 1) * cellW); if (x0 >= x1) continue;
        const vals = []; const size = (y1 - y0) * (x1 - x0);
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (L[y * w + x] <= skyUpper) vals.push(img.data[(y * w + x) * 3 + c]);
        if (vals.length < 0.2 * size) continue;
        const cx = ((x0 + x1) * 0.5 / Math.max(w - 1, 1)) * 2 - 1, cy = ((y0 + y1) * 0.5 / Math.max(h - 1, 1)) * 2 - 1;
        rows.push(polyRow(cx, cy, deg)); z.push(percentile(vals, 25));
      } }
    if (z.length < 12) { const m = percentile(channel(img, c), 15); for (let i = 0; i < h * w; i++) bg[i * 3 + c] = m; ped.push(m); continue; }
    let wts = new Float64Array(z.length).fill(1), coef; const nc = rows[0].length;
    for (let it = 0; it < 4; it++) {
      coef = solveLstsq(rows, z, wts, nc);
      const res = z.map((v, i) => v - rows[i].reduce((s, a, k) => s + a * coef[k], 0));
      const m = median(res.map(Math.abs)) + 1e-6;
      wts = Float64Array.from(res, r => r > 1.5 * m ? 0.1 : Math.min(1, (2 * m) / (Math.abs(r) + 1e-6)));
    }
    const surf = new Float32Array(h * w);
    const px = []; for (let x = 0; x < w; x++) px.push((x / Math.max(w - 1, 1)) * 2 - 1);
    for (let y = 0; y < h; y++) { const yn = (y / Math.max(h - 1, 1)) * 2 - 1;
      const yp = []; for (let j = 0; j <= deg; j++) yp.push(Math.pow(yn, j));
      for (let x = 0; x < w; x++) { let s = 0, k = 0, xi = 1; for (let i = 0; i <= deg; i++) { for (let j = 0; j <= deg - i; j++) s += coef[k++] * xi * yp[j]; xi *= px[x]; }
        surf[y * w + x] = s; bg[(y * w + x) * 3 + c] = s; } }
    ped.push(median(surf));
  }
  const out = new Float32Array(h * w * 3); let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < out.length; i++) { const b = bg[i]; if (b < mn) mn = b; if (b > mx) mx = b; out[i] = img.data[i] - strength * (b - target); }
  clip01(out);
  return [{ h, w, data: out }, { h, w, data: bg }, { gradient: mx - mn, pedestal: ped }];
}

/* ---------------- stretch ---------------- */
function autoColorBalance(img) {
  const out = img.data.slice(), n = img.h * img.w;
  const bg = [0, 1, 2].map(c => percentile(channel(img, c), 20)), tb = median(bg);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const v = out[i * 3 + c] - (bg[c] - tb); out[i * 3 + c] = v < 0 ? 0 : v > 1 ? 1 : v; }
  const r = { h: img.h, w: img.w, data: out };
  const hi = [0, 1, 2].map(c => percentile(channel(r, c), 99.5)), hm = median(hi);
  if (hm > 1e-4) { const g = hi.map(v => Math.min(1.35, Math.max(0.75, hm / Math.max(v, 1e-4))));
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.min(1, Math.max(0, out[i * 3 + c] * g[c])); }
  return r;
}
function autoStretch(img, targetBg = 0.16, soft = 4.0, clipSig = 2.8) {
  const n = img.h * img.w, x = clip01(img.data.slice());
  const L = lumOf({ h: img.h, w: img.w, data: x }), med = median(L), sigma = 1.4826 * (madOf(L, med) + 1e-6);
  const bp = Math.max(0, med - clipSig * sigma), den = Math.max(1 - bp, 1e-5);
  for (let i = 0; i < x.length; i++) { const v = (x[i] - bp) / den; x[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
  let med2 = median(lumOf({ h: img.h, w: img.w, data: x })); med2 = Math.min(0.5, Math.max(1e-4, med2));
  const y = Math.min(0.35, Math.max(0.05, targetBg));
  let m = (med2 * (y - 1)) / (2 * med2 * y - med2 - y); m = Math.min(0.49, Math.max(0.001, m));
  for (let i = 0; i < x.length; i++) { const v = x[i]; let d = (2 * m - 1) * v - m; if (Math.abs(d) < 1e-7) d = 1e-7; const r = ((m - 1) * v) / d; x[i] = r < 0 ? 0 : r > 1 ? 1 : r; }
  if (soft > 0) { const as = Math.asinh(soft);
    for (let i = 0; i < n; i++) { const j = i * 3, s = 0.2126 * x[j] + 0.7152 * x[j + 1] + 0.0722 * x[j + 2];
      const f = Math.asinh(soft * s) / (as * Math.max(s, 1e-5));
      for (let c = 0; c < 3; c++) { const b = Math.min(1, Math.max(0, x[j + c] * f)); x[j + c] = 0.6 * x[j + c] + 0.4 * b; } } }
  return { h: img.h, w: img.w, data: clip01(x) };
}

/* ---------------- neural models ---------------- */
async function runNet(sess, hwc, h, w) {
  const plane = h * w, chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) { chw[i] = hwc[i * 3]; chw[plane + i] = hwc[i * 3 + 1]; chw[2 * plane + i] = hwc[i * 3 + 2]; }
  const out = await sess.run({ input: new ORT.Tensor('float32', chw, [1, 3, h, w]) });
  return out.output.data;
}
function reflectPad(img, ph, pw) { // numpy 'reflect' == BORDER_REFLECT_101
  const s = mat32(img.data, img.h, img.w, 3), d = new cv.Mat();
  cv.copyMakeBorder(s, d, 0, ph, 0, pw, cv.BORDER_REFLECT_101); s.delete();
  return { h: img.h + ph, w: img.w + pw, data: take32(d) };
}
function hann(n) { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 1) / (n + 1)); return o; }
async function tiledDenoise(rgb, tile = 512, overlap = 64, strength = 0.85, protect = true, onTile) {
  const { h, w } = rgb, ph = Math.max(0, tile - h), pw = Math.max(0, tile - w);
  const img = (ph || pw) ? reflectPad(rgb, ph, pw) : rgb, ih = img.h, iw = img.w, stride = tile - overlap;
  const acc = new Float32Array(ih * iw * 3), wacc = new Float32Array(ih * iw), wy = hann(tile);
  const pos = len => { const a = []; for (let p = 0; p < Math.max(1, len - tile + 1); p += stride) a.push(p); if (a[a.length - 1] + tile < len) a.push(len - tile); return a; };
  const ys = pos(ih), xs = pos(iw), total = ys.length * xs.length; let done = 0;
  const patch = new Float32Array(tile * tile * 3);
  for (const y0 of ys) for (const x0 of xs) {
    for (let y = 0; y < tile; y++) patch.set(img.data.subarray(((y0 + y) * iw + x0) * 3, ((y0 + y) * iw + x0 + tile) * 3), y * tile * 3);
    const pred = await runNet(denoiser, patch, tile, tile), pl = tile * tile;
    for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) {
      const wv = Math.max(wy[y] * wy[x], 1e-3), k = (y0 + y) * iw + x0 + x, p = y * tile + x;
      for (let c = 0; c < 3; c++) acc[k * 3 + c] += pred[c * pl + p] * wv;
      wacc[k] += wv;
    }
    onTile && onTile(++done / total);
  }
  const n = h * w, den = new Float32Array(n * 3), shift = [0, 0, 0];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const k = y * iw + x, i = y * w + x, ww = Math.max(wacc[k], 1e-6);
    for (let c = 0; c < 3; c++) { const v = acc[k * 3 + c] / ww; den[i * 3 + c] = v; shift[c] += v - rgb.data[i * 3 + c]; } }
  for (let c = 0; c < 3; c++) shift[c] /= n;
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { const v = den[i * 3 + c] - shift[c]; den[i * 3 + c] = v < 0 ? 0 : v > 1 ? 1 : v; }
  let star = new Float32Array(n);
  if (protect) {
    const L = lumOf(rgb), med = median(L), mad = madOf(L, med) + 1e-6, thr = med + 8 * 1.4826 * mad, sc = Math.max(thr * 0.5, 1e-3);
    for (let i = 0; i < n; i++) { const v = (L[i] - thr) / sc; star[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
    star = gaussBlur(star, h, w, 5, 1.0);
  }
  let out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { const es = protect ? strength * (1 - 0.92 * star[i]) : strength;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = rgb.data[i * 3 + c] * (1 - es) + den[i * 3 + c] * es; }
  if (strength > 0.2) {
    const s = mat32(out, h, w, 3), d = new cv.Mat(); cv.bilateralFilter(s, d, 5, 0.06, 5.0, cv.BORDER_DEFAULT); s.delete();
    const bil = take32(d);
    for (let i = 0; i < n; i++) { const sw = (1 - star[i]) * 0.45 * strength; for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * (1 - sw) + bil[i * 3 + c] * sw; }
  }
  for (let i = 0; i < n; i++) if (star[i] < 0.05) for (let c = 0; c < 3; c++) { const k = i * 3 + c; if (out[k] > rgb.data[k]) out[k] = 0.3 * out[k] + 0.7 * rgb.data[k]; }
  return { h, w, data: clip01(out) };
}

async function detectAndRemoveTrails(rgb, probThresh = 0.5, minLen = 45) {
  const { h, w } = rgb, n = h * w;
  const scale = Math.min(1, 768 / Math.max(h, w));
  const sh = Math.max(64, Math.round(h * scale / 8) * 8), sw = Math.max(64, Math.round(w * scale / 8) * 8);
  const small = resize(rgb.data, h, w, 3, sw, sh, cv.INTER_AREA);
  const med = median(small), mad = madOf(small, med) + 1e-5, norm = new Float32Array(small.length);
  for (let i = 0; i < small.length; i++) { const v = (small[i] - med) / (12 * 1.4826 * mad) + 0.15; norm[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
  const logits = await runNet(trailNet, norm, sh, sw), ps = new Float32Array(sh * sw);
  for (let i = 0; i < ps.length; i++) ps[i] = 1 / (1 + Math.exp(-logits[i]));
  const probs = resize(ps, sh, sw, 1, w, h, cv.INTER_LINEAR);
  const raw = new Uint8Array(n); let any = 0;
  for (let i = 0; i < n; i++) if (probs[i] > probThresh) { raw[i] = 1; any++; }
  const empty = () => [rgb, new Uint8Array(n), 0];
  if (!any) return empty();
  const src = cv.matFromArray(h, w, cv.CV_8UC1, raw), labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
  const nl = cv.connectedComponentsWithStats(src, labels, stats, cents, 8, cv.CV_32S);
  const lab = new Int32Array(labels.data32S), st = new Int32Array(stats.data32S), sc = stats.cols;
  src.delete(); labels.delete(); stats.delete(); cents.delete();
  const minL = Math.max(25, minLen | 0), keep = new Uint8Array(nl);
  const sx = new Float64Array(nl), sy = new Float64Array(nl), sxx = new Float64Array(nl), syy = new Float64Array(nl), sxy = new Float64Array(nl), cnt = new Float64Array(nl);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const l = lab[y * w + x]; if (!l) continue; cnt[l]++; sx[l] += x; sy[l] += y; sxx[l] += x * x; syy[l] += y * y; sxy[l] += x * y; }
  let nTr = 0;
  for (let l = 1; l < nl; l++) {
    const area = st[l * sc + cv.CC_STAT_AREA], bw = st[l * sc + cv.CC_STAT_WIDTH], bh = st[l * sc + cv.CC_STAT_HEIGHT];
    if (Math.hypot(bw, bh) < minL || area < 30) continue;
    const N = cnt[l], mx = sx[l] / N, my = sy[l] / N, d = N - 1;
    const a = (sxx[l] - N * mx * mx) / d, c = (syy[l] - N * my * my) / d, b = (sxy[l] - N * mx * my) / d;
    const tr = (a + c) / 2, disc = Math.sqrt(Math.max(0, ((a - c) / 2) ** 2 + b * b));
    const lmax = Math.max(tr + disc, 1e-4), lmin = Math.max(tr - disc, 1e-4);
    if (Math.sqrt(lmax / lmin) >= 4.5) { keep[l] = 1; nTr++; }
  }
  if (!nTr) return empty();
  const ver = new Uint8Array(n); for (let i = 0; i < n; i++) if (keep[lab[i]]) ver[i] = 1;
  const dil = dilateU8(ver, h, w, 5);
  const inp = new Float32Array(n * 3), maskM = cv.matFromArray(h, w, cv.CV_8UC1, dil);
  for (let c = 0; c < 3; c++) {
    const u16 = new Uint16Array(n); for (let i = 0; i < n; i++) { const v = rgb.data[i * 3 + c] * 65535; u16[i] = v < 0 ? 0 : v > 65535 ? 65535 : v; }
    const s = cv.matFromArray(h, w, cv.CV_16UC1, u16), d = new cv.Mat();
    cv.inpaint(s, maskM, d, 5, cv.INPAINT_TELEA);
    const o = d.data16U; for (let i = 0; i < n; i++) inp[i * 3 + c] = o[i] / 65535;
    s.delete(); d.delete();
  }
  maskM.delete();
  const ringD = dilateU8(dil, h, w, 9); let ringN = 0; const ring = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (ringD[i] && !dil[i]) { ring[i] = 1; ringN++; }
  if (ringN > 20) {
    rngState = 42;
    for (let c = 0; c < 3; c++) {
      const rv = []; for (let i = 0; i < n; i++) if (ring[i]) rv.push(rgb.data[i * 3 + c]);
      const m = median(rv), std = 1.4826 * (madOf(rv, m) + 1e-6) * 0.65;
      for (let i = 0; i < n; i++) inp[i * 3 + c] = dil[i] ? inp[i * 3 + c] + randn() * std : rgb.data[i * 3 + c];
    }
  }
  return [{ h, w, data: clip01(inp) }, dil, nTr];
}

/* ---------------- frame alignment (FFT phase correlation) ---------------- */
function fft2(re, im, n, inv) { // in-place radix-2 on rows then cols (n x n)
  const line = (r, i, off, step) => {
    for (let a = 1, j = 0; a < n; a++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
      if (a < j) { const p = off + a * step, q = off + j * step; let t = r[p]; r[p] = r[q]; r[q] = t; t = i[p]; i[p] = i[q]; i[q] = t; } }
    for (let len = 2; len <= n; len <<= 1) { const ang = 2 * Math.PI / len * (inv ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
      for (let s = 0; s < n; s += len) { let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) { const p = off + (s + k) * step, q = off + (s + k + len / 2) * step;
          const tr = r[q] * cr - i[q] * ci, ti = r[q] * ci + i[q] * cr; r[q] = r[p] - tr; i[q] = i[p] - ti; r[p] += tr; i[p] += ti;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr; } } }
  };
  for (let y = 0; y < n; y++) line(re, im, y * n, 1);
  for (let x = 0; x < n; x++) line(re, im, x, n);
}
function phaseCorrelate(refGray, gray, h, w) { // returns [dx, dy]: gray ≈ ref shifted by (dx, dy)
  const N = 512, s = Math.min(1, N / Math.max(h, w));
  let [dx, dy] = phaseCorrCore(resizeIf(refGray, h, w, s), resizeIf(gray, h, w, s), Math.max(1, Math.round(h * s)), Math.max(1, Math.round(w * s)));
  dx /= s; dy /= s;
  if (s < 1) { // refine at full resolution on a central crop, offset by the coarse integer shift
    const ix = Math.round(dx), iy = Math.round(dy), cw = Math.min(N, w - 2 * Math.abs(ix) - 2), ch = Math.min(N, h - 2 * Math.abs(iy) - 2);
    if (cw > 64 && ch > 64) {
      const x0 = ((w - cw) >> 1), y0 = ((h - ch) >> 1), A = new Float32Array(cw * ch), B = new Float32Array(cw * ch);
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { A[y * cw + x] = refGray[(y0 + y) * w + x0 + x]; B[y * cw + x] = gray[(y0 + y + iy) * w + x0 + x + ix]; }
      const [rx, ry] = phaseCorrCore(A, B, ch, cw);
      if (Math.abs(rx) < 2 && Math.abs(ry) < 2) { dx = ix + rx; dy = iy + ry; }
    }
  }
  return [dx, dy];
}
function resizeIf(a, h, w, s) { return s < 1 ? resize(a, h, w, 1, Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)), cv.INTER_AREA) : a; }
function phaseCorrCore(a, b, sh, sw) {
  const N = 512;
  const hy = hann(sh), hx = hann(sw);
  const ar = new Float64Array(N * N), ai = new Float64Array(N * N), br = new Float64Array(N * N), bi = new Float64Array(N * N);
  const ma = median(a), mb = median(b);
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) { const wv = hy[y] * hx[x]; ar[y * N + x] = (a[y * sw + x] - ma) * wv; br[y * N + x] = (b[y * sw + x] - mb) * wv; }
  fft2(ar, ai, N, false); fft2(br, bi, N, false);
  for (let k = 0; k < N * N; k++) { const r = br[k] * ar[k] + bi[k] * ai[k], i = bi[k] * ar[k] - br[k] * ai[k], m = Math.hypot(r, i) + 1e-12; ar[k] = r / m; ai[k] = i / m; }
  fft2(ar, ai, N, true);
  let best = -Infinity, by = 0, bx = 0; for (let k = 0; k < N * N; k++) if (ar[k] > best) { best = ar[k]; by = (k / N) | 0; bx = k % N; }
  const at = (y, x) => ar[((y + N) % N) * N + ((x + N) % N)];
  let sw0 = 0, sx = 0, sy = 0; // OpenCV-style weighted centroid around the peak
  for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const v = Math.max(0, at(by + j, bx + i)); sw0 += v; sx += v * i; sy += v * j; }
  let dx = bx + (sw0 ? sx / sw0 : 0), dy = by + (sw0 ? sy / sw0 : 0);
  if (dx > N / 2) dx -= N; if (dy > N / 2) dy -= N;
  return [dx, dy];
}
function warpShift(img, dx, dy) {
  const s = mat32(img.data, img.h, img.w, 3), d = new cv.Mat(), M = cv.matFromArray(2, 3, cv.CV_64FC1, [1, 0, -dx, 0, 1, -dy]);
  cv.warpAffine(s, d, M, new cv.Size(img.w, img.h), cv.INTER_LINEAR, cv.BORDER_REFLECT); s.delete(); M.delete();
  return { h: img.h, w: img.w, data: take32(d) };
}

/* ---------------- pipeline ---------------- */
function estimateSnr(img) { const L = lumOf(img), med = median(L), sig = 1.4826 * (madOf(L, med) + 1e-6); return Math.max(0, (percentile(L, 99) - med) / sig); }
function beforePreview(a) {
  const raw = a.isBayer ? debayer(a.mono, a.h, a.w, a.bayer) : a.rgb;
  return a.wasSrgb ? mapImg(raw, linearToSrgb) : autoStretch(raw, 0.16, 2.5);
}
async function processAll(msg) {
  const o = msg.options, masters = msg.masters || {}, files = msg.files, t0 = performance.now();
  const P = (s, f) => progress(s, f);
  P('Reading ' + files[0].name, 0.02);
  const first = maybeDownscale(await loadAstroImage(files[0].name, files[0].buf, o.camera), o.maxDim);
  const before = beforePreview(first);
  let cal, calRep;
  if (files.length > 1) {
    const frames = []; let refGray = null, refHW = null, shifts = [];
    for (let k = 0; k < files.length; k++) {
      P(`Calibrating frame ${k + 1} of ${files.length}`, 0.04 + 0.3 * k / files.length);
      const a = k === 0 ? first : maybeDownscale(await loadAstroImage(files[k].name, files[k].buf, o.camera), o.maxDim);
      let [c, rep] = calibrateImage(a, masters);
      if (k === 0) { calRep = rep; refHW = [c.h, c.w]; }
      else if (c.h !== refHW[0] || c.w !== refHW[1]) c = { h: refHW[0], w: refHW[1], data: resize(c.data, c.h, c.w, 3, refHW[1], refHW[0], cv.INTER_AREA) };
      const g = grayMean(c);
      if (!refGray) { refGray = g; frames.push(c); shifts.push([0, 0]); }
      else { const [dx, dy] = phaseCorrelate(refGray, g, c.h, c.w);
        if (Math.abs(dx) < 80 && Math.abs(dy) < 80) { frames.push(warpShift(c, dx, dy)); shifts.push([dx, dy]); } else { frames.push(c); shifts.push(null); } }
    }
    P('Sigma-clip stacking ' + frames.length + ' frames', 0.36);
    const [H, W] = refHW, n = H * W * 3, N = frames.length, out = new Float32Array(n), col = new Float32Array(N), dev = new Float32Array(N);
    let rejected = 0;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < N; k++) col[k] = frames[k].data[i];
      const sorted = Array.from(col).sort((p, q) => p - q), med = N % 2 ? sorted[(N - 1) >> 1] : (sorted[N / 2 - 1] + sorted[N / 2]) / 2;
      for (let k = 0; k < N; k++) dev[k] = Math.abs(col[k] - med);
      const ds = Array.from(dev).sort((p, q) => p - q), mad = (N % 2 ? ds[(N - 1) >> 1] : (ds[N / 2 - 1] + ds[N / 2]) / 2) + 1e-6, lim = 2.5 * 1.4826 * mad;
      let s = 0, m = 0; for (let k = 0; k < N; k++) if (dev[k] <= lim) { s += col[k]; m++; } else rejected++;
      const v = s / Math.max(m, 1); out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    cal = { h: H, w: W, data: out }; calRep.stack = { frames: N, shifts, rejectedPct: 100 * rejected / (n * N) };
  } else {
    P('Calibrating sensor', 0.08);
    [cal, calRep] = calibrateImage(first, masters);
  }
  let bgClean, bgModel, bgRep;
  if (o.removeBg) { P('Modelling sky glow', 0.42); [bgClean, bgModel, bgRep] = removeBackground(cal, 24, 3, first.wasSrgb ? 0.02 : 0.015, 0.95); }
  else { bgClean = cal; bgModel = { h: cal.h, w: cal.w, data: new Float32Array(cal.data.length) }; bgRep = { gradient: 0, pedestal: [0, 0, 0] }; }
  P('Balancing colour and stretching', 0.5);
  const balanced = autoColorBalance(bgClean);
  let work = first.wasSrgb ? mapImg(balanced, linearToSrgb) : (o.stretch ? autoStretch(balanced, 0.16, 3.5) : balanced);
  const snrBefore = estimateSnr(before);
  let trailMask = new Uint8Array(work.h * work.w), nTrails = 0;
  if (o.removeTrails) { P('Detecting trails (TrailSegNet)', 0.55); [work, trailMask, nTrails] = await detectAndRemoveTrails(work, 0.5, 45); }
  const pre = work;
  let after = work;
  let eff = o.denoise;
  if (eff > 0) {
    if (files.length === 1 && first.profile === 'phone_photo') eff = Math.min(1, eff * 1.05);
    after = await tiledDenoise(work, 512, 64, eff, true, f => P('Denoising (AstroN2NNet)', 0.6 + 0.37 * f));
  }
  P('Preparing views', 0.98);
  const snrAfter = estimateSnr(after);
  const resid = new Float32Array(after.data.length); for (let i = 0; i < resid.length; i++) resid[i] = Math.min(1, Math.abs(pre.data[i] - after.data[i]) * 6);
  let bmn = Infinity, bmx = -Infinity; for (const v of bgModel.data) { if (v < bmn) bmn = v; if (v > bmx) bmx = v; }
  const bgVis = new Float32Array(bgModel.data.length); for (let i = 0; i < bgVis.length; i++) bgVis[i] = bmx > bmn ? (bgModel.data[i] - bmn) / (bmx - bmn) : bgModel.data[i];
  const hdr = first.header || {};
  const report = { cal: calRep, bg: bgRep, trails: nTrails, snrBefore, snrAfter, profile: first.profile, frames: files.length,
    object: hdr.OBJECT || null, ra: hdr.RA ?? hdr.OBJCTRA ?? null, dec: hdr.DEC ?? hdr.OBJCTDEC ?? null, size: [after.w, after.h],
    downscaledFrom: first.downscaledFrom || null, seconds: (performance.now() - t0) / 1000, bayer: first.isBayer ? first.bayer : null };
  const sizes = { before: [before.w, before.h], after: [after.w, after.h] };
  const bufs = [before.data, after.data, resid, bgVis, trailMask];
  post('result', { report, sizes, before: before.data, after: after.data, resid, bg: bgVis, trail: trailMask }, bufs.map(b => b.buffer));
}

/* expose internals for testing */
self.AstroEngine = { percentile, median, autoStretch, autoColorBalance, removeBackground, calibrateImage, loadAstroImage, tiledDenoise, detectAndRemoveTrails, phaseCorrelate, warpShift, parseFITS };

self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'boot') await boot();
    else if (m.type === 'process') await processAll(m);
  } catch (err) { post('error', { message: (err && err.message) || String(err), stack: err && err.stack }); }
};
