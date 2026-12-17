/** Pure maths for brain layouts: activation profiles, PCA by power iteration, disc mapping. */

/** Evenly spaced subset (first and last kept, order preserved) of at most `max` positions. */
export function samplePositions(recordedContent: number[], max = 64): number[] {
  const n = recordedContent.length;
  if (n <= max) return recordedContent.slice();
  const out: number[] = [];
  for (let i = 0; i < max; i++)
    out.push(recordedContent[Math.round((i * (n - 1)) / (max - 1))]!);
  return out;
}

/**
 * `width x P` z-scored rows of log1p(|v| / p50) for each neuron over `positions`.
 * `data` is positions x width, row-major. Non-finite values count as 0; constant rows are 0.
 */
export function profiles(
  data: Float32Array,
  width: number,
  positions: number[],
  p50: number,
): Float32Array {
  const P = positions.length;
  const scale = Number.isFinite(p50) && p50 !== 0 ? Math.abs(p50) : 1e-6;
  const out = new Float32Array(width * P);
  for (let n = 0; n < width; n++) {
    let sum = 0;
    for (let j = 0; j < P; j++) {
      const raw = data[positions[j]! * width + n]!;
      const v = Math.fround(
        Number.isFinite(raw) ? Math.log1p(Math.abs(raw) / scale) : 0,
      );
      out[n * P + j] = v;
      sum += v;
    }
    const mean = sum / P;
    let ss = 0;
    for (let j = 0; j < P; j++) ss += (out[n * P + j]! - mean) ** 2;
    const sd = Math.sqrt(ss / P);
    if (!(sd > 1e-9)) {
      out.fill(0, n * P, (n + 1) * P);
    } else {
      for (let j = 0; j < P; j++)
        out[n * P + j] = (out[n * P + j]! - mean) / sd;
    }
  }
  return out;
}

/**
 * Scores on the top two principal components, `2 x width` (component 1 then component 2).
 * Columns (positions) are centred; power iteration on the P x P covariance with a fixed start
 * vector, 50 iterations, and deflation. Signs are fixed so each loading's largest entry is positive.
 */
export function topTwoComponents(
  prof: Float32Array,
  width: number,
  P: number,
): Float32Array {
  const X = Float64Array.from(prof);
  for (let j = 0; j < P; j++) {
    let m = 0;
    for (let n = 0; n < width; n++) m += X[n * P + j]!;
    m /= Math.max(width, 1);
    for (let n = 0; n < width; n++) X[n * P + j]! -= m;
  }
  const C = new Float64Array(P * P);
  for (let n = 0; n < width; n++) {
    const o = n * P;
    for (let a = 0; a < P; a++) {
      const xa = X[o + a]!;
      if (xa === 0) continue;
      for (let b = a; b < P; b++) C[a * P + b]! += xa * X[o + b]!;
    }
  }
  for (let a = 0; a < P; a++)
    for (let b = 0; b < a; b++) C[a * P + b] = C[b * P + a]!;

  const out = new Float32Array(2 * width);
  for (let comp = 0; comp < 2; comp++) {
    let v = new Float64Array(P);
    let norm = 0;
    for (let i = 0; i < P; i++) {
      v[i] = 1 + i * 1e-3;
      norm += v[i]! ** 2;
    }
    norm = Math.sqrt(norm);
    for (let i = 0; i < P; i++) v[i]! /= norm;
    let lambda = 0;
    for (let it = 0; it < 50; it++) {
      const w = new Float64Array(P);
      for (let a = 0; a < P; a++) {
        let s = 0;
        for (let b = 0; b < P; b++) s += C[a * P + b]! * v[b]!;
        w[a] = s;
      }
      let wn = 0;
      for (let i = 0; i < P; i++) wn += w[i]! ** 2;
      wn = Math.sqrt(wn);
      lambda = wn;
      if (!(wn > 1e-12)) break;
      for (let i = 0; i < P; i++) w[i]! /= wn;
      v = w;
    }
    let big = 0;
    for (let i = 0; i < P; i++)
      if (Math.abs(v[i]!) > Math.abs(v[big]!)) big = i;
    if (v[big]! < 0) for (let i = 0; i < P; i++) v[i]! *= -1;
    for (let n = 0; n < width; n++) {
      let s = 0;
      for (let j = 0; j < P; j++) s += X[n * P + j]! * v[j]!;
      out[comp * width + n] = s;
    }
    for (let a = 0; a < P; a++)
      for (let b = 0; b < P; b++) C[a * P + b]! -= lambda * v[a]! * v[b]!;
  }
  return out;
}

/** Average ranks (ties share their mean rank) mapped to [-1, 1]. */
function rankUniform(vals: Float64Array | Float32Array): Float64Array {
  const n = vals.length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => vals[a]! - vals[b]! || a - b);
  const out = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && vals[idx[j + 1]!] === vals[idx[i]!]) j++;
    const r = (i + j) / 2;
    for (let k = i; k <= j; k++)
      out[idx[k]!] = n > 1 ? (2 * r) / (n - 1) - 1 : 0;
    i = j + 1;
  }
  return out;
}

/** Interleaved `[x0, y0, x1, y1, ...]` in, same layout out: ranks to uniform, then Shirley-Chiu to the disc. */
export function rankToDisc(xy: Float32Array): Float32Array {
  const n = xy.length / 2;
  const xs = new Float32Array(n);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    xs[i] = xy[2 * i]!;
    ys[i] = xy[2 * i + 1]!;
  }
  const rx = rankUniform(xs);
  const ry = rankUniform(ys);
  const out = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    const a = rx[i]!;
    const b = ry[i]!;
    if (a === 0 && b === 0) continue;
    let r: number;
    let phi: number;
    if (a * a > b * b) {
      r = a;
      phi = (Math.PI / 4) * (b / a);
    } else {
      r = b;
      phi = Math.PI / 2 - (Math.PI / 4) * (a / b);
    }
    out[2 * i] = r * Math.cos(phi);
    out[2 * i + 1] = r * Math.sin(phi);
  }
  return out;
}
