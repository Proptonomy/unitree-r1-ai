// Where does a voice come from? Four microphones hear the same sound a few hundredths of a millisecond apart. Nobody tells me where the microphones sit, so I learn it:
// whenever somebody talks and I see exactly one face, that direction belongs to those time differences. After a handful of such moments I know the rest of the circle too.
// Only time differences are kept, never sound.
const FS = 16000, N = 2048, PAIRS = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], RAD = Math.PI / 180, MAX = 6, UP = 8;
function fft(re, im) { const n = re.length; for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let l = 2; l <= n; l <<= 1) { const w = -2 * Math.PI / l, h = l >> 1; for (let k = 0; k < h; k++) { const c = Math.cos(w * k), s = Math.sin(w * k); for (let i = k; i < n; i += l) { const j = i + h, x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c; re[j] = re[i] - x; im[j] = im[i] - y; re[i] += x; im[i] += y; } } } }
const WIN = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)), LO = Math.round(400 * N / FS), HI = Math.round(5000 * N / FS);
// who should I look at? where: what my ears say ({ left, sure } or null), seen: people in view ({ left, face }), known: people I remember ({ left, metres }). Degrees to turn, or 0
// Measured on 31.12.2026 over 33 voices: from 8 up the direction was right within 15 degrees, below 6 often wrong by 90 and more (my own echo once turned me away from the chair I was backing into)
const SURE = 8;
export function lookAt(where, seen, known = []) {
  const faces = seen.filter((p) => p.face), off = (a, b) => Math.abs(((a - b + 540) % 360) - 180); let to = null;
  if (where && where.sure >= 3) { const near = [...seen, ...known].filter((p) => off(p.left, where.left) < 35).sort((a, b) => off(a.left, where.left) - off(b.left, where.left))[0]; to = near ? near.left : where.sure >= SURE ? where.left : null; }
  else if (faces.length === 1 && seen.length === 1) to = faces[0].left; // the only one here
  return to === null || Math.abs(to) < 20 ? 0 : Math.round(to);
}
export class Ears {
  constructor() { this.buf = [0, 1, 2, 3].map(() => new Float64Array(N)); this.n = 0; this.quiet = 1e9; this.still = 0; this.old = false; this.clear(); this.samples = []; this.fit = null; }
  clear() { this.cs = PAIRS.map(() => [new Float64Array(HI), new Float64Array(HI)]); this.loud = 0; }
  // chunk: Buffer of 16-bit sound, `ch` channels, the first four are the microphones. Nothing while I speak myself (deaf)
  hear(chunk, ch = 6, deaf = false) {
    const frames = Math.floor(chunk.length / 2 / ch); if (deaf) { this.n = 0; return; }
    for (let i = 0; i < frames; i++) { for (let c = 0; c < 4; c++) this.buf[c][this.n] = chunk.readInt16LE((i * ch + c) * 2); if (++this.n === N) { this.n = 0; this.block(); } }
  }
  block() {
    const F = this.buf.map((b) => { const re = new Float64Array(N), im = new Float64Array(N); let m = 0; for (const v of b) m += v; m /= N; for (let i = 0; i < N; i++) re[i] = (b[i] - m) * WIN[i]; fft(re, im); return [re, im]; });
    let e = 0; for (let k = LO; k < HI; k++) e += F[0][0][k] ** 2 + F[0][1][k] ** 2; this.quiet = Math.min(this.quiet * 1.02, e); if (e < this.quiet * 6) { if (++this.still > 14) this.old = true; return; } if (this.old) this.clear(); this.old = false; this.still = 0; this.loud++; // only what stands out from the room
    PAIRS.forEach(([p, q], n) => { const [ar, ai] = F[p], [br, bi] = F[q], [r, i] = this.cs[n]; for (let k = LO; k < HI; k++) { const x = br[k] * ar[k] + bi[k] * ai[k], y = bi[k] * ar[k] - br[k] * ai[k], m = Math.hypot(x, y) + 1e-9; r[k] += x / m; i[k] += y / m; } });
  }
  // the time differences of what I heard since the last call, in samples, and how sure: [{ lag, sure } x 6] or null when it was too little
  take() {
    const loud = this.loud, cs = this.cs; this.clear(); if (loud < 3) return null;
    return cs.map(([r, i]) => { let best = -1e9, at = 0, sum = 0, n = 0; for (let u = -MAX * UP; u <= MAX * UP; u++) { const l = u / UP; let v = 0; for (let k = LO; k < HI; k++) { const w = 2 * Math.PI * k * l / N; v += r[k] * Math.cos(w) - i[k] * Math.sin(w); } sum += Math.abs(v); n++; if (v > best) { best = v; at = l; } } return { lag: at, sure: Math.round(best / ((HI - LO) * loud) * 100) / 100 }; });
  }
  // I saw one face, `left` degrees, while I heard this
  learn(lags, left) { if (!lags) return; this.samples.push({ l: lags.map((x) => x.lag), left }); if (this.samples.length > 200) this.samples.shift(); this.solve(); }
  // every pair is a stick on my head: lag = c + a cos(left) + b sin(left). Needs directions that are really different
  solve() {
    const S = this.samples; if (S.length < 8 || Math.max(...S.map((s) => s.left)) - Math.min(...S.map((s) => s.left)) < 50) return;
    const f = PAIRS.map((_, p) => { let keep = S, r = null; for (let round = 0; round < 3; round++) { const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], B = [0, 0, 0]; for (const s of keep) { const v = [1, Math.cos(s.left * RAD), Math.sin(s.left * RAD)]; for (let i = 0; i < 3; i++) { B[i] += v[i] * s.l[p]; for (let j = 0; j < 3; j++) A[i][j] += v[i] * v[j]; } } A[0][0] += 2; A[1][1] += 0.05; A[2][2] += 0.05; r = solve3(A, B); const e = S.map((s) => Math.abs(s.l[p] - r[0] - r[1] * Math.cos(s.left * RAD) - r[2] * Math.sin(s.left * RAD))), mid = [...e].sort((x, y) => x - y)[e.length >> 1]; keep = S.filter((_, i) => e[i] < Math.max(0.15, 2.5 * mid)); r.err = Math.max(0.08, mid); } return r; });
    this.fit = f; const e = S.map((s) => { const d = this.where(s.l.map((lag) => ({ lag, sure: 1 }))); return d ? Math.abs(((d.left - s.left + 540) % 360) - 180) : 180; }).sort((x, y) => x - y); this.error = Math.round(e[e.length >> 1]);
  }
  where(lags) { if (!this.fit || !lags) return null; let best = null, second = null; const at = (d) => lags.reduce((t, x, p) => t + Math.min(9, ((x.lag - this.fit[p][0] - this.fit[p][1] * Math.cos(d * RAD) - this.fit[p][2] * Math.sin(d * RAD)) / this.fit[p].err) ** 2), 0); for (let d = -180; d < 180; d += 5) { const c = at(d); if (!best || c < best.c) best = { left: d, c }; } for (let d = -180; d < 180; d += 5) if (Math.abs(((d - best.left + 540) % 360) - 180) > 50) { const c = at(d); if (!second || c < second.c) second = { left: d, c }; } return { left: best.left, sure: Math.round((second.c - best.c) * 10) / 10 }; }
}
function solve3(A, B) { const M = A.map((r, i) => [...r, B[i]]); for (let i = 0; i < 3; i++) { let p = i; for (let j = i + 1; j < 3; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j; [M[i], M[p]] = [M[p], M[i]]; for (let j = 0; j < 3; j++) if (j !== i) { const k = M[j][i] / M[i][i]; for (let c = i; c < 4; c++) M[j][c] -= k * M[i][c]; } } return [0, 1, 2].map((i) => M[i][3] / M[i][i]); }
