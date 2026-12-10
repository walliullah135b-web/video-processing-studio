// Demucs htdemucs (vocals stem) in the browser.
// The network core runs in ONNX Runtime; the STFT and inverse STFT around it are computed here,
// matching PyTorch exactly (tools/validate_demucs.py: 93.6 dB agreement with real Demucs).

export const SR = 44100
export const N_FFT = 4096
export const HOP = 1024
export const SEG = 343980                      // 7.8 s, the length the model was trained on
const LE = Math.ceil(SEG / HOP)                // 336 STFT frames
const PAD = (HOP / 2) * 3                      // 1536
const NB = N_FFT / 2                           // 2048 frequency bins used by the model

// ---- radix-2 complex FFT (in place), size 4096 ------------------------------------------
const LOG2 = Math.log2(N_FFT)
const rev = new Uint32Array(N_FFT)
for (let i = 0; i < N_FFT; i++) {
  let r = 0
  for (let b = 0; b < LOG2; b++) r |= ((i >> b) & 1) << (LOG2 - 1 - b)
  rev[i] = r
}
const cosT = new Float64Array(N_FFT / 2)
const sinT = new Float64Array(N_FFT / 2)
for (let i = 0; i < N_FFT / 2; i++) {
  cosT[i] = Math.cos((2 * Math.PI * i) / N_FFT)
  sinT[i] = Math.sin((2 * Math.PI * i) / N_FFT)
}
function fft(re, im, inverse) {
  for (let i = 0; i < N_FFT; i++) {
    const j = rev[i]
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t
      t = im[i]; im[i] = im[j]; im[j] = t
    }
  }
  const sgn = inverse ? 1 : -1
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1
    const step = N_FFT / size
    for (let i = 0; i < N_FFT; i += size) {
      for (let k = 0; k < half; k++) {
        const c = cosT[k * step]
        const s = sgn * sinT[k * step]
        const a = i + k
        const b = a + half
        const tr = re[b] * c - im[b] * s
        const ti = re[b] * s + im[b] * c
        re[b] = re[a] - tr; im[b] = im[a] - ti
        re[a] += tr; im[a] += ti
      }
    }
  }
}

const win = new Float64Array(N_FFT)
for (let i = 0; i < N_FFT; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT) // periodic hann

function reflectPad(x, left, right) {
  const n = x.length
  const out = new Float64Array(n + left + right)
  for (let i = 0; i < out.length; i++) {
    let j = i - left
    while (j < 0 || j >= n) j = j < 0 ? -j : 2 * (n - 1) - j
    out[i] = x[j]
  }
  return out
}

/** Demucs `_spec` for one channel: returns re/im arrays [NB * LE] (bin-major). */
function spec(chan) {
  const x = reflectPad(chan, PAD, PAD + LE * HOP - SEG)          // demucs padding
  const p = reflectPad(x, N_FFT / 2, N_FFT / 2)                 // torch.stft center=True
  const nfr = 1 + Math.floor((p.length - N_FFT) / HOP)           // LE + 4
  const re = new Float32Array(NB * LE)
  const im = new Float32Array(NB * LE)
  const fr = new Float64Array(N_FFT)
  const fi = new Float64Array(N_FFT)
  const norm = 1 / Math.sqrt(N_FFT)
  for (let t = 2; t < 2 + LE && t < nfr; t++) {
    const o = t * HOP
    for (let i = 0; i < N_FFT; i++) { fr[i] = p[o + i] * win[i]; fi[i] = 0 }
    fft(fr, fi, false)
    for (let k = 0; k < NB; k++) {
      re[k * LE + (t - 2)] = fr[k] * norm
      im[k * LE + (t - 2)] = fi[k] * norm
    }
  }
  return [re, im]
}

/** Demucs `_ispec` for one channel from model output re/im [NB * LE]. */
function ispec(re, im) {
  const frames = LE + 4
  const le = HOP * LE + 2 * PAD
  const total = N_FFT + HOP * (frames - 1)
  const out = new Float64Array(total)
  const env = new Float64Array(total)
  const fr = new Float64Array(N_FFT)
  const fi = new Float64Array(N_FFT)
  const scale = Math.sqrt(N_FFT) / N_FFT                       // normalized istft, 1/N of ifft
  for (let t = 0; t < frames; t++) {
    const tt = t - 2                                         // 2 zero frames padded each side
    fr.fill(0); fi.fill(0)
    if (tt >= 0 && tt < LE) {
      for (let k = 0; k < NB; k++) {                           // bin NB (Nyquist) padded with 0
        fr[k] = re[k * LE + tt]
        fi[k] = im[k * LE + tt]
      }
      for (let k = 1; k < NB; k++) {                           // Hermitian mirror
        fr[N_FFT - k] = fr[k]
        fi[N_FFT - k] = -fi[k]
      }
    }
    fft(fr, fi, true)
    const o = t * HOP
    for (let i = 0; i < N_FFT; i++) {
      out[o + i] += fr[i] * scale * win[i]
      env[o + i] += win[i] * win[i]
    }
  }
  const res = new Float32Array(SEG)
  const start = N_FFT / 2 + PAD
  for (let i = 0; i < SEG; i++) {
    const e = env[start + i]
    res[i] = out[start + i] / (e > 1e-11 ? e : 1)
  }
  void le
  return res
}

export class Demucs {
  constructor(session, ort) {
    this.s = session
    this.ort = ort
  }

  /** Separates one 7.8 s stereo segment. Returns [left, right] vocals (speech). */
  async segment(left, right) {
    const ort = this.ort
    const mix = new Float32Array(2 * SEG)
    mix.set(left, 0)
    mix.set(right, SEG)
    const mag = new Float32Array(4 * NB * LE)
    const [r0, i0] = spec(left)
    const [r1, i1] = spec(right)
    mag.set(r0, 0); mag.set(i0, NB * LE); mag.set(r1, 2 * NB * LE); mag.set(i1, 3 * NB * LE)
    const out = await this.s.run({
      mix: new ort.Tensor('float32', mix, [1, 2, SEG]),
      mag: new ort.Tensor('float32', mag, [1, 4, NB, LE]),
    })
    const sp = out.spec.data          // [1, 4, NB, LE]
    const wv = out.wave.data          // [1, 2, SEG]
    const plane = NB * LE
    const res = []
    for (let c = 0; c < 2; c++) {
      const y = ispec(sp.subarray(2 * c * plane, (2 * c + 1) * plane), sp.subarray((2 * c + 1) * plane, (2 * c + 2) * plane))
      for (let i = 0; i < SEG; i++) y[i] += wv[c * SEG + i]
      res.push(y)
    }
    out.spec.dispose?.(); out.wave.dispose?.()
    return res
  }
}

/**
 * Streams a whole soundtrack through Demucs with 25% overlapping segments and triangular
 * cross-fade weights (the same scheme as demucs.apply_model).
 * read(start, n) -> Promise<[Float32Array L, Float32Array R]> (zero-padded past the end)
 * emit(L, R) receives finished audio in order.
 */
export async function separateStream({ demucs, totalSamples, read, emit, onProgress, checkCancel }) {
  const stride = Math.floor(SEG * 0.75)
  const w = new Float32Array(SEG)
  const half = Math.floor(SEG / 2)
  for (let i = 0; i < SEG; i++) w[i] = i < half ? i + 1 : SEG - i
  const accL = new Float32Array(SEG), accR = new Float32Array(SEG), accW = new Float32Array(SEG)
  let pos = 0           // absolute start of the accumulator window
  let emitted = 0
  while (emitted < totalSamples) {
    checkCancel?.()
    const [l, r] = await read(pos, SEG)
    const [vl, vr] = await demucs.segment(l, r)
    for (let i = 0; i < SEG; i++) {
      accL[i] += vl[i] * w[i]; accR[i] += vr[i] * w[i]; accW[i] += w[i]
    }
    // Samples before the next segment's start are final.
    const last = pos + SEG >= totalSamples
    const nFinal = Math.min(last ? SEG : stride, totalSamples - emitted)
    const outL = new Float32Array(nFinal), outR = new Float32Array(nFinal)
    for (let i = 0; i < nFinal; i++) {
      const ww = accW[i] || 1
      outL[i] = accL[i] / ww; outR[i] = accR[i] / ww
    }
    await emit(outL, outR)
    emitted += nFinal
    onProgress?.(emitted / totalSamples, emitted)
    if (last) break
    accL.copyWithin(0, stride); accR.copyWithin(0, stride); accW.copyWithin(0, stride)
    accL.fill(0, SEG - stride); accR.fill(0, SEG - stride); accW.fill(0, SEG - stride)
    pos += stride
  }
}
export { spec as _spec, ispec as _ispec }
