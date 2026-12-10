// People detection + segmentation (YOLO11n-seg), tracking, shot cuts and woman/man voting (CLIP).
// Same method as the validated desktop version (see README "How detection works").

export const DETECT_CONF = 0.25
export const WOMAN_THRESHOLD = 0.28
const IMG = 640
const NMS_IOU = 0.7

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3])
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return u > 0 ? inter / u : 0
}

// ---------------------------------------------------------------------------------------------
export class Yolo {
  constructor(session, ort) {
    this.s = session; this.ort = ort
    this.canvas = new OffscreenCanvas(IMG, IMG)
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true })
    this.input = new Float32Array(3 * IMG * IMG)
  }

  /** src: canvas/bitmap of size w x h. Returns [{box:[x1,y1,x2,y2] normalized, score, mask}] */
  async detect(src, w, h) {
    const r = Math.min(IMG / w, IMG / h)
    const nw = Math.round(w * r), nh = Math.round(h * r)
    const left = Math.round((IMG - nw) / 2 - 0.1), top = Math.round((IMG - nh) / 2 - 0.1)
    const ctx = this.ctx
    ctx.fillStyle = 'rgb(114,114,114)'
    ctx.fillRect(0, 0, IMG, IMG)
    ctx.drawImage(src, 0, 0, w, h, left, top, nw, nh)
    const px = ctx.getImageData(0, 0, IMG, IMG).data
    const inp = this.input, P = IMG * IMG
    for (let i = 0, j = 0; i < P; i++, j += 4) {
      inp[i] = px[j] / 255; inp[P + i] = px[j + 1] / 255; inp[2 * P + i] = px[j + 2] / 255
    }
    const out = await this.s.run({ images: new this.ort.Tensor('float32', inp, [1, 3, IMG, IMG]) })
    const names = this.s.outputNames
    const o0 = out[names[0]], o1 = out[names[1]]
    const pred = o0.data, N = o0.dims[2], C = o0.dims[1]
    const protos = o1.data, MH = o1.dims[2], MW = o1.dims[3]
    const nmask = C - 84
    let cands = []
    for (let i = 0; i < N; i++) {
      const sc = pred[4 * N + i]                          // class 0 = person
      if (sc < DETECT_CONF) continue
      const cx = pred[i], cy = pred[N + i], bw = pred[2 * N + i], bh = pred[3 * N + i]
      cands.push({ i, score: sc, b: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] })
    }
    cands.sort((a, b) => b.score - a.score)
    const keep = []
    for (const c of cands) {
      if (keep.every((k) => iou(k.b, c.b) < NMS_IOU)) keep.push(c)
      if (keep.length >= 100) break
    }
    const sx = MW / IMG, sy = MH / IMG
    const toN = (x, y) => [((x - left) / r) / w, ((y - top) / r) / h]
    const res = keep.map((k) => {
      // instance mask from prototype masks, cropped to the box
      const gx0 = Math.max(0, Math.floor(k.b[0] * sx)), gy0 = Math.max(0, Math.floor(k.b[1] * sy))
      const gx1 = Math.min(MW, Math.ceil(k.b[2] * sx)), gy1 = Math.min(MH, Math.ceil(k.b[3] * sy))
      const gw = Math.max(1, gx1 - gx0), gh = Math.max(1, gy1 - gy0)
      const coef = new Float32Array(nmask)
      for (let m = 0; m < nmask; m++) coef[m] = pred[(84 + m) * N + k.i]
      const data = new Uint8Array(gw * gh)
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const off = (gy0 + y) * MW + gx0 + x
          let v = 0
          for (let m = 0; m < nmask; m++) v += coef[m] * protos[m * MH * MW + off]
          data[y * gw + x] = v > 0 ? 1 : 0               // sigmoid(v) > 0.5
        }
      }
      const [nx0, ny0] = toN(gx0 / sx, gy0 / sy), [nx1, ny1] = toN(gx1 / sx, gy1 / sy)
      const [bx0, by0] = toN(k.b[0], k.b[1]), [bx1, by1] = toN(k.b[2], k.b[3])
      const clamp = (v) => Math.min(1, Math.max(0, v))
      return {
        score: k.score,
        box: [clamp(bx0), clamp(by0), clamp(bx1), clamp(by1)],
        mask: { rect: [nx0, ny0, nx1, ny1], w: gw, h: gh, data },
      }
    })
    o0.dispose?.(); o1.dispose?.()
    return res
  }
}

// ---------------------------------------------------------------------------------------------
/** ByteTrack-style tracker: IoU matching of high- then low-confidence detections. */
export class Tracker {
  constructor(buffer) { this.buffer = buffer; this.reset(); this.nextId = 1 }
  reset() { this.tracks = [] }
  update(dets) {
    for (const t of this.tracks) for (let i = 0; i < 4; i++) t.pred[i] = t.box[i] + t.vel[i]
    const assigned = new Array(dets.length).fill(null)
    const used = new Set()
    const pass = (idxs, minIou) => {
      const pairs = []
      for (const di of idxs) for (const t of this.tracks) {
        if (used.has(t)) continue
        const v = iou(dets[di].box, t.pred)
        if (v >= minIou) pairs.push([v, di, t])
      }
      pairs.sort((a, b) => b[0] - a[0])
      for (const [, di, t] of pairs) {
        if (assigned[di] || used.has(t)) continue
        assigned[di] = t; used.add(t)
      }
    }
    const hi = dets.map((d, i) => i).filter((i) => dets[i].score >= 0.5)
    const lo = dets.map((d, i) => i).filter((i) => dets[i].score < 0.5)
    pass(hi, 0.2)
    pass(lo, 0.4)
    const out = []
    dets.forEach((d, i) => {
      let t = assigned[i]
      if (!t) {
        t = { id: this.nextId++, box: d.box.slice(), vel: [0, 0, 0, 0], pred: d.box.slice(), lost: 0 }
        this.tracks.push(t); used.add(t)
      } else {
        for (let k = 0; k < 4; k++) t.vel[k] = 0.5 * t.vel[k] + 0.5 * (d.box[k] - t.box[k])
        t.box = d.box.slice()
      }
      t.lost = 0
      out.push({ id: t.id, det: d })
    })
    this.tracks = this.tracks.filter((t) => used.has(t) || ++t.lost <= this.buffer)
    return out
  }
}

// ---------------------------------------------------------------------------------------------
/** Detects hard shot cuts from a hue/saturation histogram (same rule as the desktop version). */
export class ShotDetector {
  constructor() {
    this.c = new OffscreenCanvas(160, 90)
    this.ctx = this.c.getContext('2d', { willReadFrequently: true })
    this.prev = null
  }
  isCut(src) {
    this.ctx.drawImage(src, 0, 0, 160, 90)
    const d = this.ctx.getImageData(0, 0, 160, 90).data
    const H = new Float64Array(24 * 16)
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b), df = mx - mn
      let h = 0
      if (df > 0) h = mx === r ? ((g - b) / df) % 6 : mx === g ? (b - r) / df + 2 : (r - g) / df + 4
      h = (h * 60 + 360) % 360
      const s = mx > 0 ? df / mx : 0
      H[Math.min(23, Math.floor(h / 15)) * 16 + Math.min(15, Math.floor(s * 16))]++
    }
    const prev = this.prev
    this.prev = H
    if (!prev) return false
    const n = H.length
    let ma = 0, mb = 0
    for (let i = 0; i < n; i++) { ma += prev[i]; mb += H[i] }
    ma /= n; mb /= n
    let num = 0, da = 0, db = 0
    for (let i = 0; i < n; i++) {
      const a = prev[i] - ma, b = H[i] - mb
      num += a * b; da += a * a; db += b * b
    }
    const corr = da && db ? num / Math.sqrt(da * db) : 1
    return corr < 0.5
  }
}

// ---------------------------------------------------------------------------------------------
export class GenderVoter {
  constructor(session, ort, classes) {
    this.s = session; this.ort = ort
    this.T = classes.embeds            // [[512] woman, [512] man]
    this.mean = classes.mean; this.std = classes.std; this.scale = classes.logit_scale
    this.c = new OffscreenCanvas(224, 224)
    this.ctx = this.c.getContext('2d', { willReadFrequently: true })
    this.ctx.imageSmoothingQuality = 'high'
    this.pending = []
    this.samples = new Map()         // trackKey -> [[frame, pWoman, weight]]
  }

  _prep(src, x, y, w, h, out, slot) {
    // resize shortest side to 224, center crop (CLIP preprocessing)
    let sx = x, sy = y, sw = w, sh = h
    if (w > h) { sx = x + (w - h) / 2; sw = h } else { sy = y + (h - w) / 2; sh = w }
    this.ctx.drawImage(src, sx, sy, sw, sh, 0, 0, 224, 224)
    const d = this.ctx.getImageData(0, 0, 224, 224).data
    const P = 224 * 224, base = slot * 3 * P
    for (let i = 0, j = 0; i < P; i++, j += 4) {
      out[base + i] = (d[j] / 255 - this.mean[0]) / this.std[0]
      out[base + P + i] = (d[j + 1] / 255 - this.mean[1]) / this.std[1]
      out[base + 2 * P + i] = (d[j + 2] / 255 - this.mean[2]) / this.std[2]
    }
  }

  /** Queues a crop of `src` (w x h px) for the track; classification runs in batches. */
  async add(key, frame, src, w, h, box, score) {
    const x1 = box[0] * w, y1 = box[1] * h, x2 = box[2] * w, y2 = box[3] * h
    const bw = x2 - x1, bh = y2 - y1
    if (bw < 12 || bh < 24) return
    const px = bw * 0.08, py = bh * 0.05
    const xa = Math.max(0, x1 - px), ya = Math.max(0, y1 - py)
    const xb = Math.min(w, x2 + px), yb = Math.min(h, y2 + py)
    const weight = Math.max(0.05, score * Math.min(1, bh / 160))
    // two views: whole person and head + shoulders (top 45%)
    const bmp = await createImageBitmap(src, Math.floor(xa), Math.floor(ya),
      Math.max(1, Math.ceil(xb - xa)), Math.max(1, Math.ceil(yb - ya)))
    this.pending.push({ key, frame, bmp, weight })
    if (this.pending.length >= 16) await this.flush()
  }

  async flush() {
    if (!this.pending.length) return
    const n = this.pending.length, P = 3 * 224 * 224
    const buf = new Float32Array(2 * n * P)
    this.pending.forEach((p, i) => {
      const w = p.bmp.width, h = p.bmp.height
      this._prep(p.bmp, 0, 0, w, h, buf, i)
      this._prep(p.bmp, 0, 0, w, Math.max(8, Math.floor(h * 0.45)), buf, n + i)
      p.bmp.close()
    })
    const out = await this.s.run({ pixel_values: new this.ort.Tensor('float32', buf, [2 * n, 3, 224, 224]) })
    const e = out[this.s.outputNames[0]].data
    const D = this.T[0].length
    const logit = (row, c) => { let s = 0; for (let k = 0; k < D; k++) s += e[row * D + k] * this.T[c][k]; return s * this.scale }
    this.pending.forEach((p, i) => {
      const lw = (logit(i, 0) + logit(n + i, 0)) / 2
      const lm = (logit(i, 1) + logit(n + i, 1)) / 2
      const pw = 1 / (1 + Math.exp(lm - lw))
      if (!this.samples.has(p.key)) this.samples.set(p.key, [])
      this.samples.get(p.key).push([p.frame, pw, p.weight])
    })
    out[this.s.outputNames[0]].dispose?.()
    this.pending = []
  }
}

/**
 * Track-level + 3 s window decisions (identical rules to the desktop version).
 * Returns { decisions, blurTracks: Map(key -> records to blur) }.
 */
export function decide(tracks, samples, fps) {
  const win = Math.max(1, Math.round(1.5 * fps))
  const decisions = {}
  const blurTracks = new Map()
  for (const [key, recs] of tracks) {
    const s = samples.get(key) || []
    let score = null
    if (s.length) {
      const ws = s.reduce((a, x) => a + x[2], 0)
      score = s.reduce((a, x) => a + x[1] * x[2], 0) / ws
    }
    const whole = score !== null && score >= WOMAN_THRESHOLD
    let part = [], k = 0, nBlur = 0
    for (const r of recs) {
      let fl = whole
      if (!fl) {
        let n = 0, sw = 0, sp = 0
        for (const [f, p, w] of s) if (Math.abs(f - r.f) <= win) { n++; sw += w; sp += p * w }
        fl = n >= 2 && sp / sw >= WOMAN_THRESHOLD
      }
      if (fl) { part.push(r); nBlur++ } else if (part.length) { blurTracks.set(`${key}.${k++}`, part); part = [] }
    }
    if (part.length) blurTracks.set(`${key}.${k}`, part)
    decisions[key] = {
      score: score === null ? null : Math.round(score * 1000) / 1000, woman: whole,
      blurred_detections: nBlur, first_frame: recs[0].f, last_frame: recs[recs.length - 1].f,
      detections: recs.length, samples: s.length,
    }
  }
  return { decisions, blurTracks }
}
