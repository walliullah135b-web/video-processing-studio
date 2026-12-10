// Feathered blur of women, frame by frame (same rules as the desktop version):
//  - masks follow each woman smoothly between analysed frames and are held through short gaps
//  - mask = segmentation joined with an ellipse filling her box, grown by 2σ, Gaussian‑feathered
//  - the frame is blended with a heavy blur using that soft alpha (no box, no hard border)

function bisectRight(arr, x) {
  let lo = 0, hi = arr.length
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m + 1; else hi = m }
  return lo
}

// fast separable max filter (dilation) and box blur (3 passes ≈ Gaussian) on Float32 planes
function dilate(src, w, h, r, tmp) {
  if (r < 1) return src
  for (let y = 0; y < h; y++) {
    const o = y * w
    for (let x = 0; x < w; x++) {
      let m = 0
      const a = Math.max(0, x - r), b = Math.min(w - 1, x + r)
      for (let k = a; k <= b; k++) if (src[o + k] > m) { m = src[o + k]; if (m >= 1) break }
      tmp[o + x] = m
    }
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      let m = 0
      const a = Math.max(0, y - r), b = Math.min(h - 1, y + r)
      for (let k = a; k <= b; k++) if (tmp[k * w + x] > m) { m = tmp[k * w + x]; if (m >= 1) break }
      src[y * w + x] = m
    }
  }
  return src
}
function boxBlur(src, w, h, r, tmp) {
  if (r < 1) return
  const n = 2 * r + 1
  for (let y = 0; y < h; y++) {
    const o = y * w
    let acc = 0
    for (let k = -r; k <= r; k++) acc += src[o + Math.min(w - 1, Math.max(0, k))]
    for (let x = 0; x < w; x++) {
      tmp[o + x] = acc / n
      acc += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)]
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0
    for (let k = -r; k <= r; k++) acc += tmp[Math.min(h - 1, Math.max(0, k)) * w + x]
    for (let y = 0; y < h; y++) {
      src[y * w + x] = acc / n
      acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]
    }
  }
}
function gaussian(src, w, h, sigma, tmp) {
  // three box blurs approximate a Gaussian of this sigma
  const r = Math.max(1, Math.round(Math.sqrt((12 * sigma * sigma) / 3 + 1) / 2 - 0.5))
  boxBlur(src, w, h, r, tmp); boxBlur(src, w, h, r, tmp); boxBlur(src, w, h, r, tmp)
}

export class BlurRenderer {
  constructor(blurTracks, W, H, fps) {
    this.W = W; this.H = H
    this.ms = Math.min(1, 480 / Math.max(W, H))
    this.mw = Math.max(2, Math.round(W * this.ms)); this.mh = Math.max(2, Math.round(H * this.ms))
    this.hold = Math.max(2, Math.round(0.6 * fps))
    this.lead = Math.max(2, Math.round(0.4 * fps))
    this.maxGap = Math.max(3, Math.round(1.5 * fps))
    this.tracks = [...blurTracks.values()].map((recs) => ({ recs, frames: recs.map((r) => r.f) }))
    const n = this.mw * this.mh
    this.alpha = new Float32Array(n); this.one = new Float32Array(n); this.tmp = new Float32Array(n)
    this.alphaCanvas = new OffscreenCanvas(this.mw, this.mh)
    this.actx = this.alphaCanvas.getContext('2d')
    this.alphaImg = this.actx.createImageData(this.mw, this.mh)
    this.small = new OffscreenCanvas(8, 8)
    this.sctx = this.small.getContext('2d')
    this.mid = new OffscreenCanvas(8, 8)
    this.mctx = this.mid.getContext('2d')
    this.layer = new OffscreenCanvas(W, H)
    this.lctx = this.layer.getContext('2d')
    this.maskCanvas = new OffscreenCanvas(8, 8)
    this.hasFilter = 'filter' in this.mctx
  }

  _shapes(f) {
    const out = []
    for (const { recs, frames } of this.tracks) {
      const j = bisectRight(frames, f), prev = j - 1, nxt = j
      if (prev >= 0 && frames[prev] === f) out.push([recs[prev].box, recs[prev]])
      else if (prev >= 0 && nxt < frames.length && frames[nxt] - frames[prev] <= this.maxGap) {
        const a = recs[prev], b = recs[nxt], t = (f - a.f) / (b.f - a.f)
        out.push([a.box.map((v, i) => v * (1 - t) + b.box[i] * t), a])
      } else if (prev >= 0 && f - frames[prev] <= this.hold) out.push([recs[prev].box, recs[prev]])
      else if (nxt < frames.length && frames[nxt] - f <= this.lead) out.push([recs[nxt].box, recs[nxt]])
    }
    return out
  }

  /** Draws the blurred version of `ctx`'s canvas in place. Returns true if anything was blurred. */
  apply(ctx, f) {
    const shapes = this._shapes(f)
    if (!shapes.length) return false
    const { mw, mh, alpha, one, tmp } = this
    alpha.fill(0)
    let maxH = 0
    for (const [box, rec] of shapes) {
      maxH = Math.max(maxH, (box[3] - box[1]) * this.H)
      one.fill(0)
      // segmentation mask, moved/scaled from its source box to the current box
      const sb = rec.box, m = rec.mask
      const sw = Math.max(1e-6, sb[2] - sb[0]), sh = Math.max(1e-6, sb[3] - sb[1])
      const map = (nx, ny) => [((nx - sb[0]) / sw) * (box[2] - box[0]) + box[0], ((ny - sb[1]) / sh) * (box[3] - box[1]) + box[1]]
      const [rx0, ry0] = map(m.rect[0], m.rect[1]), [rx1, ry1] = map(m.rect[2], m.rect[3])
      const px0 = Math.max(0, Math.floor(rx0 * mw)), py0 = Math.max(0, Math.floor(ry0 * mh))
      const px1 = Math.min(mw, Math.ceil(rx1 * mw)), py1 = Math.min(mh, Math.ceil(ry1 * mh))
      const rw = Math.max(1e-6, rx1 - rx0), rh = Math.max(1e-6, ry1 - ry0)
      for (let y = py0; y < py1; y++) {
        const gy = Math.min(m.h - 1, Math.floor((((y + 0.5) / mh - ry0) / rh) * m.h))
        if (gy < 0) continue
        for (let x = px0; x < px1; x++) {
          const gx = Math.min(m.w - 1, Math.floor((((x + 0.5) / mw - rx0) / rw) * m.w))
          if (gx >= 0 && m.data[gy * m.w + gx]) one[y * mw + x] = 1
        }
      }
      // ellipse filling the box (covers hair / headwear the outline can miss)
      const cx = ((box[0] + box[2]) / 2) * mw, cy = ((box[1] + box[3]) / 2) * mh
      const ax = Math.max(1, (box[2] - box[0]) * mw * 0.55), ay = Math.max(1, (box[3] - box[1]) * mh * 0.56)
      for (let y = Math.max(0, Math.floor(cy - ay)); y < Math.min(mh, Math.ceil(cy + ay)); y++) {
        const dy = (y + 0.5 - cy) / ay
        const half = ax * Math.sqrt(Math.max(0, 1 - dy * dy))
        for (let x = Math.max(0, Math.floor(cx - half)); x < Math.min(mw, Math.ceil(cx + half)); x++) one[y * mw + x] = 1
      }
      const bh = (box[3] - box[1]) * mh
      const sigma = Math.max(1.5, 0.035 * bh)
      dilate(one, mw, mh, Math.round(2 * sigma), tmp)
      gaussian(one, mw, mh, sigma, tmp)
      for (let i = 0; i < alpha.length; i++) if (one[i] > alpha[i]) alpha[i] = one[i]
    }
    // region of interest
    let x0 = mw, y0 = mh, x1 = -1, y1 = -1
    for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
      if (alpha[y * mw + x] > 0.004) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y }
    }
    if (x1 < 0) return false
    x1++; y1++
    const X0 = Math.floor(x0 / this.ms), Y0 = Math.floor(y0 / this.ms)
    const X1 = Math.min(this.W, Math.ceil(x1 / this.ms)), Y1 = Math.min(this.H, Math.ceil(y1 / this.ms))
    const RW = X1 - X0, RH = Y1 - Y0
    if (RW < 2 || RH < 2) return false
    // alpha as an image (white with soft alpha)
    const ad = this.alphaImg.data
    for (let i = 0, j = 0; i < alpha.length; i++, j += 4) { ad[j] = ad[j + 1] = ad[j + 2] = 255; ad[j + 3] = Math.round(alpha[i] * 255) }
    this.actx.putImageData(this.alphaImg, 0, 0)
    // heavy blur: shrink so she is ~18 px tall, soften, scale back up smoothly
    const fct = Math.max(2, maxH / 18)
    const sw = Math.max(2, Math.round(RW / fct)), sh = Math.max(2, Math.round(RH / fct))
    const mW = Math.max(2, Math.floor(RW / 4)), mH = Math.max(2, Math.floor(RH / 4))
    if (this.small.width !== sw || this.small.height !== sh) { this.small.width = sw; this.small.height = sh }
    if (this.mid.width !== mW || this.mid.height !== mH) { this.mid.width = mW; this.mid.height = mH }
    const src = ctx.canvas
    this.sctx.imageSmoothingQuality = 'high'
    this.sctx.drawImage(src, X0, Y0, RW, RH, 0, 0, sw, sh)
    this.mctx.imageSmoothingQuality = 'high'
    this.mctx.filter = this.hasFilter ? `blur(${Math.max(1, (fct * 0.35) / 4 + 1).toFixed(2)}px)` : 'none'
    this.mctx.clearRect(0, 0, mW, mH)
    this.mctx.drawImage(this.small, 0, 0, mW, mH)
    this.mctx.filter = 'none'
    const l = this.lctx
    l.globalCompositeOperation = 'copy'
    l.imageSmoothingQuality = 'high'
    l.drawImage(this.mid, 0, 0, mW, mH, X0, Y0, RW, RH)
    l.globalCompositeOperation = 'destination-in'
    l.drawImage(this.alphaCanvas, x0, y0, x1 - x0, y1 - y0, X0, Y0, RW, RH)
    l.globalCompositeOperation = 'source-over'
    ctx.drawImage(this.layer, X0, Y0, RW, RH, X0, Y0, RW, RH)
    return true
  }
}
