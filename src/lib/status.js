// Job status, same shape as the desktop app. Progress only moves with real work.
export const NUM_PARTS = 10
export const STAGES = [
  ['access', 'Accessing video', 1],
  ['download', 'Downloading video', 6],
  ['analyze', 'Analyzing footage', 3],
  ['split', 'Splitting into 10 parts', 1],
  ['detect', 'Detecting and tracking women', 38],
  ['blur', 'Applying feathered blur', 25],
  ['music', 'Removing background music', 20],
  ['export', 'Exporting clips', 4],
  ['verify', 'Verifying final files', 2],
]
export const partName = (i) => `Part_${String(i + 1).padStart(2, '0')}.mp4`

export function newStatus(id, source) {
  return {
    id, state: 'queued', source, title: source.name || null,
    created_at: Date.now() / 1000, started_at: null, finished_at: null,
    current_stage: null, overall_progress: 0, eta_seconds: null, error: null, error_hint: null,
    stages: STAGES.map(([key, label]) => ({ key, label, status: 'pending', progress: 0, detail: null, eta_seconds: null, started_at: null, finished_at: null })),
    clips: Array.from({ length: NUM_PARTS }, (_, i) => ({ index: i + 1, filename: partName(i), status: 'pending', start: null, end: null, duration: null, frames: null, blurred_frames: 0 })),
    video: null, summary: null, verification: null, engine: null,
  }
}

export class StatusWriter {
  constructor(data, post) { this.data = data; this.post = post; this.last = 0 }
  stage(k) { return this.data.stages.find((s) => s.key === k) }
  clip(i) { return this.data.clips[i] }
  flush(force) {
    const now = performance.now()
    if (!force && now - this.last < 250) return
    this.last = now
    const w = Object.fromEntries(STAGES.map(([k, , w]) => [k, w]))
    const total = STAGES.reduce((a, s) => a + s[2], 0)
    let done = 0
    for (const s of this.data.stages) {
      if (s.status === 'done' || s.status === 'skipped') done += w[s.key]
      else if (s.status === 'running') done += w[s.key] * s.progress
    }
    const p = done / total
    this.data.overall_progress = Math.round(p * 10000) / 10000
    const st = this.data.started_at
    this.data.eta_seconds = st && p >= 0.15 && this.data.state === 'running' ? Math.round(((Date.now() / 1000 - st) / p) * (1 - p)) : null
    this.post(structuredClone(this.data))
  }
  running() { this.data.state = 'running'; this.data.started_at = Date.now() / 1000; this.flush(true) }
  start(k, detail = null) {
    Object.assign(this.stage(k), { status: 'running', progress: 0, detail, started_at: Date.now() / 1000 })
    this.data.current_stage = k
    this.flush(true)
  }
  progress(k, frac, detail) {
    const s = this.stage(k)
    s.progress = Math.max(0, Math.min(1, frac))
    if (detail != null) s.detail = detail
    const el = Date.now() / 1000 - s.started_at
    if (s.progress > 0.01 && el > 3) s.eta_seconds = Math.round((el / s.progress) * (1 - s.progress))
    this.flush()
  }
  done(k, detail) {
    Object.assign(this.stage(k), { status: 'done', progress: 1, eta_seconds: null, finished_at: Date.now() / 1000 })
    if (detail != null) this.stage(k).detail = detail
    this.flush(true)
  }
  skip(k, detail) {
    Object.assign(this.stage(k), { status: 'skipped', progress: 1, detail, eta_seconds: null, finished_at: Date.now() / 1000 })
    this.flush(true)
  }
  fail(message, hint = null) {
    const k = this.data.current_stage
    if (k && this.stage(k).status === 'running') Object.assign(this.stage(k), { status: 'error', eta_seconds: null })
    for (const c of this.data.clips) if (!['pending', 'planned', 'verified'].includes(c.status)) c.status = 'failed'
    Object.assign(this.data, { state: 'error', error: message, error_hint: hint, finished_at: Date.now() / 1000, eta_seconds: null })
    this.flush(true)
  }
  finish() {
    Object.assign(this.data, { state: 'done', finished_at: Date.now() / 1000, current_stage: null, eta_seconds: null })
    this.flush(true)
  }
}
