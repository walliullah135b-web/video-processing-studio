import React, { useEffect, useRef, useState } from 'react'
import { downloadZip } from 'client-zip'
import { Icon } from './icons.jsx'

// ---------- helpers ----------
const fmtTime = (s) => {
  if (s == null || !isFinite(s)) return '—'
  s = Math.max(0, Math.round(s))
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}` : `${m}:${String(sec).padStart(2, '0')}`
}
const fmtEta = (s) => {
  if (s == null) return null
  if (s < 60) return `about ${Math.max(5, Math.round(s / 5) * 5)} s left`
  if (s < 3600) return `about ${Math.round(s / 60)} min left`
  return `about ${(s / 3600).toFixed(1)} h left`
}
const fmtBytes = (n) => {
  if (!n) return ''
  const u = ['B', 'KB', 'MB', 'GB']; let i = 0
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++ }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`
}
const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(6))).map((b) => b.toString(16).padStart(2, '0')).join('')

/** What this browser can do. Every item is a hard requirement except speed-ups. */
function checkBrowser() {
  const need = []
  if (!('VideoDecoder' in window) || !('VideoEncoder' in window)) need.push('WebCodecs (video decoding/encoding)')
  if (!('OffscreenCanvas' in window)) need.push('OffscreenCanvas')
  if (!navigator.storage?.getDirectory) need.push('private file storage (OPFS)')
  if (!('caches' in window)) need.push('Cache Storage')
  if (!window.isSecureContext) need.push('a secure (https) page')
  return {
    ok: need.length === 0, missing: need,
    gpu: !!navigator.gpu,
  }
}

async function clearOldJobs(keep) {
  try {
    const root = await navigator.storage.getDirectory()
    const jobs = await root.getDirectoryHandle('jobs', { create: true })
    for await (const name of jobs.keys()) if (name !== keep) await jobs.removeEntry(name, { recursive: true })
  } catch {}
}

// ---------- app ----------
export default function App() {
  const [job, setJob] = useState(null)        // { id, worker, status, files }
  const caps = useRef(checkBrowser()).current

  useEffect(() => { if (import.meta.env.DEV) window.__vpsStart = start })   // test hook (dev server only)

  useEffect(() => {
    clearOldJobs(null)
    navigator.storage?.persist?.().catch(() => {})
  }, [])

  const start = (source) => {
    const id = newId()
    const worker = new Worker(new URL('./lib/pipeline.worker.js', import.meta.url), { type: 'module' })
    const meta = source.type === 'url' ? { type: 'url', url: source.url } : { type: 'upload', filename: source.file.name, name: source.file.name }
    const j = { id, worker, status: null, files: null }
    worker.onmessage = async (e) => {
      if (e.data?.type === 'log') { console.warn('[worker]', e.data.message); return }
      if (e.data?.type !== 'status') return
      const status = e.data.status
      if (import.meta.env.DEV) window.__vpsStatus = status   // test hook (dev server only)
      let files = null
      if (status.state === 'done') files = await loadResults(id)
      setJob((cur) => (cur && cur.id === id ? { ...cur, status, files: files || cur.files } : cur))
      if (['done', 'error', 'cancelled'].includes(status.state)) worker.terminate()
    }
    worker.onerror = (e) => {
      setJob((cur) => cur && cur.id === id ? { ...cur, status: { ...(cur.status || {}), state: 'error', stages: cur.status?.stages || [], clips: cur.status?.clips || [], error: `The processing engine crashed: ${e.message || 'unknown error'}`, error_hint: 'This usually means the device ran out of memory. Try a shorter or lower-resolution video.' } } : cur)
      worker.terminate()
    }
    const forceCpu = new URLSearchParams(window.location.search).has('cpu')   // ?cpu=1 skips the GPU
    worker.postMessage({ type: 'start', id, base: document.baseURI, forceCpu, source: { ...source, meta } })
    setJob(j)
    window.history.pushState({ job: id }, '', '#processing')
  }

  useEffect(() => {
    const onPop = () => { if (!window.location.hash) reset() }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  })

  const reset = () => {
    if (job) {
      job.worker.terminate()
      job.files?.forEach((f) => URL.revokeObjectURL(f.url))
      clearOldJobs(null)
    }
    setJob(null)
    if (window.location.hash) window.history.pushState({}, '', window.location.pathname)
  }

  return (
    <div className="shell">
      <header className="topbar">
        <a className="brand" href="./" onClick={(e) => { e.preventDefault(); if (!job || job.status?.state !== 'running' || confirm('Stop processing and go back?')) reset() }}>
          <span className="brand-mark"><Icon name="play" size={14} /></span>Video Processing Studio
        </a>
        <span className="topbar-note">Everything runs on your device · nothing is uploaded</span>
      </header>
      <main>
        {!job ? <Home caps={caps} onStart={start} />
          : !job.status ? <Centered title={<span className="spinner" />} body="Starting the processing engine…" />
          : job.status.state === 'done' && job.files ? <Results st={job.status} files={job.files} onAgain={reset} />
          : <Dashboard st={job.status} onCancel={() => job.worker.postMessage({ type: 'cancel' })} onAgain={reset} />}
      </main>
    </div>
  )
}

async function loadResults(id) {
  const root = await navigator.storage.getDirectory()
  const dir = await (await root.getDirectoryHandle('jobs')).getDirectoryHandle(id)
  const out = []
  for (let i = 1; i <= 10; i++) {
    const name = `Part_${String(i).padStart(2, '0')}.mp4`
    const file = await (await dir.getFileHandle(name)).getFile()
    out.push({ name, file, url: URL.createObjectURL(file) })
  }
  return out
}

// ---------- home ----------
function Home({ caps, onStart }) {
  const [url, setUrl] = useState('')
  const [error, setError] = useState(null)
  const [drag, setDrag] = useState(false)
  const fileRef = useRef(null)

  const submitUrl = (e) => {
    e.preventDefault()
    setError(null)
    let u
    try { u = new URL(url.trim()) } catch { setError({ message: 'Paste a full link that starts with https://' }); return }
    if (!/^https?:$/.test(u.protocol)) { setError({ message: 'Only http and https links are supported.' }); return }
    if (/(^|\.)(youtube\.com|youtu\.be|instagram\.com|tiktok\.com|facebook\.com|x\.com|twitter\.com|vimeo\.com)$/i.test(u.hostname)) {
      setError({ message: `${u.hostname} does not allow other websites to download its videos, and this site runs entirely in your browser with no server.`, hint: 'Save the video to your device first (only if you have the right to), then upload the file below.' })
      return
    }
    onStart({ type: 'url', url: u.href })
  }
  const sendFile = (file) => {
    if (!file) return
    setError(null)
    if (!/^video\//.test(file.type) && !/\.(mp4|m4v|mov|webm|mkv|avi|ts)$/i.test(file.name)) {
      setError({ message: `${file.name} is not a video file.`, hint: 'Choose an MP4, MOV, WebM or MKV video.' })
      return
    }
    onStart({ type: 'upload', file })
  }

  if (!caps.ok) {
    return (
      <section className="hero">
        <h1>Video Processing Studio</h1>
        <p className="subtitle">Split, clean, and prepare your videos automatically.</p>
        <div className="alert" role="alert"><Icon name="alert" size={16} />
          <div><strong>This browser cannot run the studio.</strong>
            <div className="alert-hint">Missing: {caps.missing.join(', ')}. Use the latest Chrome or Edge on a computer.</div></div>
        </div>
      </section>
    )
  }

  return (
    <section className="hero">
      <h1>Video Processing Studio</h1>
      <p className="subtitle">Split, clean, and prepare your videos automatically.</p>

      <form className="url-form" onSubmit={submitUrl}>
        <div className="url-field">
          <Icon name="link" size={18} />
          <input type="text" inputMode="url" placeholder="Paste a direct video link (https://…/video.mp4)" value={url} onChange={(e) => setUrl(e.target.value)} aria-label="Video URL" />
        </div>
        <button className="btn btn-primary btn-lg"><Icon name="sparkle" size={16} /> Process Video</button>
      </form>

      {error && (
        <div className="alert" role="alert">
          <Icon name="alert" size={16} />
          <div><strong>{error.message}</strong>{error.hint && <div className="alert-hint">{error.hint}</div>}</div>
        </div>
      )}

      <div className={`dropzone ${drag ? 'drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); sendFile(e.dataTransfer.files[0]) }}
        onClick={() => fileRef.current?.click()}
        role="button" tabIndex={0}>
        <input ref={fileRef} type="file" accept="video/*,.mkv,.ts" hidden onChange={(e) => sendFile(e.target.files[0])} />
        <Icon name="upload" size={18} /><span>Or <u>choose a video file</u> from this device (it never leaves your device)</span>
      </div>

      <ul className="features">
        <li><Icon name="scissors" size={16} /><span>10 consecutive parts, nothing skipped</span></li>
        <li><Icon name="eyeoff" size={16} /><span>Women detected, tracked and softly blurred</span></li>
        <li><Icon name="music" size={16} /><span>Background music removed, speech kept</span></li>
      </ul>
      <p className="legal">
        Runs on {caps.gpu && !new URLSearchParams(window.location.search).has('cpu') ? 'your GPU (WebGPU)' : 'your CPU (no WebGPU, several times slower)'}.
        The first run downloads about 280 MB of AI models once. Links only work if the site allows downloads from other websites.
        Only process videos you have the right to use.
      </p>
    </section>
  )
}

function Centered({ title, body, action }) {
  return <section className="centered"><h2>{title}</h2><p className="muted">{body}</p>{action}</section>
}

const STAGE_ICON = { pending: 'circle', running: null, done: 'check', skipped: 'skip', error: 'x', cancelled: 'x' }

function Dashboard({ st, onCancel, onAgain }) {
  const [cancelling, setCancelling] = useState(false)
  const pct = Math.round((st.overall_progress || 0) * 1000) / 10
  const current = st.stages.find((s) => s.key === st.current_stage)
  const active = st.state === 'running' || st.state === 'queued'
  const srcLabel = st.source?.type === 'url' ? st.source.url : `File: ${st.source?.filename || ''}`

  useEffect(() => {
    if (!active) return
    const warn = (e) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [active])

  return (
    <section className="dash">
      <div className="dash-head">
        <div className="min0">
          <div className="eyebrow">{st.state === 'running' ? 'Processing on this device' : st.state === 'cancelled' ? 'Cancelled' : st.state === 'done' ? 'Finishing' : 'Failed'}</div>
          <h2 className="ellipsis">{st.title || (active ? 'Preparing video' : 'Video')}</h2>
          <div className="muted ellipsis small">{srcLabel}</div>
        </div>
        {active && (
          <button className="btn btn-ghost" onClick={() => { setCancelling(true); onCancel() }} disabled={cancelling}>
            {cancelling ? <span className="spinner" /> : <Icon name="x" size={14} />} {cancelling ? 'Cancelling…' : 'Cancel processing'}
          </button>
        )}
      </div>

      <div className="card overall">
        <div className="row-between">
          <div>
            <div className="big-pct">{pct.toFixed(pct < 10 ? 1 : 0)}%</div>
            <div className="muted">{current ? current.label : st.state === 'running' ? 'Starting…' : ''}</div>
          </div>
          <div className="eta">{st.state === 'running' && (fmtEta(st.eta_seconds) || (current?.eta_seconds != null ? `${current.label}: ${fmtEta(current.eta_seconds)}` : 'Estimating time…'))}</div>
        </div>
        <div className="bar bar-lg"><div style={{ width: `${pct}%` }} /></div>
        {active && <div className="muted small" style={{ marginTop: 10 }}>Keep this tab open until processing finishes.</div>}
      </div>

      {(st.state === 'error' || st.state === 'cancelled') && (
        <div className={`alert ${st.state === 'cancelled' ? 'alert-muted' : ''}`} role="alert">
          <Icon name="alert" size={16} />
          <div className="min0">
            <strong>{st.error}</strong>
            {st.error_hint && <div className="alert-hint">{st.error_hint}</div>}
            <div className="alert-actions">
              <button className="btn btn-primary btn-sm" onClick={onAgain}>{st.error_hint && /upload/i.test(st.error_hint) ? 'Upload a file instead' : 'Process another video'}</button>
            </div>
          </div>
        </div>
      )}

      <div className="dash-grid">
        <div className="card">
          <h3>Stages</h3>
          <ol className="stages">
            {st.stages.map((s, i) => (
              <li key={s.key} className={`stage stage-${s.status}`}>
                <span className="stage-icon">{s.status === 'running' ? <span className="spinner" /> : <Icon name={STAGE_ICON[s.status] || 'circle'} size={14} />}</span>
                <div className="stage-body min0">
                  <div className="row-between">
                    <span className="stage-label">{i + 1}. {s.label}</span>
                    <span className="muted small">{s.status === 'running' ? `${Math.round(s.progress * 100)}%` : s.status === 'skipped' ? 'skipped' : s.status === 'done' ? 'done' : ''}</span>
                  </div>
                  {s.detail && <div className="stage-detail">{s.detail}</div>}
                  {s.status === 'running' && <div className="bar bar-sm"><div style={{ width: `${s.progress * 100}%` }} /></div>}
                  {s.status === 'running' && s.eta_seconds != null && <div className="muted small">{fmtEta(s.eta_seconds)}</div>}
                </div>
              </li>
            ))}
          </ol>
        </div>
        <div className="card">
          <h3>Clips</h3>
          <ul className="clip-status">
            {st.clips.map((c) => (
              <li key={c.index}>
                <span className="clip-num">{String(c.index).padStart(2, '0')}</span>
                <span className="min0 grow">
                  <span className="mono small">{c.filename}</span>
                  {c.duration != null && <span className="muted small"> · {fmtTime(c.start)}–{fmtTime(c.end)}</span>}
                </span>
                <Badge status={c.status} />
              </li>
            ))}
          </ul>
          {st.video && (
            <div className="meta small muted">
              Source: {st.video.width}×{st.video.height} · {Number(st.video.fps_float).toFixed(2)} fps · {fmtTime(st.video.duration)} · {st.video.has_audio ? 'audio' : 'no audio'}
            </div>
          )}
          {st.engine && (
            <div className="meta small muted">
              Engine: {st.engine.webgpu ? 'WebGPU available' : 'no WebGPU (CPU only)'}{st.engine.detector ? ` · detection on ${st.engine.detector === 'webgpu' ? 'GPU' : 'CPU'}` : ''}{st.engine.encoder ? ` · ${st.engine.encoder.includes('hardware') ? 'hardware' : 'software'} H.264` : ''}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

const BADGE = {
  pending: ['Pending', 'muted'], planned: ['Planned', 'muted'], blurring: ['Blurring', 'live'], blurred: ['Blurred', 'ok-soft'],
  exporting: ['Exporting', 'live'], exported: ['Exported', 'ok-soft'], verified: ['Ready', 'ok'], failed: ['Failed', 'bad'],
}
function Badge({ status }) {
  const [label, cls] = BADGE[status] || [status, 'muted']
  return <span className={`badge badge-${cls}`}>{cls === 'live' && <span className="dot" />}{label}</span>
}

// ---------- results ----------
function Results({ st, files, onAgain }) {
  const s = st.summary || {}, v = st.verification || {}
  const removed = s.audio?.removed_energy_ratio
  const [zipping, setZipping] = useState(false)
  const zip = async () => {
    setZipping(true)
    try {
      const blob = await downloadZip(files.map((f) => ({ name: f.name, input: f.file, lastModified: new Date() }))).blob()
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = `${(st.title || 'clips').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_').slice(0, 60)}_clips.zip`
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 60000)
    } finally { setZipping(false) }
  }
  return (
    <section className="results">
      <div className="dash-head">
        <div className="min0">
          <div className="eyebrow ok-text"><Icon name="check" size={12} /> All 10 clips verified</div>
          <h2 className="ellipsis">{st.title || 'Your clips'}</h2>
          <div className="muted small">
            Processed on this device in {fmtTime(st.finished_at - st.started_at)} · {st.video?.width}×{st.video?.height} · {Number(st.video?.fps_float).toFixed(2)} fps · {fmtTime(v.total_duration)} total
          </div>
        </div>
        <div className="actions">
          <button className="btn btn-primary" onClick={zip} disabled={zipping}>{zipping ? <span className="spinner" /> : <Icon name="download" size={16} />} Download All Clips (ZIP)</button>
          <button className="btn btn-ghost" onClick={onAgain}><Icon name="plus" size={16} /> Process Another Video</button>
        </div>
      </div>

      <div className="stats">
        <Stat icon="users" label="People tracked" value={s.people_tracks ?? 0} />
        <Stat icon="eyeoff" label="Women blurred" value={s.women_tracks ? `${s.women_tracks} · ${(s.blurred_frames || 0).toLocaleString()} frames` : 'None detected'} />
        <Stat icon="music" label="Music removed" value={v.music_removed ? (removed != null ? `${Math.round(removed * 100)}% of sound energy` : 'Silent soundtrack') : 'No audio track'} />
        <Stat icon="check" label="Frames present" value={`${(v.total_frames || 0).toLocaleString()} / ${(v.source_frames || 0).toLocaleString()}`} />
      </div>

      <div className="clip-grid">
        {st.clips.map((c, i) => (
          <article className="card clip-card" key={c.index}>
            <div className="video-wrap">
              <video src={files[i].url} controls preload="metadata" playsInline />
            </div>
            <div className="clip-info">
              <div className="min0">
                <div className="clip-title">Part {String(c.index).padStart(2, '0')}</div>
                <div className="muted small">{fmtTime(c.duration)} · {fmtTime(c.start)}–{fmtTime(c.end)}{c.size_bytes ? ` · ${fmtBytes(c.size_bytes)}` : ''}</div>
              </div>
              <Badge status={c.status} />
            </div>
            <a className="btn btn-ghost btn-sm btn-block" href={files[i].url} download={c.filename}>
              <Icon name="download" size={14} /> {c.filename}
            </a>
          </article>
        ))}
      </div>
      <p className="legal">Clips are stored only in this browser tab. Download them before closing it.</p>
    </section>
  )
}

function Stat({ icon, label, value }) {
  return (
    <div className="card stat">
      <Icon name={icon} size={16} />
      <div><div className="muted small">{label}</div><div className="stat-value">{value}</div></div>
    </div>
  )
}
