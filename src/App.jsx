import React, { useEffect, useRef, useState } from 'react'
import { downloadZip } from 'client-zip'
import { Icon } from './icons.jsx'
import { Strip, HeroPreview } from './Strip.jsx'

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
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>Video Processing Studio
        </a>
        <span className="topbar-note">Runs on your device · nothing is uploaded</span>
      </header>
      <main>
        {!job ? <Home caps={caps} onStart={start} />
          : !job.status ? <Starting />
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
  const onGpu = caps.gpu && !new URLSearchParams(window.location.search).has('cpu')

  const submitUrl = (e) => {
    e.preventDefault()
    setError(null)
    let u
    try { u = new URL(url.trim()) } catch { setError({ message: 'Paste a full link that starts with https://' }); return }
    if (!/^https?:$/.test(u.protocol)) { setError({ message: 'Only http and https links work' }); return }
    if (/(^|\.)(youtube\.com|youtu\.be|instagram\.com|tiktok\.com|facebook\.com|x\.com|twitter\.com|vimeo\.com)$/i.test(u.hostname)) {
      setError({ message: `${u.hostname} does not let other websites download its videos`, hint: 'Save the video to your device first, if you have the right to use it, then choose the file below.' })
      return
    }
    onStart({ type: 'url', url: u.href })
  }
  const sendFile = (file) => {
    if (!file) return
    setError(null)
    if (!/^video\//.test(file.type) && !/\.(mp4|m4v|mov|webm|mkv|avi|ts)$/i.test(file.name)) {
      setError({ message: `${file.name} is not a video file`, hint: 'Choose an MP4, MOV, WebM or MKV video.' })
      return
    }
    onStart({ type: 'upload', file })
  }

  return (
    <section className="home">
      <div className="home-copy">
        <h1 className="enter" style={{ '--i': 0 }}>Cut one video into ten clean clips</h1>
        <p className="subtitle enter" style={{ '--i': 1 }}>Women are softly blurred and background music is removed, right in your browser. Nothing is uploaded.</p>

        {!caps.ok ? (
          <div className="alert enter" role="alert" style={{ '--i': 2 }}><Icon name="alert" size={16} />
            <div><strong>This browser cannot run the studio</strong>
              <div className="alert-hint">Missing: {caps.missing.join(', ')}. Use the latest Chrome or Edge on a computer.</div></div>
          </div>
        ) : (<>
          <form className="url-form enter" style={{ '--i': 2 }} onSubmit={submitUrl}>
            <label className="url-field">
              <Icon name="link" size={16} />
              <input type="text" inputMode="url" placeholder="Direct video link" value={url} onChange={(e) => setUrl(e.target.value)} aria-label="Video URL" />
            </label>
            <button className="btn btn-primary btn-lg">Process video</button>
          </form>

          {error && (
            <div className="alert" role="alert">
              <Icon name="alert" size={16} />
              <div><strong>{error.message}</strong>{error.hint && <div className="alert-hint">{error.hint}</div>}</div>
            </div>
          )}

          <div className={`dropzone enter ${drag ? 'drag' : ''}`} style={{ '--i': 3 }}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); sendFile(e.dataTransfer.files[0]) }}
            onClick={() => fileRef.current?.click()}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileRef.current?.click() } }}
            role="button" tabIndex={0}>
            <input ref={fileRef} type="file" accept="video/*,.mkv,.ts" hidden onChange={(e) => sendFile(e.target.files[0])} />
            <Icon name="upload" size={16} /><span>Or <u>choose a file</u> from this device</span>
          </div>
        </>)}

        <p className="legal enter" style={{ '--i': 4 }}>
          Runs on {onGpu ? 'your GPU' : 'your CPU, several times slower'}. The first run downloads about 280 MB of models once.
          Links work only if the site allows downloads from other websites. Only process videos you have the right to use.
        </p>
      </div>

      <div className="home-visual enter" style={{ '--i': 2 }}>
        <HeroPreview />
        <ul className="legend">
          <li><Icon name="scissors" size={16} />10 parts, nothing skipped</li>
          <li><Icon name="eyeoff" size={16} />Women tracked and blurred</li>
          <li><Icon name="music" size={16} />Music removed, speech kept</li>
        </ul>
      </div>
    </section>
  )
}

function Starting() {
  return (
    <section className="starting enter">
      <Strip scanning />
      <p className="muted">Starting the processing engine</p>
    </section>
  )
}

const STAGE_ICON = { pending: 'circle', done: 'check', skipped: 'skip', error: 'x', cancelled: 'x' }

function Dashboard({ st, onCancel, onAgain }) {
  const [cancelling, setCancelling] = useState(false)
  const pct = Math.round((st.overall_progress || 0) * 1000) / 10
  const current = st.stages.find((s) => s.key === st.current_stage)
  const active = st.state === 'running' || st.state === 'queued'

  useEffect(() => {
    if (!active) return
    const warn = (e) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [active])

  return (
    <section className="dash">
      <div className="dash-head enter" style={{ '--i': 0 }}>
        <div className="min0">
          <div className="eyebrow">{active ? 'Processing on this device' : st.state === 'cancelled' ? 'Cancelled' : st.state === 'done' ? 'Finishing' : 'Stopped'}</div>
          <h2 className="ellipsis">{st.title || 'Preparing video'}</h2>
        </div>
        {active && (
          <button className="btn btn-ghost" onClick={() => { setCancelling(true); onCancel() }} disabled={cancelling}>
            {cancelling ? <span className="spinner" /> : <Icon name="x" size={16} />} {cancelling ? 'Cancelling' : 'Cancel'}
          </button>
        )}
      </div>

      <div className="card overall enter" style={{ '--i': 1 }}>
        <div className="row-between">
          <div className="big-pct">{pct.toFixed(pct < 10 ? 1 : 0)}%</div>
          {active && <div className="eta">{fmtEta(st.eta_seconds) || 'Estimating time'} · keep this tab open</div>}
        </div>
        <div className="bar"><div style={{ transform: `scaleX(${pct / 100})` }} /></div>
        <Strip clips={st.clips} scanning={active && !st.clips.some((c) => ['blurring', 'exporting'].includes(c.status))} />
      </div>

      {(st.state === 'error' || st.state === 'cancelled') && (
        <div className={`alert ${st.state === 'cancelled' ? 'alert-muted' : ''}`} role="alert">
          <Icon name="alert" size={16} />
          <div className="min0">
            <strong>{st.error}</strong>
            {st.error_hint && <div className="alert-hint">{st.error_hint}</div>}
            <div className="alert-actions">
              <button className="btn btn-primary btn-sm" onClick={onAgain}>{st.error_hint && /upload/i.test(st.error_hint) ? 'Choose a file instead' : 'Process another video'}</button>
            </div>
          </div>
        </div>
      )}

      <ol className="card stages enter" style={{ '--i': 2 }}>
        {st.stages.map((s) => (
          <li key={s.key} className={`stage stage-${s.status}`}>
            <span className="stage-icon">{s.status === 'running' ? <span className="spinner" /> : <Icon name={STAGE_ICON[s.status] || 'circle'} size={16} />}</span>
            <span className="stage-label">{s.label}</span>
            <span className="stage-figure mono">
              {s.status === 'running' ? `${Math.round(s.progress * 100)}%` : ['done', 'skipped'].includes(s.status) ? (s.detail || (s.status === 'skipped' ? 'Skipped' : '')) : ''}
            </span>
            {s.status === 'running' && (
              <div className="stage-live">
                {s.detail && <div className="stage-detail">{s.detail}</div>}
                <div className="bar bar-sm"><div style={{ transform: `scaleX(${s.progress})` }} /></div>
              </div>
            )}
            {s.status === 'error' && s.detail && <div className="stage-live"><div className="stage-detail">{s.detail}</div></div>}
          </li>
        ))}
      </ol>
    </section>
  )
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
      <div className="dash-head enter" style={{ '--i': 0 }}>
        <div className="min0">
          <div className="eyebrow"><Icon name="check" size={16} /> All 10 clips checked</div>
          <h2 className="ellipsis">{st.title || 'Your clips'}</h2>
          <div className="muted small mono">
            Done in {fmtTime(st.finished_at - st.started_at)} · {st.video?.width}×{st.video?.height} · {fmtTime(v.total_duration)} total
          </div>
        </div>
        <div className="actions">
          <button className="btn btn-primary" onClick={zip} disabled={zipping}>{zipping ? <span className="spinner" /> : <Icon name="download" size={16} />} {zipping ? 'Packing ZIP' : 'Download all (ZIP)'}</button>
          <button className="btn btn-ghost" onClick={onAgain}><Icon name="plus" size={16} /> Process another video</button>
        </div>
      </div>

      <div className="stats enter" style={{ '--i': 1 }}>
        <Stat label="People tracked" value={(s.people_tracks ?? 0).toLocaleString()} />
        <Stat label="Women blurred" value={(s.women_tracks ?? 0).toLocaleString()} sub={s.women_tracks ? `${(s.blurred_frames || 0).toLocaleString()} frames` : 'None found'} />
        <Stat label="Music removed" value={v.music_removed && removed != null ? `${Math.round(removed * 100)}%` : '—'} sub={v.music_removed ? (removed != null ? 'of the sound energy' : 'Silent soundtrack') : 'No audio track'} />
        <Stat label="Frames present" value={(v.total_frames || 0).toLocaleString()} sub={`of ${(v.source_frames || 0).toLocaleString()} in the source`} />
      </div>

      <div className="clip-grid">
        {st.clips.map((c, i) => <ClipCard key={c.index} c={c} file={files[i]} i={i} />)}
      </div>
      <p className="legal">Clips are kept only in this browser tab. Download them before you close it.</p>
    </section>
  )
}

function ClipCard({ c, file, i }) {
  const [ready, setReady] = useState(false)
  useEffect(() => { const t = setTimeout(() => setReady(true), 6000); return () => clearTimeout(t) }, [])
  return (
    <article className="card clip-card enter" style={{ '--i': Math.min(i, 5) + 2 }}>
      <div className={`video-wrap ${ready ? '' : 'loading'}`}>
        <video src={file.url} controls preload="metadata" playsInline onLoadedData={() => setReady(true)} onError={() => setReady(true)} />
      </div>
      <div className="clip-info">
        <span className="clip-title">Part {String(c.index).padStart(2, '0')}</span>
        <span className="muted small mono">{fmtTime(c.start)}–{fmtTime(c.end)}{c.size_bytes ? ` · ${fmtBytes(c.size_bytes)}` : ''}</span>
      </div>
      <a className="btn btn-ghost btn-sm btn-block" href={file.url} download={c.filename}>
        <Icon name="download" size={16} /> Download
      </a>
    </article>
  )
}

function Stat({ label, value, sub }) {
  return (
    <div className="card stat">
      <div className="muted small">{label}</div>
      <div className="stat-value mono">{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  )
}
