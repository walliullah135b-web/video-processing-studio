import React from 'react'

const SEG = {
  pending: 'idle', planned: 'idle',
  blurring: 'live', exporting: 'live',
  blurred: 'half', exported: 'half',
  verified: 'done', failed: 'bad',
}

const mmss = (s) => {
  if (s == null || !isFinite(s)) return ''
  s = Math.max(0, Math.round(s))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

/** The ten parts as one timeline strip, with splice ticks between them. */
export function Strip({ clips, scanning = false, live = null }) {
  const parts = clips || Array.from({ length: 10 }, (_, i) => ({ index: i + 1, status: i === live ? 'blurring' : 'pending' }))
  return (
    <div className={`strip ${scanning ? 'scanning' : ''}`} role="img" aria-label="Ten parts of the video">
      <div className="strip-track">
        {parts.map((c) => <span key={c.index} className={`seg seg-${SEG[c.status] || 'idle'}`} />)}
      </div>
      <div className="strip-labels mono">
        {parts.map((c) => (
          <span key={c.index}>{String(c.index).padStart(2, '0')}{c.start != null && <em>{mmss(c.start)}</em>}</span>
        ))}
      </div>
    </div>
  )
}

// fixed pseudo-random bar heights, so the drawing is the same on every visit
const bars = (n, seed, sparse) => Array.from({ length: n }, (_, i) => {
  const x = Math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
  const r = x - Math.floor(x)
  const speech = 0.35 + 0.65 * Math.abs(Math.sin(i / 3.1 + seed))
  if (sparse) return (Math.sin(i / 5.3) > -0.2 ? speech * (0.4 + 0.6 * r) : 0.04)
  return Math.min(1, 0.45 + 0.35 * r + 0.2 * speech)
})
const BEFORE = bars(72, 1, false)
const AFTER = bars(72, 1, true)

function Wave({ data, label, accent }) {
  return (
    <div className="wave">
      <span className="wave-label mono">{label}</span>
      <svg viewBox={`0 0 ${data.length * 4} 32`} preserveAspectRatio="none" aria-hidden="true">
        {data.map((h, i) => <rect key={i} x={i * 4} y={16 - h * 15} width="2" height={Math.max(1, h * 30)} rx="1" className={accent ? 'wave-accent' : ''} />)}
      </svg>
    </div>
  )
}

function Person({ x, blurred }) {
  return (
    <g transform={`translate(${x} 0)`} filter={blurred ? 'url(#soft)' : undefined}>
      <circle cx="0" cy="92" r="26" />
      <path d="M-62 236 C-62 168 -36 134 0 134 C36 134 62 168 62 236 Z" />
    </g>
  )
}

/** Home visual: one frame of a two-person interview, its part on the strip, and the soundtrack before and after. */
export function HeroPreview() {
  return (
    <div className="preview" aria-hidden="true">
      <div className="viewer">
        <svg viewBox="0 0 400 225" className="viewer-art">
          <defs>
            <filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="9" /></filter>
            <linearGradient id="room" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#202022" /><stop offset="1" stopColor="#161617" /></linearGradient>
          </defs>
          <rect width="400" height="225" fill="url(#room)" />
          <rect x="0" y="176" width="400" height="49" fill="#121213" />
          <g className="person-plain"><Person x={118} /></g>
          <g className="person-soft"><Person x={282} blurred /></g>
          <rect x="212" y="52" width="140" height="173" rx="6" className="track-box" />
        </svg>
        <span className="viewer-tc mono">Part 03 · 0:41</span>
        <span className="viewer-tag mono">Blurred</span>
      </div>
      <Strip live={2} />
      <div className="waves">
        <Wave data={BEFORE} label="Before" />
        <Wave data={AFTER} label="After" accent />
      </div>
    </div>
  )
}
