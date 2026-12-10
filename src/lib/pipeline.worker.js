// The whole processing pipeline, running on the visitor's own device in a Web Worker.
// Nothing is uploaded anywhere: files live in the browser's private storage (OPFS).
import { Muxer, StreamTarget } from 'mp4-muxer'
import { createSession, getOrt, loadModel, siteUrl } from './assets.js'
import { BlurRenderer } from './blur.js'
import { Demucs, SR, separateStream } from './demucs.js'
import { decide, GenderVoter, ShotDetector, Tracker, Yolo } from './detect.js'
import * as ff from './ffmpeg.js'
import { decodeAll, decoderConfig, frameTimes, openMp4 } from './media.js'
import { NUM_PARTS, StatusWriter, newStatus, partName } from './status.js'

const ANALYSIS_FPS = 15
const ANALYSIS_LONG = 960

class JobFailed extends Error {
  constructor(msg, hint = null) { super(msg); this.hint = hint }
}
const UPLOAD_HINT = 'Save the video to your device (only if you have the right to), then use "choose a video file" instead.'

const fmtT = (s) => {
  s = Math.max(0, Math.round(s))
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}` : `${m}:${String(x).padStart(2, '0')}`
}
const fmtB = (n) => {
  const u = ['B', 'KB', 'MB', 'GB']; let i = 0
  while (n >= 1024 && i < 3) { n /= 1024; i++ }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`
}

// ---- OPFS helpers ----------------------------------------------------------------------------
async function jobDir(id, create = true) {
  const root = await navigator.storage.getDirectory()
  const jobs = await root.getDirectoryHandle('jobs', { create: true })
  return jobs.getDirectoryHandle(id, { create })
}
async function syncWriter(dir, name) {
  const fh = await dir.getFileHandle(name, { create: true })
  const h = await fh.createSyncAccessHandle()
  h.truncate(0)
  return h
}
async function getFile(dir, name) { return (await dir.getFileHandle(name)).getFile() }
async function remove(dir, name) { try { await dir.removeEntry(name) } catch {} }

class WavWriter {
  constructor(h) { this.h = h; this.n = 0; this.h.write(new Uint8Array(44), { at: 0 }) }
  write(L, R) {
    const buf = new Int16Array(L.length * 2)
    for (let i = 0; i < L.length; i++) {
      buf[2 * i] = Math.max(-32768, Math.min(32767, Math.round(L[i] * 32767)))
      buf[2 * i + 1] = Math.max(-32768, Math.min(32767, Math.round(R[i] * 32767)))
    }
    this.h.write(new Uint8Array(buf.buffer), { at: 44 + this.n * 4 })
    this.n += L.length
  }
  close() {
    const b = new DataView(new ArrayBuffer(44)), data = this.n * 4
    const s = (o, t) => { for (let i = 0; i < 4; i++) b.setUint8(o + i, t.charCodeAt(i)) }
    s(0, 'RIFF'); b.setUint32(4, 36 + data, true); s(8, 'WAVE'); s(12, 'fmt ')
    b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 2, true)
    b.setUint32(24, SR, true); b.setUint32(28, SR * 4, true); b.setUint16(32, 4, true); b.setUint16(34, 16, true)
    s(36, 'data'); b.setUint32(40, data, true)
    this.h.write(new Uint8Array(b.buffer), { at: 0 })
    this.h.flush(); this.h.close()
  }
}

// ---- drawing a decoded frame upright -----------------------------------------------------------
function drawFrame(ctx, frame, rot, W, H) {
  ctx.save()
  if (rot === 90) { ctx.translate(W, 0); ctx.rotate(Math.PI / 2) }
  else if (rot === 180) { ctx.translate(W, H); ctx.rotate(Math.PI) }
  else if (rot === 270) { ctx.translate(0, H); ctx.rotate(-Math.PI / 2) }
  const dw = rot === 90 || rot === 270 ? H : W, dh = rot === 90 || rot === 270 ? W : H
  ctx.drawImage(frame, 0, 0, dw, dh)
  ctx.restore()
}

function rotationOf(track) {
  const m = track.matrix
  if (!m) return 0
  const a = m[0] / 65536, b = m[1] / 65536
  const deg = Math.round((Math.atan2(b, a) * 180) / Math.PI)
  return ((deg % 360) + 360) % 360
}

async function pickEncoder(W, H, fps, bitrate) {
  const codecs = ['avc1.640033', 'avc1.4d0033', 'avc1.42e033', 'avc1.640028', 'avc1.42001f']
  for (const codec of codecs) {
    for (const hw of ['prefer-hardware', 'no-preference']) {
      const cfg = { codec, width: W, height: H, bitrate, framerate: fps, hardwareAcceleration: hw, avc: { format: 'avc' }, latencyMode: 'quality' }
      try { if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg } catch {}
    }
  }
  throw new JobFailed(`This browser cannot encode H.264 video at ${W}x${H}.`, 'Try the latest Chrome, Edge or Safari on a computer.')
}

// ------------------------------------------------------------------------------------------------
async function runJob(msg, post) {
  self.__VPS_BASE__ = msg.base
  const gpu = { preferGpu: !msg.forceCpu }
  const st = new StatusWriter(newStatus(msg.id, msg.source.meta), post)
  let cancelled = false
  self.onmessage = (e) => { if (e.data?.type === 'cancel') cancelled = true }
  const checkCancel = () => { if (cancelled) throw new JobFailed('Processing was cancelled.') }
  const dir = await jobDir(msg.id)
  st.running()
  st.data.engine = { webgpu: !!navigator.gpu }

  // 1-2 access + download ----------------------------------------------------------------------
  let source
  if (msg.source.type === 'url') {
    st.start('access', 'Requesting the link from this browser')
    let res
    try {
      res = await fetch(msg.source.url, { mode: 'cors', redirect: 'follow' })
    } catch {
      throw new JobFailed('This browser was not allowed to download from that link. Most sites (YouTube, Instagram, TikTok…) block downloads from other websites, and processing here happens entirely in your browser.', UPLOAD_HINT)
    }
    if (!res.ok) throw new JobFailed(`The link returned HTTP ${res.status}.`, UPLOAD_HINT)
    const type = res.headers.get('content-type') || ''
    if (/text\/html|json|xml/.test(type)) throw new JobFailed('That link is a web page, not a video file. Paste a direct link to a video file (ending in .mp4, .mov, .webm…).', UPLOAD_HINT)
    const total = Number(res.headers.get('content-length')) || 0
    const name = decodeURIComponent(new URL(res.url).pathname.split('/').pop() || 'video.mp4')
    st.data.title = name
    st.done('access', `Found ${name}${total ? ` (${fmtB(total)})` : ''}`)
    st.start('download', 'Starting download')
    const ext = (name.match(/\.[a-z0-9]{2,4}$/i) || ['.mp4'])[0].toLowerCase()
    const h = await syncWriter(dir, `source${ext}`)
    const reader = res.body.getReader()
    let got = 0
    for (;;) {
      checkCancel()
      const { value, done } = await reader.read()
      if (done) break
      h.write(value, { at: got }); got += value.length
      st.progress('download', total ? Math.min(0.99, got / total) : 0, total ? `${fmtB(got)} of ${fmtB(total)}` : `${fmtB(got)} downloaded`)
    }
    h.flush(); h.close()
    if (!got) throw new JobFailed('The download was empty.', UPLOAD_HINT)
    source = await getFile(dir, `source${ext}`)
    st.done('download', `Downloaded ${fmtB(got)}`)
  } else {
    source = msg.source.file
    st.skip('access', 'Local file, no link to access')
    st.skip('download', `File read from your device (${fmtB(source.size)}); nothing is uploaded`)
  }

  // 3 analyze ---------------------------------------------------------------------------------
  st.start('analyze', 'Reading the video index')
  let meta = null
  const isMp4 = async (f) => {
    const head = new Uint8Array(await f.slice(4, 8).arrayBuffer())
    return String.fromCharCode(...head) === 'ftyp'
  }
  if (await isMp4(source)) {
    try { meta = await openMp4(source) } catch { meta = null }
  }
  if (!meta || meta.fragmented) {
    st.progress('analyze', 0.1, 'Converting the container to MP4 with FFmpeg (no re-encode)')
    await ff.mount('/src', [source])
    try {
      await ff.run(['-i', `/src/${source.name}`, '-map', '0:v:0', '-map', '0:a:0?', '-c', 'copy', '-movflags', '+faststart', '/remux.mp4'])
    } catch (e) {
      self.__dbg?.(e.message)
      throw new JobFailed('This file could not be read as a video. It may be damaged or not a video file.', 'Try an MP4, MOV, WebM or MKV file.')
    } finally { await ff.unmount('/src') }
    const data = await ff.readAndDelete('/remux.mp4')
    const h = await syncWriter(dir, 'source.mp4'); h.write(data, { at: 0 }); h.flush(); h.close()
    source = await getFile(dir, 'source.mp4')
    meta = await openMp4(source)
  }
  let cfg = decoderConfig(meta)
  let support = await VideoDecoder.isConfigSupported(cfg).catch(() => ({ supported: false }))
  if (!support.supported) {
    st.progress('analyze', 0.2, `This browser cannot decode ${meta.codec}; converting to H.264 with FFmpeg (slow)`)
    await ff.mount('/src', [source])
    try {
      await ff.run(['-i', `/src/${source.name}`, '-map', '0:v:0', '-map', '0:a:0?', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '16', '-c:a', 'copy', '-movflags', '+faststart', '/tx.mp4'],
        (p) => st.progress('analyze', 0.2 + 0.7 * Math.max(0, Math.min(1, p)), `Converting to H.264 with FFmpeg: ${Math.round(p * 100)}%`))
    } finally { await ff.unmount('/src') }
    const data = await ff.readAndDelete('/tx.mp4')
    const h = await syncWriter(dir, 'source_h264.mp4'); h.write(data, { at: 0 }); h.flush(); h.close()
    source = await getFile(dir, 'source_h264.mp4')
    meta = await openMp4(source)
    cfg = decoderConfig(meta)
  }
  const times = frameTimes(meta)
  const N = times.length
  if (N < NUM_PARTS) throw new JobFailed(`The video has only ${N} frames; it cannot be split into ${NUM_PARTS} parts.`)
  const durUs = times[N - 1].ts + (times[N - 1].dur || times[1]?.ts - times[0].ts || 33333)
  // average frame rate over the whole file (exact even when timestamps are rounded to ms)
  // (only used for display, timing windows and the encoder hint: every frame keeps its own
  // timestamp). Snapped to the standard rate it is within 0.5% of.
  let fps = N > 1 && times[N - 1].ts > times[0].ts ? ((N - 1) * 1e6) / (times[N - 1].ts - times[0].ts) : 30
  const std = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 120]
  const near = std.find((r) => Math.abs(fps - r) / r < 0.005 && std.every((q) => Math.abs(fps - q) >= Math.abs(fps - r)))
  if (near) fps = near
  const rot = rotationOf(meta.video)
  const W = rot === 90 || rot === 270 ? meta.codedHeight : meta.codedWidth
  const H = rot === 90 || rot === 270 ? meta.codedWidth : meta.codedHeight
  const vBytes = meta.samples.reduce((a, s) => a + s.size, 0)
  st.data.video = { width: W, height: H, fps_float: fps, duration: durUs / 1e6, frames: N, codec: meta.codec, has_audio: !!meta.audio, rotation: rot, size_bytes: source.size }
  st.done('analyze', `${W}x${H} at ${fps.toFixed(3)} fps, ${N.toLocaleString()} frames, ${fmtT(durUs / 1e6)}, ${meta.audio ? 'with' : 'no'} audio (${meta.codec})`)

  // 4 split -----------------------------------------------------------------------------------
  st.start('split')
  const bounds = Array.from({ length: NUM_PARTS + 1 }, (_, i) => Math.round((i * N) / NUM_PARTS))
  const partStartUs = bounds.map((b) => (b < N ? times[b].ts : durUs))
  for (let i = 0; i < NUM_PARTS; i++) {
    Object.assign(st.clip(i), {
      start: partStartUs[i] / 1e6, end: partStartUs[i + 1] / 1e6, duration: (partStartUs[i + 1] - partStartUs[i]) / 1e6,
      frames: bounds[i + 1] - bounds[i], frame_start: bounds[i], frame_end: bounds[i + 1], status: 'planned',
    })
  }
  st.done('split', `10 consecutive parts of about ${fmtT(durUs / 1e6 / NUM_PARTS)} (${bounds[1].toLocaleString()} frames each), no gaps, no overlaps`)

  // 5 detect ----------------------------------------------------------------------------------
  st.start('detect', 'Loading AI models (downloaded once, then cached on this device)')
  const ort = await getOrt()
  const yoloBytes = await loadModel('yolo11n-seg', (p, size) => st.progress('detect', 0, `Downloading person model: ${Math.round(p * 100)}% of ${fmtB(size)} (once)`))
  const clipBytes = await loadModel('clip_vision_w8', (p, size) => st.progress('detect', 0, `Downloading classifier model: ${Math.round(p * 100)}% of ${fmtB(size)} (once)`))
  const classes = await (await fetch(siteUrl('models/clip_classes.json'))).json()
  st.progress('detect', 0, 'Starting the AI engine')
  const yolo = new Yolo(await createSession(yoloBytes, gpu), ort)
  const voter = new GenderVoter(await createSession(clipBytes, gpu), ort, classes)
  st.data.engine.detector = yolo.s.__ep
  st.data.engine.classifier = voter.s.__ep
  const stride = Math.max(1, Math.round(fps / ANALYSIS_FPS))
  const sc = Math.min(1, ANALYSIS_LONG / Math.max(W, H))
  const aw = Math.max(2, Math.round((W * sc) / 2) * 2), ah = Math.max(2, Math.round((H * sc) / 2) * 2)
  const acanvas = new OffscreenCanvas(aw, ah)
  const actx = acanvas.getContext('2d', { willReadFrequently: true })
  const tracker = new Tracker(Math.round(2 * ANALYSIS_FPS))
  const shots = new ShotDetector()
  const tracks = new Map()
  const lastSample = new Map()
  const sampleGap = Math.max(1, Math.round(fps * 0.4))
  let shot = 0, cuts = 0, analysed = 0
  const nAn = Math.ceil(N / stride)
  st.progress('detect', 0, 'Analysing the first frames')
  const t0 = performance.now()
  const decoded = await decodeAll(source, meta, async (frame, idx) => {
    if (idx % stride !== 0) return
    checkCancel()
    drawFrame(actx, frame, rot, aw, ah)
    if (shots.isCut(acanvas)) { shot++; cuts++; tracker.reset() }
    const dets = await yolo.detect(acanvas, aw, ah)
    for (const { id, det } of tracker.update(dets)) {
      const key = shot * 1000000 + id
      if (!tracks.has(key)) tracks.set(key, [])
      tracks.get(key).push({ f: idx, box: det.box, mask: det.mask })
      const last = lastSample.get(key)
      if (last === undefined || idx - last >= sampleGap) {
        lastSample.set(key, idx)
        await voter.add(key, idx, acanvas, aw, ah, det.box, det.score)
      }
    }
    analysed++
    if (analysed % 3 === 0) {
      const rate = analysed / ((performance.now() - t0) / 1000)
      st.progress('detect', Math.min(0.99, analysed / nAn), `Analysed ${analysed.toLocaleString()} of ${nAn.toLocaleString()} frames (${rate.toFixed(1)}/s), ${tracks.size} people tracked`)
    }
  }, { checkCancel })
  await voter.flush()
  if (decoded !== N) throw new JobFailed(`Decoded ${decoded} frames but the file lists ${N}.`)
  const { decisions, blurTracks } = decide(tracks, voter.samples, fps)
  const women = Object.values(decisions).filter((d) => d.blurred_detections > 0).length
  st.data.summary = { people_tracks: tracks.size, women_tracks: women, analysis_stride: stride, shot_cuts: cuts, tracks: decisions }
  await yolo.s.release?.(); await voter.s.release?.()
  st.done('detect', `${tracks.size} people tracked across ${cuts + 1} shots, ${women} classified as women (checked every ${stride} frame${stride > 1 ? 's' : ''})`)

  // 6 blur + encode the 10 video parts -----------------------------------------------------------
  st.start('blur', 'Preparing the encoder')
  const bitrate = Math.max(1.5e6, Math.min(40e6, ((vBytes * 8) / (durUs / 1e6)) * 1.15))
  const encCfg = await pickEncoder(W, H, fps, Math.round(bitrate))
  st.data.engine.encoder = `${encCfg.codec} ${encCfg.hardwareAcceleration}`
  const renderer = new BlurRenderer(blurTracks, W, H, fps)
  const canvas = new OffscreenCanvas(W, H)
  const ctx = canvas.getContext('2d')
  let part = -1, enc = null, mux = null, handle = null, encErr = null, blurredTotal = 0
  const gop = Math.max(1, Math.round(fps * 2))
  const openPart = async (p) => {
    handle = await syncWriter(dir, `video_${String(p).padStart(2, '0')}.mp4`)
    const h = handle
    mux = new Muxer({
      target: new StreamTarget({ onData: (data, position) => { h.write(data, { at: position }) } }),
      video: { codec: 'avc', width: W, height: H },
      fastStart: false, firstTimestampBehavior: 'offset',
    })
    const m = mux
    enc = new VideoEncoder({ output: (chunk, md) => m.addVideoChunk(chunk, md), error: (e) => { encErr = e } })
    enc.configure(encCfg)
    st.clip(p).status = 'blurring'
  }
  const closePart = async (p) => {
    await enc.flush(); enc.close(); mux.finalize(); handle.flush(); handle.close()
    if (encErr) throw new JobFailed(`Video encoding failed: ${encErr.message || encErr}`)
    st.clip(p).status = 'blurred'
  }
  const t1 = performance.now()
  const rendered = await decodeAll(source, meta, async (frame, idx) => {
    checkCancel()
    while (idx >= bounds[part + 1]) {
      if (enc) await closePart(part)
      part++
      await openPart(part)
    }
    drawFrame(ctx, frame, rot, W, H)
    if (renderer.apply(ctx, idx)) { st.clip(part).blurred_frames++; blurredTotal++ }
    const ts = times[idx].ts - partStartUs[part]
    const dur = idx + 1 < N ? times[idx + 1].ts - times[idx].ts : times[idx].dur
    const out = new VideoFrame(canvas, { timestamp: ts, duration: dur })
    enc.encode(out, { keyFrame: idx === bounds[part] || (idx - bounds[part]) % gop === 0 })
    out.close()
    while (enc.encodeQueueSize > 6) await new Promise((r) => setTimeout(r, 2))
    if (encErr) throw new JobFailed(`Video encoding failed: ${encErr.message || encErr}`)
    if (idx % 5 === 0) {
      const rate = (idx + 1) / ((performance.now() - t1) / 1000)
      st.progress('blur', Math.min(0.99, (idx + 1) / N), `Part ${part + 1}/10 - frame ${(idx + 1).toLocaleString()} of ${N.toLocaleString()} (${rate.toFixed(0)}/s)`)
    }
  }, { checkCancel })
  if (enc) await closePart(part)
  if (rendered !== N) throw new JobFailed(`Rendered ${rendered} frames but expected ${N}.`)
  st.data.summary.blurred_frames = blurredTotal
  st.done('blur', (women ? `Blur applied on ${blurredTotal.toLocaleString()} frames` : 'No women detected, so no blur was needed') + '; 10 video parts encoded')

  // 7 music removal ----------------------------------------------------------------------------
  const totalSamples = Math.round((durUs / 1e6) * SR)
  const partSamples = partStartUs.map((us) => Math.min(totalSamples, Math.round((us / 1e6) * SR)))
  let hasAudio = !!meta.audio
  if (hasAudio) {
    st.start('music', 'Loading the speech separation model (downloaded once, then cached)')
    const demBytes = await loadModel('htdemucs_vocals', (p, size) => st.progress('music', 0, `Downloading Demucs: ${Math.round(p * 100)}% of ${fmtB(size)} (once)`))
    const demSession = await createSession(demBytes, gpu)
    st.data.engine.demucs = demSession.__ep
    const demucs = new Demucs(demSession, ort)
    await ff.mount('/src', [source])
    // audio reader: 30 s blocks decoded by FFmpeg, sample-accurate
    const BL = 30 * SR
    let blkStart = -1, blkL = null, blkR = null
    const loadBlock = async (start) => {
      await ff.run(['-ss', (start / SR).toFixed(6), '-i', `/src/${source.name}`, '-t', (BL / SR).toFixed(6), '-map', '0:a:0', '-vn', '-ac', '2', '-ar', String(SR), '-f', 'f32le', '/blk.raw'])
      const raw = await ff.readAndDelete('/blk.raw')
      const f = new Float32Array(raw.buffer, raw.byteOffset, Math.floor(raw.byteLength / 4))
      blkL = new Float32Array(BL); blkR = new Float32Array(BL)
      const n = Math.min(BL, f.length / 2)
      for (let i = 0; i < n; i++) { blkL[i] = f[2 * i]; blkR[i] = f[2 * i + 1] }
      blkStart = start
    }
    const read = async (start, n) => {
      const L = new Float32Array(n), R = new Float32Array(n)
      for (let i = 0; i < n;) {
        const a = start + i
        if (a >= totalSamples) break
        if (blkStart < 0 || a < blkStart || a >= blkStart + BL) await loadBlock(a)
        const off = a - blkStart, m = Math.min(n - i, BL - off, totalSamples - a)
        L.set(blkL.subarray(off, off + m), i); R.set(blkR.subarray(off, off + m), i)
        i += m
      }
      return [L, R]
    }
    let p = 0
    let wav = new WavWriter(await syncWriter(dir, 'audio_00.wav'))
    let written = 0, eIn = 0, eOut = 0
    const origFor = async (start, n) => read(start, n)
    const tm = performance.now()
    await separateStream({
      demucs, totalSamples, read, checkCancel,
      emit: async (L, R) => {
        const [oL, oR] = await origFor(written, L.length)
        for (let i = 0; i < L.length; i++) { eIn += oL[i] * oL[i] + oR[i] * oR[i]; eOut += L[i] * L[i] + R[i] * R[i] }
        let off = 0
        while (off < L.length) {
          const room = partSamples[p + 1] - written
          const m = Math.min(room, L.length - off)
          if (m > 0) { wav.write(L.subarray(off, off + m), R.subarray(off, off + m)); written += m; off += m }
          if (written >= partSamples[p + 1] && p < NUM_PARTS - 1) {
            wav.close(); p++
            wav = new WavWriter(await syncWriter(dir, `audio_${String(p).padStart(2, '0')}.wav`))
          } else if (m <= 0) break
        }
      },
      onProgress: (frac, done) => {
        const speed = done / SR / ((performance.now() - tm) / 1000)
        st.progress('music', Math.min(0.99, frac), `Separated ${fmtT(done / SR)} of ${fmtT(totalSamples / SR)} (${speed.toFixed(2)}x real time)`)
      },
    })
    wav.close()
    while (p < NUM_PARTS - 1) { p++; new WavWriter(await syncWriter(dir, `audio_${String(p).padStart(2, '0')}.wav`)).close() }
    await ff.unmount('/src')
    await demSession.release?.()
    const ratio = eIn > 0 ? 1 - eOut / eIn : null
    st.data.summary.audio = { model: 'htdemucs (vocals)', device: demSession.__ep, seconds: totalSamples / SR, removed_energy_ratio: ratio }
    st.done('music', `Separated with Demucs on ${demSession.__ep === 'webgpu' ? 'the GPU (WebGPU)' : 'the CPU (WebAssembly)'}; ` +
      (ratio === null ? 'the soundtrack is silent, so there was no music to remove' : `${Math.round(ratio * 100)}% of the sound energy was music/background and was removed`))
  } else {
    st.skip('music', 'The video has no audio track')
  }

  // 8 export ----------------------------------------------------------------------------------
  st.start('export')
  for (let i = 0; i < NUM_PARTS; i++) {
    checkCancel()
    const c = st.clip(i); c.status = 'exporting'; st.flush()
    const vname = `video_${String(i).padStart(2, '0')}.mp4`, aname = `audio_${String(i).padStart(2, '0')}.wav`
    const files = [await getFile(dir, vname)]
    if (hasAudio) files.push(await getFile(dir, aname))
    await ff.mount('/p', files)
    const args = ['-i', `/p/${vname}`]
    if (hasAudio) args.push('-i', `/p/${aname}`, '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '192k')
    else args.push('-map', '0:v:0')
    args.push('-c:v', 'copy', '-movflags', '+faststart', '/out.mp4')
    await ff.run(args)
    await ff.unmount('/p')
    const data = await ff.readAndDelete('/out.mp4')
    const h = await syncWriter(dir, partName(i)); h.write(data, { at: 0 }); h.flush(); h.close()
    c.status = 'exported'
    st.progress('export', (i + 1) / NUM_PARTS, `Exported ${partName(i)}`)
  }
  st.done('export', '10 MP4 files written')

  // 9 verify ----------------------------------------------------------------------------------
  st.start('verify')
  const problems = []
  let totalFrames = 0, totalDur = 0
  for (let i = 0; i < NUM_PARTS; i++) {
    checkCancel()
    const c = st.clip(i)
    let ok = true
    try {
      const f = await getFile(dir, partName(i))
      const m = await openMp4(f)
      const n = await decodeAll(f, m, async () => {}, { checkCancel })
      const pw = m.codedWidth, ph = m.codedHeight
      if (n !== c.frames || m.presented !== c.frames) { problems.push(`${partName(i)} has ${n} frames, expected ${c.frames}`); ok = false }
      if (pw !== W || ph !== H) { problems.push(`${partName(i)} is ${pw}x${ph}, expected ${W}x${H}`); ok = false }
      if (hasAudio && !m.audio) { problems.push(`${partName(i)} has no audio`); ok = false }
      if (c.blurred_frames === 0 && [...blurTracks.values()].some((r) => r[0].f < c.frame_end && r[r.length - 1].f >= c.frame_start)) {
        problems.push(`${partName(i)} should contain blur but none was applied`); ok = false
      }
      const dur = m.info.duration / m.info.timescale
      totalFrames += n; totalDur += dur
      c.size_bytes = f.size; c.duration = dur
    } catch (e) {
      problems.push(`${partName(i)}: ${e.message}`); ok = false
    }
    c.status = ok ? 'verified' : 'failed'
    st.progress('verify', (i + 1) / NUM_PARTS, `Checked ${partName(i)}`)
  }
  if (totalFrames !== N) problems.push(`Parts hold ${totalFrames} frames; the source has ${N}`)
  st.data.verification = {
    ok: !problems.length, problems, total_frames: totalFrames, source_frames: N,
    total_duration: totalDur, source_duration: durUs / 1e6, blur_applied: women > 0, music_removed: hasAudio,
  }
  if (problems.length) throw new JobFailed('Verification failed: ' + problems.slice(0, 5).join('; '))
  st.done('verify', `All 10 clips decode, ${totalFrames.toLocaleString()} of ${N.toLocaleString()} frames present, no footage missing`)

  // clean up temporary files, keep the 10 clips
  for await (const name of dir.keys()) if (!/^Part_\d\d\.mp4$/.test(name)) await remove(dir, name)
  st.finish()
  return st
}

self.onmessage = async (e) => {
  const msg = e.data
  if (msg.type !== 'start') return
  const post = (status) => self.postMessage({ type: 'status', status })
  let st
  try {
    st = await runJob(msg, post)
  } catch (err) {
    self.__dbg?.("job failed", err?.stack || err)
    const s = new StatusWriter(newStatus(msg.id, msg.source.meta), post)
    // keep the last real status, only mark the failure
    s.data = self.__lastStatus || s.data
    // Nothing of a failed or cancelled job is kept on the device. This runs before the final
    // status is posted because the page stops this worker as soon as it receives it.
    try {
      const root = await navigator.storage.getDirectory()
      await (await root.getDirectoryHandle('jobs')).removeEntry(msg.id, { recursive: true })
    } catch {}
    const cancel = err instanceof JobFailed && err.message === 'Processing was cancelled.'
    if (cancel) {
      s.data.state = 'cancelled'; s.data.error = err.message
      for (const x of s.data.stages) if (x.status === 'running') x.status = 'cancelled'
      s.flush(true)
    } else {
      s.fail(err instanceof JobFailed ? err.message : `Processing failed: ${err?.message || err}`, err?.hint || null)
    }
  }
}

// diagnostics for the page (shown in the browser console)
const dbg = (...a) => _post({ type: 'log', message: a.map(String).join(' ') })
self.addEventListener('unhandledrejection', (e) => dbg('unhandled', e.reason?.stack || e.reason))
self.addEventListener('error', (e) => dbg('error', e.message))
self.__dbg = dbg

// remember the latest status so an error keeps everything already shown
const _post = self.postMessage.bind(self)
self.postMessage = (m) => { if (m?.type === 'status') self.__lastStatus = m.status; _post(m) }
