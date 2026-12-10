// MP4 demuxing (mp4box.js) + hardware video decoding (WebCodecs), streamed from disk.
import MP4Box from 'mp4box'

/** Parses an MP4/MOV file's index (moov) without loading the media data. */
export async function openMp4(file) {
  const mp4 = MP4Box.createFile()
  let ready = null
  let error = null
  mp4.onReady = (info) => { ready = info }
  mp4.onError = (e) => { error = e }
  let pos = 0
  const CH = 4 * 1024 * 1024
  while (!ready && !error && pos < file.size) {
    const ab = await file.slice(pos, pos + CH).arrayBuffer()
    ab.fileStart = pos
    const next = mp4.appendBuffer(ab)
    pos = typeof next === 'number' && next > pos ? next : pos + ab.byteLength
  }
  if (!ready) mp4.flush()
  if (error) throw new Error(`The MP4 file could not be read: ${error}`)
  if (!ready) throw new Error('The file is not a readable MP4/MOV video.')
  const info = ready
  const vt = info.videoTracks[0]
  if (!vt) throw new Error('The file has no video track.')
  const at = info.audioTracks[0] || null
  const trak = mp4.getTrackById(vt.id)
  const samples = trak.samples.map((s) => ({
    offset: s.offset, size: s.size, cts: s.cts, dts: s.dts, duration: s.duration,
    sync: s.is_sync, timescale: s.timescale,
  }))
  if (!samples.length) throw new Error('The video track has no frames (it may be a fragmented MP4).')
  // Edit list: players show only the frames inside it (cuts made with "copy" keep hidden
  // pre-roll frames that later frames depend on). Those are decoded but never output.
  let start = samples.reduce((m, x) => Math.min(m, x.cts), Infinity)
  let end = Infinity
  const edit = (trak.edts?.elst?.entries || []).find((e) => e.media_time >= 0)
  if (edit) {
    start = edit.media_time
    if (edit.segment_duration > 0) end = start + (edit.segment_duration * vt.timescale) / info.timescale
  }
  for (const x of samples) x.show = x.cts >= start && x.cts < end
  if (!samples.some((x) => x.show)) for (const x of samples) x.show = true
  const desc = description(trak)
  return {
    mp4, info, video: vt, audio: at, samples, description: desc, start,
    presented: samples.filter((x) => x.show).length,
    fragmented: !!info.isFragmented,
    codec: vt.codec, width: vt.track_width || vt.video?.width, height: vt.track_height || vt.video?.height,
    codedWidth: vt.video?.width, codedHeight: vt.video?.height,
    timescale: vt.timescale,
  }
}

function description(trak) {
  for (const entry of trak.mdia.minf.stbl.stsd.entries) {
    const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C
    if (box) {
      const stream = new MP4Box.DataStream(undefined, 0, MP4Box.DataStream.BIG_ENDIAN)
      box.write(stream)
      return new Uint8Array(stream.buffer, 8)
    }
  }
  return undefined
}

export function decoderConfig(meta) {
  return {
    codec: meta.codec.startsWith('vp08') ? 'vp8' : meta.codec,
    codedWidth: meta.codedWidth, codedHeight: meta.codedHeight,
    description: meta.description,
    hardwareAcceleration: 'no-preference',
  }
}

/** Reads sample bytes with a sliding 16 MB window (samples are mostly contiguous on disk). */
class SampleReader {
  constructor(file) { this.file = file; this.start = 0; this.buf = null }
  async read(s) {
    if (!this.buf || s.offset < this.start || s.offset + s.size > this.start + this.buf.byteLength) {
      const len = Math.max(16 * 1024 * 1024, s.size)
      this.start = s.offset
      this.buf = new Uint8Array(await this.file.slice(s.offset, s.offset + len).arrayBuffer())
    }
    return this.buf.subarray(s.offset - this.start, s.offset - this.start + s.size)
  }
}

/**
 * Decodes every frame of the video in presentation order and calls onFrame(frame, index).
 * onFrame may be async; the frame is closed automatically afterwards. Returns frame count.
 */
export async function decodeAll(file, meta, onFrame, { checkCancel } = {}) {
  const queue = []
  let failed = null
  let wake = null
  const decoder = new VideoDecoder({
    output: (f) => { queue.push(f); wake?.() },
    error: (e) => { failed = e; wake?.() },
  })
  decoder.configure(decoderConfig(meta))
  const reader = new SampleReader(file)
  const t0 = meta.start
  const shown = new Set(meta.samples.filter((s) => s.show).map((s) => ts(s, t0)))
  let index = 0
  const drain = async () => {
    while (queue.length) {
      const f = queue.shift()
      try { if (shown.has(f.timestamp)) await onFrame(f, index++) } finally { f.close() }
    }
  }
  for (const s of meta.samples) {
    if (failed) break
    checkCancel?.()
    const data = await reader.read(s)
    decoder.decode(new EncodedVideoChunk({
      type: s.sync ? 'key' : 'delta',
      timestamp: ts(s, t0),
      duration: Math.round((s.duration * 1e6) / s.timescale),
      data,
    }))
    while (!failed && (decoder.decodeQueueSize > 12 || queue.length > 4)) {
      if (queue.length) await drain()
      else await new Promise((r) => { wake = r; setTimeout(r, 20) })
    }
    await drain()
  }
  if (!failed) await decoder.flush().catch((e) => { failed = e })
  await drain()
  decoder.close()
  if (failed) throw new Error(`Video decoding failed: ${failed.message || failed}`)
  return index
}

const ts = (s, t0) => Math.round(((s.cts - t0) * 1e6) / s.timescale)

/** Presentation-order timing of every shown frame (µs from the first shown frame). */
export function frameTimes(meta) {
  return meta.samples.filter((s) => s.show)
    .map((s) => ({ ts: ts(s, meta.start), dur: Math.round((s.duration * 1e6) / s.timescale) }))
    .sort((a, b) => a.ts - b.ts)
}
