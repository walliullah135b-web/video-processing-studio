// FFmpeg compiled to WebAssembly (@ffmpeg/core, single-thread build), driven directly from the
// processing worker. Input files are mounted with WORKERFS, so large videos are read lazily from
// disk instead of being copied into WebAssembly memory.
import { siteUrl } from './assets.js'

let corePromise = null

export async function getFFmpeg() {
  if (!corePromise) {
    corePromise = (async () => {
      const coreURL = siteUrl('vendor/ffmpeg/ffmpeg-core.js')
      const wasmURL = siteUrl('vendor/ffmpeg/ffmpeg-core.wasm')
      const { default: createFFmpegCore } = await import(/* @vite-ignore */ coreURL)
      const core = await createFFmpegCore({
        mainScriptUrlOrBlob: `${coreURL}#${btoa(JSON.stringify({ wasmURL, workerURL: '' }))}`,
      })
      const log = []
      core.setLogger(({ message }) => { log.push(message); if (log.length > 200) log.shift() })
      core.__log = log
      return core
    })()
  }
  return corePromise
}

/** Runs one ffmpeg command. Throws with ffmpeg's own error text if it fails. */
export async function run(args, onProgress) {
  const core = await getFFmpeg()
  core.__log.length = 0
  core.setProgress(({ progress }) => onProgress?.(progress))
  const ret = core.exec('-hide_banner', '-loglevel', 'error', ...args)
  core.reset()
  if (ret !== 0) {
    const msg = core.__log.filter(Boolean).slice(-6).join(' | ')
    throw new Error(`FFmpeg failed (${ret}): ${msg || 'unknown error'}`)
  }
}

/** Mounts browser File objects read-only at `dir` (unmounts anything there first). */
export async function mount(dir, files) {
  const core = await getFFmpeg()
  const FS = core.FS
  try { FS.unmount(dir) } catch {}
  try { FS.mkdir(dir) } catch {}
  FS.mount(FS.filesystems.WORKERFS, { files }, dir)
}

export async function unmount(dir) {
  const core = await getFFmpeg()
  try { core.FS.unmount(dir) } catch {}
}

export async function readAndDelete(path) {
  const core = await getFFmpeg()
  const data = core.FS.readFile(path)
  core.FS.unlink(path)
  return data
}

export async function exists(path) {
  const core = await getFFmpeg()
  try { core.FS.stat(path); return true } catch { return false }
}
