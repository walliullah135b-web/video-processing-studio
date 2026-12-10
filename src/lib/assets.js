// Loading the open-source runtimes and AI models that ship with the site (GitHub Pages).
// Models are split into <=40 MB pieces; pieces are cached in the browser's Cache Storage so a
// visitor downloads them once. Every model is checked against its SHA-256 before use.

export function siteUrl(path) {
  // Resolved against the page's base URL (set by the page; works under any GitHub Pages
  // sub-path such as https://user.github.io/repo/).
  return new URL(path, self.__VPS_BASE__ || self.location.href).href
}

const CACHE = 'vps-models-v1'

export async function loadModel(name, onProgress) {
  const manifest = await (await fetch(siteUrl('models/manifest.json'), { cache: 'no-cache' })).json()
  const info = manifest[name]
  if (!info) throw new Error(`Model ${name} is missing from the site.`)
  const cache = await caches.open(CACHE)
  // drop pieces of older versions of this model
  for (const req of await cache.keys()) {
    const u = new URL(req.url)
    if (u.pathname.includes(`/models/${name}.onnx.part`) && u.searchParams.get('v') !== info.sha256.slice(0, 12)) await cache.delete(req)
  }
  const out = new Uint8Array(info.size)
  let done = 0
  let offset = 0
  for (const part of info.parts) {
    const url = siteUrl(`models/${part}?v=${info.sha256.slice(0, 12)}`)   // new model = new cache key
    let res = await cache.match(url)
    if (!res) {
      const net = await fetch(url)
      if (!net.ok) throw new Error(`Could not download ${part} (HTTP ${net.status}).`)
      const reader = net.body.getReader()
      const chunks = []
      for (;;) {
        const { value, done: end } = await reader.read()
        if (end) break
        chunks.push(value)
        done += value.length
        onProgress?.(done / info.size, info.size)
      }
      const blob = new Blob(chunks)
      await cache.put(url, new Response(blob))
      const buf = new Uint8Array(await blob.arrayBuffer())
      out.set(buf, offset)
      offset += buf.length
      continue
    }
    const buf = new Uint8Array(await res.arrayBuffer())
    out.set(buf, offset)
    offset += buf.length
    done += buf.length
    onProgress?.(done / info.size, info.size)
  }
  if (offset !== info.size) throw new Error(`Model ${name} is incomplete.`)
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out)))
    .map((b) => b.toString(16).padStart(2, '0')).join('')
  if (hash !== info.sha256) {
    await caches.delete(CACHE)
    throw new Error(`Model ${name} failed its integrity check. Reload the page to download it again.`)
  }
  return out
}

let ortPromise = null
export async function getOrt() {
  if (!ortPromise) {
    ortPromise = import('onnxruntime-web/webgpu').then((ort) => {
      // ORT's own thread pool cannot start from inside a Web Worker (it hangs, tested in
      // Chromium), and all processing runs in a worker, so the CPU path is single-threaded.
      // The GPU (WebGPU) path does not need CPU threads.
      ort.env.wasm.numThreads = typeof window === 'undefined' ? 1 : Math.min(4, navigator.hardwareConcurrency || 4)
      ort.env.logLevel = 'error'
      return ort
    })
  }
  return ortPromise
}

/** Creates an ONNX Runtime session, using the GPU (WebGPU) when it works, else CPU (WASM). */
export async function createSession(bytes, { preferGpu = true } = {}) {
  const ort = await getOrt()
  const tries = []
  if (preferGpu && self.navigator.gpu) tries.push(['webgpu'])
  tries.push(['wasm'])
  let lastErr
  for (const eps of tries) {
    try {
      const s = await ort.InferenceSession.create(bytes, { executionProviders: eps, graphOptimizationLevel: 'all' })
      s.__ep = eps[0]
      return s
    } catch (e) {
      lastErr = e
    }
  }
  throw lastErr
}
