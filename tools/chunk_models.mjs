// Splits each model in model-src/ into <=40 MB pieces in public/models/ (GitHub rejects files
// over 100 MB and warns over 50 MB), plus manifest.json with sizes and SHA-256 for integrity.
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync, readdirSync, mkdirSync, rmSync } from 'node:fs'
const CHUNK = 40 * 1024 * 1024
const out = 'public/models'; mkdirSync(out, { recursive: true })
const manifest = {}
for (const f of readdirSync('model-src').filter((f) => f.endsWith('.onnx'))) {
  const buf = readFileSync(`model-src/${f}`)
  const name = f.replace(/\.onnx$/, '')
  for (const old of readdirSync(out).filter((x) => x.startsWith(name + '.onnx.part'))) rmSync(`${out}/${old}`)
  const parts = []
  for (let i = 0, k = 0; i < buf.length; i += CHUNK, k++) {
    const p = `${name}.onnx.part${k}`
    writeFileSync(`${out}/${p}`, buf.subarray(i, i + CHUNK)); parts.push(p)
  }
  manifest[name] = { size: buf.length, sha256: createHash('sha256').update(buf).digest('hex'), parts }
  console.log(name, buf.length, parts.length, 'parts')
}
writeFileSync(`${out}/manifest.json`, JSON.stringify(manifest, null, 2))
