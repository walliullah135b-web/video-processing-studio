import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { mkdirSync, createWriteStream } from 'node:fs'

// Development-only test helper: lets automated tests save output clips into test-media/out/.
// `apply: 'serve'` keeps it out of the production build entirely.
const testUpload = {
  name: 'test-upload', apply: 'serve',
  configureServer(server) {
    server.middlewares.use('/__test-upload', (req, res) => {
      const name = new URL(req.url, 'http://x').searchParams.get('name') || ''
      if (req.method !== 'POST' || !/^[\w.-]+$/.test(name)) { res.statusCode = 400; return res.end() }
      mkdirSync('test-media/out', { recursive: true })
      req.pipe(createWriteStream(`test-media/out/${name}`)).on('finish', () => res.end('ok'))
    })
  },
}

// base './' makes the build work under any GitHub Pages path (https://<user>.github.io/<repo>/).
export default defineConfig({
  base: './',
  plugins: [react(), testUpload],
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
  server: {
    // No COOP/COEP headers: GitHub Pages cannot send them, and the app does not need them
    // (no SharedArrayBuffer is used), so development behaves exactly like the live site.
    port: 5180,
  },
  preview: { port: 4173 },
})
