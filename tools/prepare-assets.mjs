// Copies the open-source runtime files the app loads at run time into public/vendor/
// (served from GitHub Pages itself: no third-party CDN at run time).
import { cpSync, mkdirSync } from 'node:fs'
const v = 'public/vendor'; mkdirSync(`${v}/ffmpeg`, { recursive: true })
cpSync('node_modules/@ffmpeg/core/dist/esm/ffmpeg-core.js', `${v}/ffmpeg/ffmpeg-core.js`)
cpSync('node_modules/@ffmpeg/core/dist/esm/ffmpeg-core.wasm', `${v}/ffmpeg/ffmpeg-core.wasm`)
// (ONNX Runtime's WebAssembly file is bundled by Vite itself.)
console.log('vendor assets ready')
