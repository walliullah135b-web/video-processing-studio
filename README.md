# Video Processing Studio (browser edition)

Split, clean, and prepare your videos automatically, entirely inside the visitor's browser.

- Splits a video into **10 consecutive parts** of equal length: no gaps, no overlaps, original
  resolution, aspect ratio and frame rate, no cropping.
- **Detects, tracks and blurs women** with a soft feathered blur (no boxes), frame by frame,
  through scene cuts. Men are left clear.
- **Removes background music** and keeps speech (Demucs AI source separation).
- Exports `Part_01.mp4` … `Part_10.mp4` (H.264 + AAC), checks every file, and offers a ZIP.

There is **no server**. The site is a set of static files on GitHub Pages. The video never
leaves the visitor's device. Running cost: **$0**.

## How it works

| Job | Open-source technology (runs in the browser) |
|---|---|
| Read MP4/MOV files | mp4box.js |
| Decode and encode video | WebCodecs (the browser's own hardware H.264 encoder) |
| Other containers (WebM, MKV…), audio decoding, final MP4 assembly | FFmpeg compiled to WebAssembly (`@ffmpeg/core`) |
| Find and outline people | YOLO11n-seg (ONNX) in ONNX Runtime Web |
| Woman or man | OpenAI CLIP ViT-B/32 vision model (ONNX), zero-shot, with prompt ensembles |
| Music removal | Demucs `htdemucs` vocals stem (ONNX). STFT/iSTFT written in JavaScript |
| Temporary files | the browser's private storage (Origin Private File System) |
| ZIP | client-zip |

The models run on the GPU through **WebGPU** when the browser has it, otherwise on the CPU
through WebAssembly. Everything happens in a Web Worker, so the page stays responsive.

### The nine stages (all real, nothing simulated)

1. **Accessing video**: for a link, the browser requests it.
2. **Downloading video**: streamed to private storage with a live byte count.
3. **Analyzing footage**: reads the index, resolution, frame rate, rotation, audio. Other
   containers are converted to MP4 without re-encoding.
4. **Splitting into 10 parts**: frame-exact boundaries (frame `i·N/10`).
5. **Detecting and tracking women**:
   - people are found and outlined about 15 times a second;
   - each person is followed across frames;
   - the tracker resets on every hard scene cut;
   - each person is classified from many crops (whole body plus head and shoulders), with
     decisions made per person and per 3-second window.
6. **Applying feathered blur**: each woman's mask is her outline joined with an ellipse
   filling her box, grown and softened with a Gaussian feather. Masks follow her between
   analysed frames, are held 0.6 s after she is last seen and start 0.4 s before she
   appears.
7. **Removing background music**: Demucs separates speech from everything else.
8. **Exporting clips**: video and cleaned audio are joined into MP4 files (fast-start).
9. **Verifying final files**:
   - every clip is decoded in full;
   - frame counts must add up to the source exactly;
   - resolution and audio presence are checked;
   - blur must be present wherever a woman was found.
   If any check fails, the job fails and says why.

## Tested

All tests ran in Chromium with WebGPU, on a MacBook Air M2 (16 GB):

| Test | Result |
|---|---|
| 60 s 1080p street footage | 10/10 clips verified, 1,797/1,797 frames, processed in 2 min 6 s |
| Blur check on that footage | women in the street shots blurred, the crossing guard (a man) and the two men talking left clear (source/output stills compared) |
| Music removal check (speech and music stems known exactly) | music 33–36 dB quieter than speech; output vs. original speech correlation 0.98–0.99; no audio/video offset |
| Demucs in the browser vs. PyTorch Demucs | same numbers to 4 significant digits (Python reference: `tools/validate_demucs.py`, 93.6 dB agreement for the ONNX core) |
| Woman/man classifier, 27 labelled people | 27/27 correct (`tools/validate_clip.py`) |
| WebM (VP9 + Opus) upload | converted and processed, 299/299 frames |
| Phone video with rotation flag | output upright and identical in orientation to FFmpeg's auto-rotate |
| MP4 cut with hidden pre-roll frames (edit list) | 181 frames, the same as video players show (not the 356 stored) |
| Video with no audio | music stage skipped with a note, 10 clips verified |
| Link from another website that allows it (CORS) | downloaded with progress, processed |
| Link that blocks other websites (most sites) | clear error with the upload alternative |
| YouTube/Instagram/TikTok links | explained up front, upload offered |
| A text file named `.mp4` | clear error, nothing crashes |
| Cancel during processing | stops within a second, all temporary files deleted |
| Production build on a plain static server under a sub-path (like GitHub Pages) | full run, ZIP with 10 entries, clips play |
| CPU only (`?cpu=1`, what browsers without WebGPU get), 20 s 1080p | identical results to the GPU run (39 people, 32 women, 89 blurred frames, 46% removed), 601/601 frames, 3 min 36 s |

## Limits (honest)

- **Browsers.** You need a desktop browser with WebCodecs. Recent Chrome or Edge work best;
  they also have WebGPU. Safari and Firefox may lack WebGPU, so the AI runs on the CPU and
  is several times slower. Phones may run out of memory on long or 4K videos.
- **Links.** A browser may only download from sites that allow it (CORS). YouTube,
  Instagram, TikTok, Facebook, X and Vimeo do not. That is a rule of the web, and there is no
  server to work around it. Visitors save the video first, then choose the file.
- **Speed (M2).** With WebGPU, about 2× the video's length for 1080p: a 1-minute video
  takes about 2 minutes. Without WebGPU (CPU only), about 11× the video's length.
- **First visit.** The AI models (about 280 MB) download once and are then cached by the
  browser.
- **GitHub Pages traffic.** GitHub's soft limit is 100 GB of downloads per month.
  - First-time visitors each download the models once, so that is roughly 350 first-time
    visitors a month.
  - Returning visitors use the cache.
  - If the site becomes popular, GitHub may ask you to reduce traffic.
- **Blur accuracy.** The blur is cautious, but it can still go wrong:
  - a man standing right against a woman can be partly blurred;
  - the blur can appear a fraction of a second before a woman walks into the frame;
  - children, people seen from far away, and unusual camera angles (for example sideways
    video) are harder to classify.
  Always review the clips before you publish them.
- **Music removal.** It works best when speech is clear. Sung vocals count as "voice", so
  they are kept.
- **Tab must stay open.** Processing stops if the tab is closed. The clips live only in that
  tab until downloaded.
- Only process videos you have the right to use.

## Run it locally

Requires Node.js 20+.

```bash
npm install
npm run dev        # http://localhost:5180
```

Production build and preview (the preview server behaves like GitHub Pages):

```bash
npm run build
npm run preview -- --base /video-processing-studio/   # http://localhost:4173/video-processing-studio/
```

## Publish it free on GitHub Pages

You need a free GitHub account. The site then keeps running on GitHub's servers with your
computer switched off.

1. On github.com, click **New repository**.
   - Name it (for example `video-processing-studio`).
   - Choose **Public**: Pages is free for public repositories.
   - Do not add a README.
   - Click **Create repository**.
2. In Terminal, inside this folder, run (replace `YOUR-USERNAME`):

   ```bash
   git remote add origin https://github.com/YOUR-USERNAME/video-processing-studio.git
   git push -u origin main
   ```

   The push uploads about 300 MB, mostly the AI models.
3. On GitHub, open the repository's **Settings → Pages**. Under **Build and deployment →
   Source**, choose **GitHub Actions**.
4. Open the **Actions** tab. The "Deploy to GitHub Pages" workflow builds and publishes the
   site in about 2 minutes. If it ran before step 3 and failed, click it, then
   **Re-run all jobs**.
5. Your permanent public address is:

   **`https://YOUR-USERNAME.github.io/video-processing-studio/`**

   It is also shown in **Settings → Pages** and on the finished workflow run.

Every later `git push` to `main` republishes the site automatically.

## Project layout

```
src/App.jsx                 upload, dashboard, results
src/lib/pipeline.worker.js  the 9 stages (runs in a Web Worker)
src/lib/media.js            MP4 reading + WebCodecs decoding (edit lists, rotation)
src/lib/detect.js           YOLO post-processing, tracker, scene cuts, CLIP voting
src/lib/blur.js             feathered mask + blur compositing
src/lib/demucs.js           Demucs STFT/iSTFT and overlap-add in JavaScript
src/lib/ffmpeg.js           FFmpeg (WebAssembly) wrapper
src/lib/assets.js           model download, integrity check (SHA-256), caching
public/models/              AI models in pieces under 40 MB, plus manifest.json
tools/                      model export and validation scripts (Python), model chunking
```

### Rebuilding the models (optional)

The models in `public/models/` are ready to use. To rebuild them, you need the Python
environment of the desktop version (`../video-processing-studio/.venv`). The scripts in
`tools/` do the steps:

- `export_demucs.py`, then `fix_demucs_webgpu.py`.
  - The fix rewrites 1×1 convolutions as matrix multiplies.
  - Without it, ONNX Runtime's WebGPU backend gives wrong results.
- `export_clip.py`, then `quantize_weights.py`.
  - The script stores weights as 8-bit integers but computes in float32.
  - Fully int8 models give wrong results on WebGPU.
- `node tools/chunk_models.mjs` splits the models into pieces.

## Licences

The third-party software and models keep their own licences:

| Component | Licence |
|---|---|
| Demucs | MIT |
| CLIP | MIT |
| YOLO11 (Ultralytics) | AGPL-3.0 |
| FFmpeg core | LGPL/GPL |
| ONNX Runtime | MIT |
| mp4box.js | BSD-3 |
| mp4-muxer | MIT |
| client-zip | MIT |

Because YOLO11 is AGPL-3.0, keep this repository public, which GitHub Pages hosting does
anyway.
