"""Checks that NumPy STFT + ONNX core + NumPy iSTFT == PyTorch htdemucs (vocals) on real audio.
This is the exact math the browser (src/lib/demucs.js) implements."""
import sys, numpy as np, soundfile as sf, torch, onnxruntime as ort
from demucs.pretrained import get_model
torch.hub.set_dir(sys.argv[1]); onnx_path = sys.argv[2]; wav = sys.argv[3]
m = get_model("htdemucs"); m = m.models[0] if hasattr(m, "models") else m; m.eval()
N, H, L = 4096, 1024, 343980
x, sr = sf.read(wav, dtype="float32", always_2d=True); x = x.T[:, 44100 * 10: 44100 * 10 + L]
win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)).astype(np.float64)   # periodic hann

def stft(sig):                       # torch.stft(center=True, reflect, normalized=True)
    p = np.pad(sig, (N // 2, N // 2), mode="reflect")
    nfr = 1 + (len(p) - N) // H
    fr = np.stack([p[i * H: i * H + N] * win for i in range(nfr)], 1)
    return np.fft.rfft(fr, axis=0) / np.sqrt(N)          # (N/2+1, frames)

def istft(Z, length):                # torch.istft(center=True, normalized=True, length)
    fr = np.fft.irfft(Z * np.sqrt(N), n=N, axis=0) * win[:, None]
    nfr = Z.shape[1]; out = np.zeros(N + H * (nfr - 1)); env = np.zeros_like(out)
    for i in range(nfr):
        out[i * H: i * H + N] += fr[:, i]; env[i * H: i * H + N] += win ** 2
    out = out[N // 2: N // 2 + length]; env = env[N // 2: N // 2 + length]
    return out / np.where(env > 1e-11, env, 1)

le = -(-L // H); pad = H // 2 * 3
mag = np.zeros((1, 4, N // 2, le), np.float32); Zs = []
for c in range(2):
    s = np.pad(x[c].astype(np.float64), (pad, pad + le * H - L), mode="reflect")
    Z = stft(s)[:-1, 2: 2 + le]; Zs.append(Z)
    mag[0, 2 * c], mag[0, 2 * c + 1] = Z.real, Z.imag
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
spec, wave = sess.run(None, {"mix": x[None].astype(np.float32), "mag": mag})
out = np.zeros((2, L))
for c in range(2):
    Z = spec[0, 2 * c] + 1j * spec[0, 2 * c + 1]
    Z = np.pad(Z, ((0, 1), (2, 2)))
    y = istft(Z, H * le + 2 * pad)[pad: pad + L]
    out[c] = y + wave[0, c]
with torch.no_grad():
    ref = m(torch.from_numpy(x[None]))[0, m.sources.index("vocals")].numpy()
err = out - ref
print("max abs diff %.2e, SNR vs PyTorch %.1f dB" % (np.abs(err).max(), 10 * np.log10((ref ** 2).sum() / (err ** 2).sum())))
