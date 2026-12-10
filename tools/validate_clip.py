"""Scores the hand-labelled street-footage tracks with the int8 ONNX CLIP + browser-style
preprocessing (bilinear resize, center crop), body + head views, threshold from the app."""
import json, pickle, sys, numpy as np, onnxruntime as ort, cv2
onnx_path, cls_path, crops_pkl, thr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
C = json.load(open(cls_path)); T = np.array(C["embeds"], np.float32)
mean, std = np.array(C["mean"], np.float32), np.array(C["std"], np.float32)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
LAB = dict(zip([1,2,3,4,5,6,9,10,13,15,22,24,27,36,42,46,47,52,53,60,61,70,81,94,109,111,50],
               'M M M W W W W W W W W W W W W M M W M W M W W M M M M'.split()))
def prep(c):
    h, w = c.shape[:2]; s = 224 / min(h, w)
    r = cv2.resize(c, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (r.shape[0] - 224) // 2, (r.shape[1] - 224) // 2
    r = r[y0:y0 + 224, x0:x0 + 224].astype(np.float32) / 255
    return ((r - mean) / std).transpose(2, 0, 1)
d = pickle.load(open(crops_pkl, "rb")); res = []
for t, cs in d["crops"].items():
    if t not in LAB: continue
    heads = [c[:max(8, int(c.shape[0] * 0.45))] for c in cs]
    e = sess.run(None, {"pixel_values": np.stack([prep(c) for c in cs + heads])})[0]
    lg = 100 * e @ T.T; n = len(cs); lg = (lg[:n] + lg[n:]) / 2
    pw = np.exp(lg - lg.max(1, keepdims=True)); pw = (pw / pw.sum(1, keepdims=True))[:, 0].mean()
    res.append((LAB[t], float(pw), t))
ok = sum((l == "W") == (s >= thr) for l, s, _ in res)
print(f"accuracy {ok}/{len(res)} at threshold {thr}")
print("W:", " ".join(f"{t}:{s:.2f}" for l, s, t in sorted(res, key=lambda r: r[1]) if l == "W"))
print("M:", " ".join(f"{t}:{s:.2f}" for l, s, t in sorted(res, key=lambda r: r[1]) if l == "M"))
