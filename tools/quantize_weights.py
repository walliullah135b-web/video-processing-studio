"""Weight-only int8 quantization: big MatMul/Gemm weight matrices are stored as int8 with a
per-column scale and turned back into float32 by a DequantizeLinear node at run time.
All arithmetic stays in float32, so results match the float model closely on every backend
(dynamic int8 quantization gives wrong results on onnxruntime-web WebGPU, tested).
Usage: python quantize_weights.py in_fp32.onnx out.onnx"""
import sys, numpy as np, onnx
from onnx import numpy_helper, helper

m = onnx.load(sys.argv[1])
g = m.graph
inits = {t.name: t for t in g.initializer}
users = {}
for n in g.node:
    for i, x in enumerate(n.input):
        users.setdefault(x, []).append((n, i))
new_inits, new_nodes, done = [], [], 0
for name, t in list(inits.items()):
    w = numpy_helper.to_array(t)
    if w.dtype != np.float32 or w.ndim != 2 or w.size < 65536:
        continue
    u = users.get(name, [])
    if not u or not all((n.op_type == "MatMul" and i == 1) or (n.op_type == "Gemm" and i == 1) for n, i in u):
        continue
    trans = any(n.op_type == "Gemm" and any(a.name == "transB" and a.i == 1 for a in n.attribute) for n, _ in u)
    axis = 0 if trans else 1                       # output channel axis
    amax = np.abs(w).max(axis=1 - axis)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / (scale[:, None] if axis == 0 else scale[None, :])), -127, 127).astype(np.int8)
    g.initializer.remove(t)
    new_inits += [numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(scale, name + "_s"),
                  numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_z")]
    new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name], axis=axis, name=name + "_dq"))
    done += 1
g.initializer.extend(new_inits)
for i, n in enumerate(new_nodes):
    g.node.insert(i, n)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("quantized", done, "weight matrices")
