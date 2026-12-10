"""Rewrites every 1x1 Conv1d in the Demucs ONNX graph as the identical MatMul + Add.
onnxruntime-web's WebGPU Conv kernel returns wrong, run-to-run different values for these
layers (found by checksumming every op on two GPU runs); MatMul is computed correctly.
Usage: python fix_demucs_webgpu.py in.onnx out.onnx"""
import sys, onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1])
g = m.graph
init = {t.name: t for t in g.initializer}
nodes, n_fixed = [], 0
for n in g.node:
    a = {x.name: (list(x.ints) if x.ints else x.i) for x in n.attribute}
    w = init.get(n.input[1]) if n.op_type == "Conv" and len(n.input) > 1 else None
    if (w is not None and len(w.dims) == 3 and w.dims[2] == 1 and a.get("group", 1) == 1
            and a.get("strides", [1]) == [1] and a.get("pads", [0, 0]) == [0, 0] and a.get("dilations", [1]) == [1]):
        W = numpy_helper.to_array(w)[:, :, 0]                          # [O, I]
        wn = n.input[1] + "_mm"
        g.initializer.append(numpy_helper.from_array(W, wn))
        mm = n.output[0] + "_mm" if len(n.input) > 2 else n.output[0]
        nodes.append(helper.make_node("MatMul", [wn, n.input[0]], [mm], name=n.name + "_mm"))   # [O,I]@[B,I,T]
        if len(n.input) > 2:
            b = numpy_helper.to_array(init[n.input[2]]).reshape(-1, 1)   # [O, 1]
            bn = n.input[2] + "_col"
            g.initializer.append(numpy_helper.from_array(b, bn))
            nodes.append(helper.make_node("Add", [mm, bn], [n.output[0]], name=n.name + "_bias"))
        n_fixed += 1
    else:
        nodes.append(n)
del g.node[:]
g.node.extend(nodes)
used = {i for n in g.node for i in n.input}
for t in list(g.initializer):
    if t.name not in used:
        g.initializer.remove(t)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("rewrote", n_fixed, "1x1 convolutions")
