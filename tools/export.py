"""MoveNet MultiPose ONNX -> the pose addon's graph spec + weights + parity references.
Usage: export.py <model.onnx> <outdir>
Writes:
  movenet_mp.spec.json   ops from the input to the six heads (conv / clip / relu / add / resize2x / sigmoid), tensor ids
  movenet_mp.safetensors the weights the spec uses (f32), named as in the ONNX
  ref.safetensors        a deterministic uint8 input (as f32), the model's final [1,6,56], and checkpoint tensors t<id>
"""
import json, os, struct, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper

src, out = sys.argv[1], sys.argv[2]
# optional: a 256x256x3 uint8 RGB file (rows top-down) as the input instead of the test pattern, and the ref file name
img_path = sys.argv[3] if len(sys.argv) > 3 else None
ref_name = sys.argv[4] if len(sys.argv) > 4 else "ref.safetensors"
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
prod = {o: n for n in m.graph.node for o in n.output}
attrs = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
dec = lambda v: v.decode() if isinstance(v, bytes) else v

# heads: by the TF scope of the conv's output name; heatmap and centre take the Sigmoid after the conv
HEADS = {"kpt_regress": "kpt_regress_0/conv2d", "kpt_offset": "kpt_offset_0/conv2d", "kpt_heat": "kpt_heatmap_0/conv2d",
         "center": "center_0/conv2d", "box_scale": "box_scale_0/conv2d", "box_offset": "box_offset_0/conv2d"}
consumers = {}
for n in m.graph.node:
    for i in n.input: consumers.setdefault(i, []).append(n)
heads = {}
for n in m.graph.node:
    if n.op_type != "Conv": continue
    for k, p in HEADS.items():
        if n.output[0].startswith(p):
            t = n.output[0]
            if k in ("kpt_heat", "center"):
                t = [c for c in consumers[t] if c.op_type == "Sigmoid"][0].output[0]
            heads[k] = t
assert len(heads) == 6, heads

# preprocessing: Cast -> Sub(mean) -> Mul(scale) -> Sub(c) -> Transpose(NHWC->NCHW): its output is the graph input x
pre = {}
chain = [n for n in m.graph.node[:5]]
assert [n.op_type for n in chain] == ["Cast", "Sub", "Mul", "Sub", "Transpose"], [n.op_type for n in chain]
pre["mean"] = inits[chain[1].input[1]].reshape(-1).tolist()
pre["scale"] = float(inits[chain[2].input[1]])
pre["sub"] = float(inits[chain[3].input[1]])
x_name = chain[4].output[0]

# backwards reachability from the heads (Resize: only its data input)
need, stack = set(), list(heads.values())
while stack:
    t = stack.pop()
    if t in need or t == x_name: continue
    need.add(t)
    n = prod[t]
    ins = n.input[:1] if n.op_type == "Resize" else [i for i in n.input if i not in inits]
    stack.extend(ins)
ids = {x_name: 0}
tid = lambda t: ids.setdefault(t, len(ids))
ops, used_w = [], []
for n in m.graph.node:
    if n.output[0] not in need: continue
    a, y = attrs(n), None
    if n.op_type == "Conv":
        w = inits[n.input[1]]
        assert dec(a.get("auto_pad", "NOTSET")) in ("SAME_UPPER", "NOTSET", "VALID"), a
        op = dict(op="conv", x=tid(n.input[0]), w=n.input[1], b=n.input[2] if len(n.input) > 2 else None, k=list(w.shape),
                  stride=list(a.get("strides", [1, 1])), dil=list(a.get("dilations", [1, 1])), groups=int(a.get("group", 1)),
                  auto_pad=dec(a.get("auto_pad", "NOTSET")), pads=list(a.get("pads", [0, 0, 0, 0])))
        used_w += [i for i in n.input[1:3]]
    elif n.op_type == "Clip":
        op = dict(op="clip", x=tid(n.input[0]), min=float(inits[n.input[1]]), max=float(inits[n.input[2]]))
    elif n.op_type in ("Relu", "Sigmoid"):
        op = dict(op=n.op_type.lower(), x=tid(n.input[0]))
    elif n.op_type == "Add":
        assert not any(i in inits for i in n.input), n.name
        op = dict(op="add", a=tid(n.input[0]), b=tid(n.input[1]))
    elif n.op_type == "Resize":
        assert dec(a["mode"]) == "linear" and dec(a["coordinate_transformation_mode"]) == "half_pixel", a
        op = dict(op="resize2x", x=tid(n.input[0]))
    else:
        raise SystemExit(f"unsupported op on the head path: {n.op_type} {n.name}")
    op["y"] = tid(n.output[0])
    ops.append(op)
spec = dict(model="movenet-multipose-lightning", pre=pre, ops=ops, heads={k: ids[v] for k, v in heads.items()})

def write_st(path, tensors):
    hdr, blobs, off = {}, [], 0
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, dtype=np.float32).tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
    h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]
    return off

nw = write_st(os.path.join(out, "movenet_mp.safetensors"), {k: inits[k] for k in dict.fromkeys(used_w)})
json.dump(spec, open(os.path.join(out, "movenet_mp.spec.json"), "w"), indent=0)

# references: heads + every 8th op output + the input of the heads
names = {v: k for k, v in ids.items()}
chk = sorted(set(list(spec["heads"].values()) + [o["y"] for o in ops[::8]] + [0]))
for i in chk:
    if i: m.graph.output.append(onnx.helper.make_tensor_value_info(names[i], onnx.TensorProto.FLOAT, None))
tmp = os.path.join(out, "_ref.onnx"); onnx.save(m, tmp)
so = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
dt = onnx.helper.tensor_dtype_to_np_dtype(m.graph.input[0].type.tensor_type.elem_type)
# a deterministic smooth test pattern (no camera image): blobs + gradients, uint8
if img_path:
    x = np.fromfile(img_path, dtype=np.uint8).reshape(1, 256, 256, 3).astype(dt)
else:
    yy, xx = np.mgrid[0:256, 0:256] / 255.0
    img = np.stack([np.sin(6 * xx + 3 * yy), np.cos(5 * yy - 2 * xx), np.sin(9 * xx * yy)], -1) * 0.5 + 0.5
    x = (img[None] * 255).astype(dt)
outs = [o.name for o in so.get_outputs()]
res = dict(zip(outs, so.run(None, {so.get_inputs()[0].name: x})))
os.remove(tmp)
ref = {"input": x.astype(np.float32), "final": res[outs[0]]}
for i in chk:
    if i: ref[f"t{i}"] = res[names[i]]
nr = write_st(os.path.join(out, ref_name), ref)
census = ", ".join(f"{k} {sum(o['op'] == k for o in ops)}" for k in ["conv", "clip", "relu", "add", "resize2x", "sigmoid"])
print(f"spec ops {len(ops)} ({census}); "
      f"heads {spec['heads']}; weights {len(set(used_w))} tensors {nw/1e6:.1f} MB; refs {len(ref)} {nr/1e6:.1f} MB")
print("pre", pre); print("final scores", [round(float(v), 4) for v in res[outs[0]][0, :, 55]])
