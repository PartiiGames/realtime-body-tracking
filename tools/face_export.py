"""MediaPipe Face Landmarker's face_landmarks_detector.tflite -> the pose addon's face spec + weights + parity refs.
PROTOTYPE (weights licence under review): outputs stay in out/ / caches, never committed.
Usage: face_export.py <face_landmarker.task> <outdir>
Reads the TFLite flatbuffer directly (no tf2onnx: the graph is only CONV_2D / DEPTHWISE_CONV_2D / PRELU / ADD /
MAX_POOL_2D / PAD(channels) / LOGISTIC / RESHAPE, plus DEQUANTIZE of the fp16 constants), writes
  face.spec.json        ops in NCHW terms (conv / prelu / add / maxpool / padc / sigmoid), tensor ids, the outputs
  face.safetensors      f32 weights: conv OIHW, depthwise [C,1,kh,kw], prelu alpha [C]
  face_ref.safetensors  a deterministic input (NCHW, 0..1), every output, and checkpoint tensors t<id> (NCHW),
                        from the TFLite interpreter itself (the reference)
"""
import json, os, struct, sys, zipfile, hashlib
import numpy as np, tflite

task, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
buf = zipfile.ZipFile(task).read("face_landmarks_detector.tflite")
print(f"== tflite {len(buf)} bytes sha256 {hashlib.sha256(buf).hexdigest()}", flush=True)
tfl_path = os.path.join(out, "_face.tflite"); open(tfl_path, "wb").write(buf)
m = tflite.Model.GetRootAsModel(buf, 0)
g = m.Subgraphs(0)
OPN = {getattr(tflite.BuiltinOperator, k): k for k in dir(tflite.BuiltinOperator) if not k.startswith("_")}
shape = lambda i: [int(v) for v in g.Tensors(i).ShapeAsNumpy()] if g.Tensors(i).ShapeLength() else []
tname = lambda i: g.Tensors(i).Name().decode()

def const(i):
    t = g.Tensors(i); b = m.Buffers(t.Buffer())
    if b.DataLength() == 0: return None
    dt = {0: np.float32, 1: np.float16, 2: np.int32, 4: np.int64}[t.Type()]
    return np.frombuffer(b.DataAsNumpy().tobytes(), dt).reshape(shape(i))

consts = {}   # tensor index -> f32 array (fp16 constants after DEQUANTIZE)
ids = {int(g.Inputs(0)): 0}
tid = lambda i: ids.setdefault(int(i), len(ids))
W = {}
ops = []
def opts(op, cls):
    o = cls(); bo = op.BuiltinOptions(); o.Init(bo.Bytes, bo.Pos); return o
def wname(i, kind):
    n = f"w{len(W)}_{kind}"; return n

for k in range(g.OperatorsLength()):
    op = g.Operators(k); oc = m.OperatorCodes(op.OpcodeIndex())
    name = OPN[max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())]
    ins, outs = [int(v) for v in op.InputsAsNumpy()], [int(v) for v in op.OutputsAsNumpy()]
    c = lambda i: consts[i] if i in consts else (const(i).astype(np.float32) if const(i) is not None else None)
    if name == "DEQUANTIZE":
        consts[outs[0]] = const(ins[0]).astype(np.float32); continue
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        dw = name == "DEPTHWISE_CONV_2D"
        o = opts(op, tflite.DepthwiseConv2DOptions if dw else tflite.Conv2DOptions)
        assert o.FusedActivationFunction() == 0 and o.DilationHFactor() == 1 and o.DilationWFactor() == 1
        w = c(ins[1]); b = c(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        if dw:
            assert o.DepthMultiplier() == 1
            w = w.transpose(3, 0, 1, 2)            # [1,kh,kw,C] -> [C,1,kh,kw]
            groups = w.shape[0]
        else:
            w = w.transpose(0, 3, 1, 2)            # OHWI -> OIHW
            groups = 1
        wn = f"c{len(ops)}.w"; W[wn] = w
        bn = None
        if b is not None: bn = f"c{len(ops)}.b"; W[bn] = b
        same = o.Padding() == 0
        ops.append(dict(op="conv", x=tid(ins[0]), w=wn, b=bn, k=list(w.shape), stride=[o.StrideH(), o.StrideW()], dil=[1, 1],
                        groups=groups, auto_pad="SAME_UPPER" if same else "VALID", pads=[0, 0, 0, 0]))
    elif name == "PRELU":
        a = c(ins[1]).reshape(-1); an = f"p{len(ops)}.a"; W[an] = a
        ops.append(dict(op="prelu", x=tid(ins[0]), a=an))
    elif name == "ADD":
        assert opts(op, tflite.AddOptions).FusedActivationFunction() == 0
        assert ins[0] not in consts and const(ins[0]) is None and const(ins[1]) is None
        ops.append(dict(op="add", a=tid(ins[0]), b=tid(ins[1])))
    elif name == "MAX_POOL_2D":
        o = opts(op, tflite.Pool2DOptions)
        assert o.Padding() == 1 and o.FusedActivationFunction() == 0, "VALID max pool only"
        ops.append(dict(op="maxpool", x=tid(ins[0]), k=[o.FilterHeight(), o.FilterWidth()], stride=[o.StrideH(), o.StrideW()]))
    elif name == "PAD":
        p = const(ins[1]).tolist()
        assert p[0] == [0, 0] and p[1] == [0, 0] and p[2] == [0, 0] and p[3][0] == 0, p
        ops.append(dict(op="padc", x=tid(ins[0]), c=int(p[3][1])))
    elif name == "LOGISTIC":
        ops.append(dict(op="sigmoid", x=tid(ins[0])))
    elif name == "RESHAPE":
        ids[outs[0]] = tid(ins[0]); continue    # a view: outputs are flattened anyway
    else:
        raise SystemExit(f"unsupported op {name} at {k}")
    ops[-1]["y"] = tid(outs[0])

outputs = {tname(int(g.Outputs(i))): ids[int(g.Outputs(i))] for i in range(g.OutputsLength())}
spec = dict(model="mediapipe-face-landmarks-detector (PROTOTYPE, licence under review)", size=256,
            pre=dict(scale=1 / 255.0, sub=0.0), ops=ops, outputs=outputs)

def write_st(path, tensors):
    hdr, blobs, off = {}, [], 0
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, dtype=np.float32).tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
    h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]
    return off

nw = write_st(os.path.join(out, "face.safetensors"), W)
json.dump(spec, open(os.path.join(out, "face.spec.json"), "w"), indent=0)
census = {k: sum(o["op"] == k for o in ops) for k in ["conv", "prelu", "add", "maxpool", "padc", "sigmoid"]}
print(f"== spec ops {len(ops)} {census} outputs {outputs} weights {len(W)} tensors {nw/1e6:.2f} MB", flush=True)

# reference: the TFLite interpreter on a deterministic smooth pattern (no camera image), every tensor kept
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter  # type: ignore
it = Interpreter(model_path=tfl_path, experimental_preserve_all_tensors=True)
it.allocate_tensors()
yy, xx = np.mgrid[0:256, 0:256] / 255.0
img = np.stack([np.sin(6 * xx + 3 * yy), np.cos(5 * yy - 2 * xx), np.sin(9 * xx * yy)], -1) * 0.5 + 0.5
x8 = (img * 255).astype(np.uint8)                       # the test pattern as u8 RGB (what the crop path produces)
x = (x8.astype(np.float32) / 255.0)[None]
it.set_tensor(it.get_input_details()[0]["index"], x); it.invoke()
inv = {v: k for k, v in ids.items()}
ref = {"input_u8": x8.astype(np.float32)}
for nm, i in outputs.items():
    ref["out_" + nm] = it.get_tensor(next(d["index"] for d in it.get_output_details() if d["name"] == nm)).astype(np.float32)
chk = sorted(set([o["y"] for o in ops[::6]] + [ops[-1]["y"]]))
for i in chk:
    a = it.get_tensor(inv[i])
    if a.ndim == 4: a = a.transpose(0, 3, 1, 2)
    ref[f"t{i}"] = a.astype(np.float32)
nr = write_st(os.path.join(out, "face_ref.safetensors"), ref)
os.remove(tfl_path)
for nm in outputs:
    v = ref["out_" + nm].reshape(-1)
    print(f"== ref {nm} shape {list(ref['out_' + nm].shape)} first {np.round(v[:6], 4).tolist()}", flush=True)
print(f"== refs {len(ref)} {nr/1e6:.1f} MB", flush=True)
