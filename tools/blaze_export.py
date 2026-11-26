"""MediaPipe Pose Landmarker (BlazePose GHUM 3D, Apache-2.0 per its model card) pose_landmarks_detector.tflite ->
the pose addon's blaze spec + weights + parity refs.
Usage: blaze_export.py <pose_landmarker_{lite,full,heavy}.task> <outdir> <variant>
Reads the TFLite flatbuffer directly (as face_export.py). Only the ops on the paths to the landmark outputs are kept:
  Identity [1,195] = 39 x (x, y, z, visibility, presence) in crop pixels (0..256),
  Identity_1 [1,1] = pose presence logit, Identity_4 [1,117] = 39 x (x, y, z) world metres (hip-centred).
The segmentation (Identity_2) and heatmap (Identity_3) heads are pruned. Heavy's landmark path also has 3 RESIZE_BILINEAR
(2x, half-pixel centres): exported as resize2x (as MoveNet's).
Graph on that path: CONV_2D / DEPTHWISE_CONV_2D (fused NONE or RELU6) / ADD (fused NONE or RELU6) / PAD (spatial,
folded into the VALID conv that reads it) / MAX_POOL_2D / LOGISTIC / RESHAPE / RESIZE_BILINEAR (heavy, 2x), plus DEQUANTIZE of the fp16 constants.
Writes
  blaze_<v>.spec.json        ops in NCHW terms (conv / add / pad / padc / maxpool / sigmoid / resize2x), tensor ids, the outputs
  blaze_<v>.safetensors      f32 weights: conv OIHW, depthwise [C,1,kh,kw], bias [O]
  blaze_<v>_ref.safetensors  a deterministic input (u8 HWC), every output and checkpoint tensors t<id> (NCHW), from the
                             TFLite interpreter itself (the reference)
"""
import json, os, struct, sys, zipfile, hashlib, collections
import numpy as np, tflite

task, out, var = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
buf = zipfile.ZipFile(task).read("pose_landmarks_detector.tflite")
print(f"== {var} tflite {len(buf)} bytes sha256 {hashlib.sha256(buf).hexdigest()}", flush=True)
tfl_path = os.path.join(out, f"_blaze_{var}.tflite"); open(tfl_path, "wb").write(buf)
m = tflite.Model.GetRootAsModel(buf, 0)
g = m.Subgraphs(0)
OPN = {getattr(tflite.BuiltinOperator, k): k for k in dir(tflite.BuiltinOperator) if not k.startswith("_")}
shape = lambda i: [int(v) for v in g.Tensors(i).ShapeAsNumpy()] if g.Tensors(i).ShapeLength() else []
tname = lambda i: g.Tensors(i).Name().decode()
ACT = {0: None, 1: "relu", 3: "relu6"}
KEEP = ["Identity", "Identity_1", "Identity_4"]

def const(i):
    t = g.Tensors(i); b = m.Buffers(t.Buffer())
    if b.DataLength() == 0: return None
    dt = {0: np.float32, 1: np.float16, 2: np.int32, 4: np.int64}[t.Type()]
    return np.frombuffer(b.DataAsNumpy().tobytes(), dt).reshape(shape(i))

def opts(op, cls):
    o = cls(); bo = op.BuiltinOptions(); o.Init(bo.Bytes, bo.Pos); return o

raw = []
for k in range(g.OperatorsLength()):
    op = g.Operators(k); oc = m.OperatorCodes(op.OpcodeIndex())
    raw.append((OPN[max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())], [int(v) for v in op.InputsAsNumpy()], [int(v) for v in op.OutputsAsNumpy()], op))
gout = {tname(int(g.Outputs(i))): int(g.Outputs(i)) for i in range(g.OutputsLength())}
prod = {o: i for i, r in enumerate(raw) for o in r[2]}
need, st = set(), [gout[n] for n in KEEP]
while st:
    t = st.pop()
    if t in prod and prod[t] not in need:
        need.add(prod[t]); st += raw[prod[t]][1]
users = collections.Counter(i for k in need for i in raw[k][1])

consts = {}   # tensor index -> f32 array (fp16 constants after DEQUANTIZE)
ids = {int(g.Inputs(0)): 0}
tid = lambda i: ids.setdefault(int(i), len(ids))
pads = {}     # PAD output tensor -> (input tensor, [[t,b],[l,r]]) when folded into its single conv user
W, ops = {}, []
for k in sorted(need):
    name, ins, outs, op = raw[k]
    c = lambda i: consts[i] if i in consts else (const(i).astype(np.float32) if const(i) is not None else None)
    if name == "DEQUANTIZE":
        consts[outs[0]] = const(ins[0]).astype(np.float32); continue
    if name == "PAD":
        p = const(ins[1]).tolist()
        if p[0] == [0, 0] and p[1] == [0, 0] and p[2] == [0, 0] and p[3][0] == 0 and p[3][1] > 0:
            # heavy: zero channels appended (the narrower branch of a residual ADD), as face_export.py's padc
            ops.append(dict(op="padc", x=tid(ins[0]), c=int(p[3][1]))); ops[-1]["y"] = tid(outs[0]); continue
        assert p[0] == [0, 0] and p[3] == [0, 0], p
        user = [j for j in need if ins[0] is not None and outs[0] in raw[j][1]]
        if users[outs[0]] == 1 and raw[user[0]][0] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            pads[outs[0]] = (ins[0], [p[1], p[2]]); continue
        ops.append(dict(op="pad", x=tid(ins[0]), pads=[p[1][0], p[1][1], p[2][0], p[2][1]]))
    elif name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        dw = name == "DEPTHWISE_CONV_2D"
        o = opts(op, tflite.DepthwiseConv2DOptions if dw else tflite.Conv2DOptions)
        assert o.DilationHFactor() == 1 and o.DilationWFactor() == 1 and o.FusedActivationFunction() in ACT
        w = c(ins[1]); b = c(ins[2]) if len(ins) > 2 and ins[2] >= 0 else None
        if dw:
            assert o.DepthMultiplier() == 1
            w = w.transpose(3, 0, 1, 2); groups = w.shape[0]      # [1,kh,kw,C] -> [C,1,kh,kw]
        else:
            w = w.transpose(0, 3, 1, 2); groups = 1               # OHWI -> OIHW
        wn = f"c{len(ops)}.w"; W[wn] = w; bn = None
        if b is not None: bn = f"c{len(ops)}.b"; W[bn] = b
        x, pp = ins[0], [0, 0, 0, 0]
        if x in pads:
            assert o.Padding() == 1, "folded PAD needs a VALID conv"
            x, q = pads[x]; pp = [q[0][0], q[0][1], q[1][0], q[1][1]]
        ops.append(dict(op="conv", x=tid(x), w=wn, b=bn, k=list(w.shape), stride=[o.StrideH(), o.StrideW()], groups=groups,
                        auto_pad="SAME_UPPER" if o.Padding() == 0 else "VALID", pads=pp, act=ACT[o.FusedActivationFunction()]))
    elif name == "ADD":
        a = opts(op, tflite.AddOptions).FusedActivationFunction(); assert a in ACT
        assert const(ins[0]) is None and const(ins[1]) is None and ins[0] not in consts and ins[1] not in consts
        ops.append(dict(op="add", a=tid(ins[0]), b=tid(ins[1]), act=ACT[a]))
    elif name == "MAX_POOL_2D":
        o = opts(op, tflite.Pool2DOptions)
        assert o.Padding() == 1 and o.FusedActivationFunction() == 0, "VALID max pool only"
        ops.append(dict(op="maxpool", x=tid(ins[0]), k=[o.FilterHeight(), o.FilterWidth()], stride=[o.StrideH(), o.StrideW()]))
    elif name == "LOGISTIC":
        ops.append(dict(op="sigmoid", x=tid(ins[0])))
    elif name == "RESIZE_BILINEAR":   # heavy only: its landmark path upsamples 8->16->32->64 (2x, half-pixel)
        o = opts(op, tflite.ResizeBilinearOptions); hi, ho = shape(ins[0]), shape(outs[0])
        assert not o.AlignCorners() and o.HalfPixelCenters() and ho[1] == 2 * hi[1] and ho[2] == 2 * hi[2], (hi, ho)
        ops.append(dict(op="resize2x", x=tid(ins[0])))
    elif name == "RESHAPE":
        ids[outs[0]] = tid(ins[0]); continue    # [1,1,1,C] -> [1,C]: a view (outputs are flattened anyway)
    else:
        raise SystemExit(f"unsupported op {name} at {k}")
    ops[-1]["y"] = tid(outs[0])

outputs = {n: ids[gout[n]] for n in KEEP}
spec = dict(model=f"mediapipe-pose-landmarks-detector-{var} (BlazePose GHUM 3D, Apache-2.0 model card)", variant=var, size=256,
            landmarks=39, pre=dict(scale=1 / 255.0, sub=0.0), ops=ops, outputs=outputs,
            tflite_sha256=hashlib.sha256(buf).hexdigest(), task_sha256=hashlib.sha256(open(task, "rb").read()).hexdigest())

def write_st(path, tensors):
    hdr, blobs, off = {}, [], 0
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, dtype=np.float32).tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
    h = json.dumps(hdr).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); [f.write(b) for b in blobs]
    return off

nw = write_st(os.path.join(out, f"blaze_{var}.safetensors"), W)
json.dump(spec, open(os.path.join(out, f"blaze_{var}.spec.json"), "w"), indent=0)
census = collections.Counter((o["op"], o.get("act")) for o in ops)
print(f"== spec {var} ops {len(ops)} {dict(census)} folded pads {len(pads)} outputs {outputs} weights {len(W)} tensors {nw/1e6:.2f} MB", flush=True)

# reference: the TFLite interpreter on a deterministic smooth pattern, every tensor kept
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter  # type: ignore
it = Interpreter(model_path=tfl_path, experimental_preserve_all_tensors=True)
it.allocate_tensors()
yy, xx = np.mgrid[0:256, 0:256] / 255.0
img = np.stack([np.sin(6 * xx + 3 * yy), np.cos(5 * yy - 2 * xx), np.sin(9 * xx * yy)], -1) * 0.5 + 0.5
x8 = (img * 255).astype(np.uint8)
x = (x8.astype(np.float32) / 255.0)[None]
it.set_tensor(it.get_input_details()[0]["index"], x); it.invoke()
inv = {v: k for k, v in ids.items() if k not in pads}
ref = {"input_u8": x8.astype(np.float32)}
for nm in KEEP:
    ref["out_" + nm] = it.get_tensor(next(d["index"] for d in it.get_output_details() if d["name"] == nm)).astype(np.float32)
chk = sorted(set([o["y"] for o in ops[::6]] + [ops[-1]["y"]]))
for i in chk:
    a = it.get_tensor(inv[i])
    if a.ndim == 4: a = a.transpose(0, 3, 1, 2)
    ref[f"t{i}"] = a.astype(np.float32)
nr = write_st(os.path.join(out, f"blaze_{var}_ref.safetensors"), ref)
os.remove(tfl_path)
for nm in KEEP:
    v = ref["out_" + nm].reshape(-1)
    print(f"== ref {var} {nm} shape {list(ref['out_' + nm].shape)} first {np.round(v[:6], 4).tolist()}", flush=True)
print(f"== refs {var} {len(ref)} {nr/1e6:.1f} MB", flush=True)
