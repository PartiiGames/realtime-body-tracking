"""MoveNet tflite -> onnx with tf2onnx; ops census; ORT vs TFLite parity on random input. Usage: convert.py <cache> <out>"""
import collections, hashlib, io, json, os, subprocess, sys, tarfile, urllib.request
import numpy as np
CACHE, OUT = sys.argv[1], sys.argv[2]
SRC = {"movenet-multipose": "https://www.kaggle.com/api/v1/models/google/movenet/tfLite/multipose-lightning-tflite-float16/1/download",
       "movenet-lightning": "https://www.kaggle.com/api/v1/models/google/movenet/tfLite/singlepose-lightning-tflite-float16/1/download"}
res = {}
for name, url in SRC.items():
    p = os.path.join(CACHE, name + ".tgz")
    if not os.path.exists(p):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pose-bench/0.1"}), timeout=120)
        open(p + ".part", "wb").write(r.read()); os.replace(p + ".part", p)
    with tarfile.open(p) as t:
        m = [x for x in t.getmembers() if x.name.endswith(".tflite")][0]; data = t.extractfile(m).read()
    tfl = os.path.join(CACHE, name + ".tflite"); open(tfl, "wb").write(data)
    onx = os.path.join(OUT, name + ".onnx")
    print(f"== {name}: tflite {len(data)/1e6:.2f} MB sha256 {hashlib.sha256(data).hexdigest()}", flush=True)
    cp = subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", tfl, "--output", onx, "--opset", "17"], capture_output=True, text=True, timeout=900)
    print(cp.stdout[-1500:], cp.stderr[-3000:], flush=True)
    if cp.returncode: res[name] = {"error": "tf2onnx failed"}; continue
    import onnx, onnxruntime as ort
    import tensorflow as tf
    mo = onnx.load(onx)
    ops = collections.Counter(n.op_type for n in mo.graph.node)
    shp = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
    io_ = {"in": [(i.name, shp(i), i.type.tensor_type.elem_type) for i in mo.graph.input], "out": [(o.name, shp(o)) for o in mo.graph.output]}
    # parity
    it = tf.lite.Interpreter(model_path=tfl); d = it.get_input_details()[0]
    shape = [1, 256, 256, 3] if "multipose" in name else list(d["shape"])
    if list(d["shape"]) != shape: it.resize_tensor_input(d["index"], shape)
    it.allocate_tensors()
    x = (np.random.RandomState(0).rand(*shape) * 255).astype(d["dtype"])
    it.set_tensor(d["index"], x); it.invoke(); ref = it.get_tensor(it.get_output_details()[0]["index"])
    so = ort.InferenceSession(onx, providers=["CPUExecutionProvider"])
    got = so.run(None, {so.get_inputs()[0].name: x})[0]
    diff = float(np.abs(got - ref).max()) if got.shape == ref.shape else None
    res[name] = {"ops": dict(ops.most_common()), "nodes": sum(ops.values()), "io": io_, "parity_maxabs": diff, "out_shape": list(ref.shape),
                 "onnx_sha256": hashlib.sha256(open(onx, "rb").read()).hexdigest()}
    print(json.dumps(res[name], indent=0)[:3000], flush=True)
json.dump(res, open(os.path.join(OUT, "convert.json"), "w"), indent=1)
