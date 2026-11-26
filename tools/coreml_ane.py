"""MoveNet MultiPose and the face landmark net -> Core ML (ANE path), from the addon's own spec + safetensors, so the
Core ML model is the same graph and weights the burn path runs. Dev tool (macOS).
  coreml_ane.py convert <mp dir> <face dir or -> <out dir>     build torch from the spec, parity vs the refs, convert
                                                               (mlprogram, fp16, iOS17), compute plan per op, time
                                                               every compute-unit setting, parity Core ML vs torch
  coreml_ane.py pack <mp dir> <face dir or -> <out dir>       the shipped files, reproducibly: movenet_mp, face_b1,
                                                               face_b4 .mlpackage (Manifest ids made deterministic),
                                                               each zipped (stored, sorted, fixed time); sha256 + bytes
  coreml_ane.py paced <model.mlpackage> <secs> <hz> [units] [face.mlpackage]
                                                               predict at hz for secs (contention test), the face
                                                               model too after each body frame if given (face_b4 =
                                                               4 people); READY first, progress every 5 s, PACED json
Licences: MoveNet (TF Hub / Kaggle Models) Apache-2.0; MediaPipe face landmarker Apache-2.0 (our weights review still
open, see face.rs); coremltools BSD-3-Clause; PyTorch BSD-3-Clause (dev only, not shipped).
Outputs stay in <out dir> (mlpackages, coreml.json); never commit weights or models.
"""
import json, os, struct, sys, time

import numpy as np


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in h.items():
            if k == "__metadata__":
                continue
            assert v["dtype"] == "F32", (k, v["dtype"])
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = np.frombuffer(f.read(b - a), np.float32).reshape(v["shape"]).copy()
    return out


def pct(v, q):
    v = sorted(v)
    return v[int(round((len(v) - 1) * q))]


def log(*a):
    print("==", time.strftime("%H:%M:%S"), *a, flush=True)


def build_torch(spec, W, kind):
    """The spec's op list as a torch Module (NCHW). kind 'movenet': input [1,3,S,S] in 0..255, outputs the six heads in
    decode order; 'face': input [N,3,256,256] in 0..255, outputs landmarks + presence logit."""
    import torch
    import torch.nn.functional as F

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ops = spec["ops"]
            self.p = torch.nn.ParameterDict()
            for k, v in W.items():
                self.p[k.replace(".", "_")] = torch.nn.Parameter(torch.from_numpy(v), requires_grad=False)
            pre = spec["pre"]
            mean = pre.get("mean", [0.0, 0.0, 0.0])
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.scale, self.sub = float(pre["scale"]), float(pre.get("sub", 0.0))
            if kind == "movenet":
                self.outs = [spec["heads"][h] for h in ["center", "kpt_heat", "kpt_regress", "kpt_offset", "box_scale", "box_offset"]]
            else:
                self.outs = list(spec["outputs"].values())

        def w(self, k):
            return self.p[k.replace(".", "_")]

        def forward(self, x):
            env = {0: (x - self.mean) * self.scale - self.sub}
            for o in self.ops:
                op = o["op"]
                if op == "conv":
                    a = env[o["x"]]
                    kh, kw = o["k"][2], o["k"][3]
                    s, d = o["stride"], o.get("dil", [1, 1])
                    if o.get("auto_pad") == "SAME_UPPER":
                        pads = []
                        for n, k, st, dd in ((a.shape[2], kh, s[0], d[0]), (a.shape[3], kw, s[1], d[1])):
                            out = -(-n // st)
                            t = max((out - 1) * st + (k - 1) * dd + 1 - n, 0)
                            pads.append((t // 2, t - t // 2))
                        (pt, pb), (pl, pr) = pads
                    elif kind == "blaze":
                        pt, pb, pl, pr = o.get("pads", [0, 0, 0, 0])  # blaze_export.py: [top, bottom, left, right]
                    else:
                        pt, pl, pb, pr = o.get("pads", [0, 0, 0, 0])
                    if pt or pb or pl or pr:
                        a = F.pad(a, (pl, pr, pt, pb))
                    b = self.w(o["b"]) if o.get("b") else None
                    y = F.conv2d(a, self.w(o["w"]), b, stride=tuple(s), dilation=tuple(d), groups=o.get("groups", 1))
                elif op == "clip":
                    y = torch.clamp(env[o["x"]], o.get("min", 0.0), o.get("max", 6.0))
                elif op == "relu":
                    y = F.relu(env[o["x"]])
                elif op == "sigmoid":
                    y = torch.sigmoid(env[o["x"]])
                elif op == "add":
                    y = env[o["a"]] + env[o["b"]]
                elif op == "pad":
                    t, b_, l, r = o["pads"]
                    y = F.pad(env[o["x"]], (l, r, t, b_))
                elif op == "resize2x":
                    y = F.interpolate(env[o["x"]], scale_factor=2.0, mode="bilinear", align_corners=False)
                elif op == "prelu":
                    y = F.prelu(env[o["x"]], self.w(o["a"]))
                elif op == "maxpool":
                    y = F.max_pool2d(env[o["x"]], tuple(o["k"]), tuple(o["stride"]))
                elif op == "padc":
                    y = F.pad(env[o["x"]], (0, 0, 0, 0, 0, o["c"]))
                else:
                    raise SystemExit(f"unknown op {op}")
                act = o.get("act")
                if act == "relu6":
                    y = torch.clamp(y, 0.0, 6.0)
                elif act == "relu":
                    y = F.relu(y)
                elif act not in (None, "none"):
                    raise SystemExit(f"unknown act {act}")
                env[o["y"]] = y
            return tuple(env[i] for i in self.outs)

    return Net().eval()


def err(a, b):
    a, b = np.asarray(a, np.float32).reshape(-1), np.asarray(b, np.float32).reshape(-1)
    m = float(np.abs(a - b).max())
    return {"max_abs": round(m, 5), "ref_max": round(float(np.abs(b).max()), 4), "rel": round(m / max(float(np.abs(b).max()), 1e-9), 5)}


def compute_plan(pkg_path, ct):
    """Per-op preferred device under CPU_AND_NE (MLComputePlan, macOS 14.4+ / coremltools 8)."""
    from coremltools.models.compute_plan import MLComputePlan
    m = ct.models.MLModel(pkg_path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    comp = m.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(path=comp, compute_units=ct.ComputeUnit.CPU_AND_NE)
    prog = plan.model_structure.program
    by, off = {}, {}
    cost = {}
    for fn in prog.functions.values():
        for op in fn.block.operations:
            if op.operator_name == "const":
                continue
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            dev = type(u.preferred_compute_device).__name__ if u is not None else "none"
            dev = dev.replace("ML", "").replace("ComputeDevice", "")
            by[dev] = by.get(dev, 0) + 1
            c = plan.get_estimated_cost_for_mlprogram_operation(op)
            w = c.weight if c is not None else 0.0
            cost[dev] = cost.get(dev, 0.0) + w
            if dev != "NeuralEngine":
                key = f"{op.operator_name}@{dev}"
                off[key] = off.get(key, 0) + 1
    return {"ops_by_device": by, "cost_share_by_device": {k: round(v, 4) for k, v in cost.items()}, "off_ane": off}


def time_model(pkg_path, ct, feed, units, n=200, warm=20):
    m = ct.models.MLModel(pkg_path, compute_units=getattr(ct.ComputeUnit, units))
    t = time.perf_counter()
    out = m.predict(feed)
    first = (time.perf_counter() - t) * 1000
    for _ in range(warm):
        m.predict(feed)
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        m.predict(feed)
        ms.append((time.perf_counter() - t) * 1000)
    return out, {"units": units, "first_ms": round(first, 1), "p50": round(pct(ms, 0.5), 3), "p90": round(pct(ms, 0.9), 3), "p99": round(pct(ms, 0.99), 3)}


def convert(mp, face, out):
    import torch
    import coremltools as ct

    os.makedirs(out, exist_ok=True)
    res = {"versions": {"torch": torch.__version__, "coremltools": ct.__version__, "numpy": np.__version__}}
    models = []
    # --- MoveNet
    spec = json.load(open(os.path.join(mp, "movenet_mp.spec.json")))
    W = read_st(os.path.join(mp, "movenet_mp.safetensors"))
    ref = read_st(os.path.join(mp, "ref.safetensors"))
    net = build_torch(spec, W, "movenet")
    x = torch.from_numpy(ref["input"]).permute(0, 3, 1, 2).contiguous()  # [1,256,256,3] u8 values -> NCHW
    with torch.no_grad():
        ys = net(x)
    names = ["center", "kpt_heat", "kpt_regress", "kpt_offset", "box_scale", "box_offset"]
    par = {}
    for nm, y in zip(names, ys):
        k = f"t{spec['heads'][nm]}"
        if k in ref:
            par[nm] = err(y.numpy(), ref[k])
    res["movenet_torch_vs_onnx_ref"] = par
    log("movenet torch vs ONNX ref", json.dumps(par))
    models.append(("movenet", net, x, names, [ys]))
    # --- face (optional)
    if face != "-":
        fspec = json.load(open(os.path.join(face, "face.spec.json")))
        fW = read_st(os.path.join(face, "face.safetensors"))
        fref = read_st(os.path.join(face, "face_ref.safetensors"))
        fnet = build_torch(fspec, fW, "face")
        fx = torch.from_numpy(fref["input_u8"]).permute(2, 0, 1)[None].contiguous()
        with torch.no_grad():
            fys = fnet(fx)
        fnames = list(fspec["outputs"].keys())
        fp = {nm: err(y.numpy(), fref["out_" + nm]) for nm, y in zip(fnames, fys)}
        res["face_torch_vs_tflite_ref"] = fp
        log("face torch vs TFLite ref", json.dumps(fp))
        models.append(("face", fnet, fx, fnames, [fys]))
        # the batched case the face path uses: one crop per person, 4 people
        fx4 = fx.repeat(4, 1, 1, 1)
        with torch.no_grad():
            fys4 = fnet(fx4)
        models.append(("face_b4", fnet, fx4, fnames, [fys4]))
    for name, mod, xin, onames, (yt,) in models:
        log(f"convert {name} input {list(xin.shape)}")
        tr = torch.jit.trace(mod, xin)
        ml = ct.convert(tr, convert_to="mlprogram", inputs=[ct.TensorType(name="x", shape=tuple(xin.shape))],
                        outputs=[ct.TensorType(name=n.replace("/", "_").replace(":", "_")) for n in onames],
                        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17)
        ml.author = "Partii pose (dev conversion; MoveNet Apache-2.0 / MediaPipe Apache-2.0)"
        pkg = os.path.join(out, f"{name}.mlpackage")
        ml.save(pkg)
        r = {"input": list(xin.shape)}
        if sys.platform != "darwin":
            # Linux (CI): conversion only; plan, timing and Core ML parity need macOS
            res[name] = r
            log(name, "saved (no Core ML runtime here)")
            continue
        try:
            r["plan"] = compute_plan(pkg, ct)
        except Exception as e:  # noqa: BLE001
            r["plan"] = f"error {type(e).__name__}: {e}"
        log(name, "plan", json.dumps(r["plan"]))
        feed = {"x": xin.numpy().astype(np.float32)}
        r["timing"], r["parity_vs_torch"] = [], {}
        for units in ["CPU_AND_NE", "CPU_ONLY", "CPU_AND_GPU", "ALL"]:
            try:
                o, tm = time_model(pkg, ct, feed, units)
                r["timing"].append(tm)
                outs = [o[n.replace("/", "_").replace(":", "_")] for n in onames]
                r["parity_vs_torch"][units] = {n: err(a, b.numpy()) for n, a, b in zip(onames, outs, yt)}
                log(name, units, json.dumps(tm), json.dumps(r["parity_vs_torch"][units]))
            except Exception as e:  # noqa: BLE001
                r["timing"].append({"units": units, "error": f"{type(e).__name__}: {e}"})
                log(name, units, "error", e)
        if name == "movenet":
            # decode-level check: the centre peak (the person) and its heat value, CPU_AND_NE vs torch
            o, _ = time_model(pkg, ct, feed, "CPU_AND_NE", n=1, warm=0)
            c_ml, c_t = o["center"].reshape(-1), yt[0].numpy().reshape(-1)
            r["center_peak"] = {"torch": int(c_t.argmax()), "ane": int(c_ml.argmax()), "torch_v": round(float(c_t.max()), 4), "ane_v": round(float(c_ml.max()), 4)}
        res[name] = r
    json.dump(res, open(os.path.join(out, "coreml.json"), "w"), indent=1)
    log("wrote", os.path.join(out, "coreml.json"))


def paced(pkg, secs, hz, units="CPU_AND_NE", face_pkg=None):
    import coremltools as ct
    rng = np.random.default_rng(1)
    def load(p):
        m = ct.models.MLModel(p, compute_units=getattr(ct.ComputeUnit, units))
        shp = [int(d) for d in m.get_spec().description.input[0].type.multiArrayType.shape]
        return m, {"x": rng.uniform(0, 255, shp).astype(np.float32)}, shp
    m, feed, _ = load(pkg)
    fm, ffeed, fshp = load(face_pkg) if face_pkg else (None, None, [0])
    for _ in range(20):
        m.predict(feed)
        if fm: fm.predict(ffeed)
    print(f"READY hz {hz} units {units} faces {fshp[0]} secs {secs}", flush=True)
    period = 1.0 / hz
    # PACE: "sleep" = sleep to 2 ms before each tick then spin (the old way); "spin" = spin only (one core busy, no
    # timer); "hybrid" (default) = sleep only while more than `guard` ms remain, then spin. Under a background-QoS
    # policy (taskpolicy -b) timer leeway makes a sleep overshoot by tens of ms, so the old way missed ~40% of ticks.
    mode = os.environ.get("PACE", "hybrid")
    guard = {"sleep": 0.002, "spin": 1e9, "hybrid": 0.012}[mode]
    over = []
    t0 = time.perf_counter()
    nxt, ms, win, late, lp = t0, [], [], 0, t0
    while time.perf_counter() - t0 < secs:
        now = time.perf_counter()
        if now < nxt:
            if nxt - now > guard:
                want = nxt - now - guard
                ts = time.perf_counter()
                time.sleep(want)
                over.append((time.perf_counter() - ts - want) * 1000)
            while time.perf_counter() < nxt:
                pass
        elif now > nxt + period:
            late += 1
            nxt = now
        nxt += period
        t = time.perf_counter()
        m.predict(feed)
        if fm: fm.predict(ffeed)
        d = (time.perf_counter() - t) * 1000
        ms.append(d)
        win.append(d)
        if time.perf_counter() - lp >= 5:
            print(f"progress: t {time.perf_counter() - t0:.0f} s ane ms p50 {pct(win, 0.5):.2f} p99 {pct(win, 0.99):.2f} n {len(win)}", flush=True)
            win, lp = [], time.perf_counter()
    el = time.perf_counter() - t0
    print("PACED " + json.dumps({"hz": hz, "units": units, "faces": fshp[0], "fps": round(len(ms) / el, 2), "late": late, "pace": mode,
                                 "sleep_overshoot_ms": {"n": len(over), "p50": round(pct(over, 0.5), 2) if over else None, "p99": round(pct(over, 0.99), 2) if over else None, "max": round(max(over), 2) if over else None},
                                 "s": {"tag": "ane", "n": len(ms), "total_p50": round(pct(ms, 0.5), 3), "total_p90": round(pct(ms, 0.9), 3), "total_p99": round(pct(ms, 0.99), 3)}}), flush=True)


def to_mlpackage(mod, xin, onames, ct, torch, pkg, inputs=None):
    tr = torch.jit.trace(mod, xin)
    ml = ct.convert(tr, convert_to="mlprogram", inputs=inputs or [ct.TensorType(name="x", shape=tuple(xin.shape))],
                    outputs=[ct.TensorType(name=n.replace("/", "_").replace(":", "_")) for n in onames],
                    compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17)
    ml.author = "Partii Games (MoveNet; MediaPipe face landmarker; BlazePose GHUM 3D: all Apache-2.0, Google)"
    ml.save(pkg)
    deterministic(pkg)


def deterministic(pkg):
    """Same inputs, same bytes: the spec written with deterministic protobuf serialisation, Manifest ids from paths."""
    # protobuf maps (metadata, function attributes) serialise in hash order: write the spec deterministically
    from coremltools.proto import Model_pb2
    mm = os.path.join(pkg, "Data", "com.apple.CoreML", "model.mlmodel")
    pb = Model_pb2.Model()
    pb.ParseFromString(open(mm, "rb").read())
    open(mm, "wb").write(pb.SerializeToString(deterministic=True))
    # Manifest.json names its items by random UUIDs: make them a function of the item path, so the same weights give
    # the same bytes
    import uuid
    mp = os.path.join(pkg, "Manifest.json")
    man = json.load(open(mp))
    ids = {}
    items = {}
    for k, v in man["itemInfoEntries"].items():
        nk = str(uuid.uuid5(uuid.NAMESPACE_URL, "body-tracking/" + v["path"])).upper()
        ids[k] = nk
        items[nk] = v
    man["itemInfoEntries"] = dict(sorted(items.items()))
    man["rootModelIdentifier"] = ids[man["rootModelIdentifier"]]
    json.dump(man, open(mp, "w"), indent=2, sort_keys=True)


def zip_dir(d, zpath):
    import zipfile, hashlib
    base = os.path.dirname(d)
    files = []
    for root, _, fs in os.walk(d):
        for f in fs:
            files.append(os.path.relpath(os.path.join(root, f), base))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for rel in sorted(files):
            zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            zi.external_attr = 0o644 << 16
            z.writestr(zi, open(os.path.join(base, rel), "rb").read())
    b = open(zpath, "rb").read()
    return hashlib.sha256(b).hexdigest(), len(b)


def nhwc4(net, torch):
    """v2 crop models: input [B, 256, 256, 4] float BGRA 0..255 (the vImage crops widened to float); the channel pick
    (BGR -> RGB, alpha dropped) is a fixed 1x1 conv after the NCHW transpose, so it runs on the ANE with the net."""
    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            w = torch.zeros(3, 4, 1, 1)
            w[0, 2] = w[1, 1] = w[2, 0] = 1.0
            self.register_buffer("pick", w)

        def forward(self, x):
            return self.net(torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), self.pick))
    return Wrap().eval()


def pack_v2(mp, face, out, res):
    """v2 packages: movenet_mp_v2 (image input "image", RGB, 256 x 256: Core ML takes the letterboxed BGRA pixel buffer),
    face_v2 / blaze_<v>_v2 (input "x" [B, 256, 256, 4] float BGRA; see CROPS for the batch packaging). With PLAN also
    the compute plan and ANE ms of each, plus the enumerated-shape and multifunction alternatives (not shipped)."""
    import torch
    import coremltools as ct
    heads = ["center", "kpt_heat", "kpt_regress", "kpt_offset", "box_scale", "box_offset"]
    spec = json.load(open(os.path.join(mp, "movenet_mp.spec.json")))
    net = build_torch(spec, read_st(os.path.join(mp, "movenet_mp.safetensors")), "movenet")
    g = torch.Generator().manual_seed(0)
    jobs = [("movenet_mp_v2", net, torch.rand(1, 3, 256, 256, generator=g) * 255, heads,
             [ct.ImageType(name="image", shape=(1, 3, 256, 256), color_layout=ct.colorlayout.RGB, scale=1.0)])]
    crops = []
    if face != "-":
        fspec = json.load(open(os.path.join(face, "face.spec.json")))
        crops.append(("face_v2", build_torch(fspec, read_st(os.path.join(face, "face.safetensors")), "face"), list(fspec["outputs"].keys())))
    blaze = os.environ.get("BLAZE_DIR")
    if blaze:
        for var in os.environ.get("BLAZE_VARIANTS", "lite").split():
            bspec = json.load(open(os.path.join(blaze, f"blaze_{var}.spec.json")))
            crops.append((f"blaze_{var}_v2", build_torch(bspec, read_st(os.path.join(blaze, f"blaze_{var}.safetensors")), "blaze"), list(bspec["outputs"].keys())))
    enum = ct.EnumeratedShapes(shapes=[[1, 256, 256, 4], [4, 256, 256, 4]], default=[4, 256, 256, 4])
    # CROPS: "fixed" (shipped: one fixed-shape package per batch, _b1 / _b4; enumerated shapes ran about 2x slower on the
    # ANE), "enum" (one package, batches 1 and 4), or both. PLAN adds the comparisons that are not shipped.
    kinds = os.environ.get("CROPS", "mf").split(",")
    if "mf" in kinds and "fixed" not in kinds:
        kinds.append("fixed")  # the multifunction package is built from the fixed ones
    # LAYOUT: "nchw3" (shipped: float NCHW RGB, filled by our sampler) or "nhwc4" (float BGRA, for a vImage warp; measured
    # slower on the ANE and not shipped)
    layout = os.environ.get("LAYOUT", "nchw3")
    for name, n, on in crops:
        if layout == "nhwc4":
            w = nhwc4(n, torch)
            x = torch.rand(4, 256, 256, 4, generator=g) * 255
            # the wrapper must equal the plain net on the same pixels
            with torch.no_grad():
                a = w(x)
                b = n(x[..., [2, 1, 0]].permute(0, 3, 1, 2).contiguous())
            log("parity nhwc4-wrapper", name, json.dumps([err(p.numpy(), q.numpy()) for p, q in zip(a, b)]))
            shp = lambda bb: (bb, 256, 256, 4)
        else:
            w = n
            x = torch.rand(4, 3, 256, 256, generator=g) * 255
            shp = lambda bb: (bb, 3, 256, 256)
        enum = ct.EnumeratedShapes(shapes=[list(shp(1)), list(shp(4))], default=list(shp(4)))
        if "fixed" in kinds:
            # "mf": these two are folded into one multifunction package below and not shipped themselves
            jobs.append((name + "_b1", w, x[:1].clone(), on, [ct.TensorType(name="x", shape=shp(1))]))
            jobs.append((name + "_b4", w, x, on, [ct.TensorType(name="x", shape=shp(4))]))
        if "enum" in kinds:
            jobs.append((name, w, x, on, [ct.TensorType(name="x", shape=enum)]))
        elif os.environ.get("PLAN"):
            jobs.append((name + "_enum_cmp", w, x, on, [ct.TensorType(name="x", shape=enum)]))
    for name, mod, x, on, inputs in jobs:
        pkg = os.path.join(out, f"{name}.mlpackage")
        if os.path.exists(pkg):
            import shutil; shutil.rmtree(pkg)
        to_mlpackage(mod, x, on, ct, torch, pkg, inputs)
        if not name.endswith("_cmp") and not ("mf" in kinds and (name.endswith("_b1") or name.endswith("_b4"))):
            sha, nb = zip_dir(pkg, pkg + ".zip")
            res[name + ".mlpackage.zip"] = {"sha256": sha, "bytes": nb}
            log("pack", name, sha, nb)
        if os.environ.get("PLAN"):
            try:
                log("plan", name, json.dumps(compute_plan(pkg, ct)))
                if name.startswith("movenet"):
                    from PIL import Image
                    feeds = {"1": {"image": Image.fromarray((np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8))}}
                else:
                    bs = (1,) if name.endswith("_b1") else (4,) if name.endswith("_b4") else (1, 4)
                    feeds = {str(b): {"x": (np.random.default_rng(0).random(tuple(shp(b))) * 255).astype(np.float32)} for b in bs}
                for b, feed in feeds.items():
                    log("time", name, "batch", b, json.dumps(time_model(pkg, ct, feed, "CPU_AND_NE", n=150, warm=15)[1]))
            except Exception as e:  # the plan is a report, not part of the shipped bytes
                log("plan", name, "failed", repr(e)[:300])
    if "mf" in kinds:
        # one package per crop model with two functions, b1 and b4 (fixed shapes; iOS 18 / macOS 15): the weights are
        # stored once, and each function runs at the fixed-shape speed (enumerated shapes were ~2x slower on the ANE)
        for name, _, _ in crops:
            d = ct.utils.MultiFunctionDescriptor()
            d.add_function(os.path.join(out, f"{name}_b1.mlpackage"), src_function_name="main", target_function_name="b1")
            d.add_function(os.path.join(out, f"{name}_b4.mlpackage"), src_function_name="main", target_function_name="b4")
            d.default_function_name = "b4"
            mf = os.path.join(out, f"{name}.mlpackage")
            if os.path.exists(mf):
                import shutil; shutil.rmtree(mf)
            ct.utils.save_multifunction(d, mf)
            deterministic(mf)
            sha, nb = zip_dir(mf, mf + ".zip")
            res[name + ".mlpackage.zip"] = {"sha256": sha, "bytes": nb}
            log("pack", name, "(multifunction b1 b4)", sha, nb)
            # BlazePose: the Core ML package (b1, on the ANE) against the TFLite interpreter's outputs on the export's
            # reference crop: landmark x/y in crop px, world joints in mm
            refp = os.path.join(blaze or "", name.replace("_v2", "") + "_ref.safetensors")
            if blaze and name.startswith("blaze_") and os.path.exists(refp):
                ref = read_st(refp)
                x8 = ref["input_u8"].astype(np.float32)
                if layout == "nhwc4":   # BGRA
                    feed = {"x": np.concatenate([x8[..., [2, 1, 0]], np.full(x8.shape[:2] + (1,), 255.0, np.float32)], -1)[None]}
                else:                   # NCHW RGB
                    feed = {"x": np.ascontiguousarray(x8.transpose(2, 0, 1)[None])}
                m = ct.models.MLModel(mf, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name="b1")
                o = m.predict(feed)
                for nm in o:
                    if "out_" + nm not in ref:
                        continue
                    a_, r_ = np.asarray(o[nm], np.float32).reshape(-1), ref["out_" + nm].reshape(-1)
                    if a_.size == 195:      # 39 x (x, y, z, visibility, presence): x and y in crop px
                        d = np.abs(a_.reshape(39, 5)[:, :2] - r_.reshape(39, 5)[:, :2]).reshape(-1); unit = "px"
                    elif a_.size == 117:    # 39 x (x, y, z) world metres -> mm
                        d = np.abs(a_ - r_) * 1000.0; unit = "mm"
                    else:
                        d = np.abs(a_ - r_); unit = "abs"
                    log("parity coreml-vs-tflite", name, nm, unit, json.dumps({"p50": round(float(np.median(d)), 4), "p90": round(float(np.quantile(d, 0.9)), 4), "max": round(float(d.max()), 4)}))
            if os.environ.get("PLAN"):
                for fn, b in (("b1", 1), ("b4", 4)):
                    m = ct.models.MLModel(mf, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn)
                    feed = {"x": (np.random.default_rng(0).random(tuple(shp(b))) * 255).astype(np.float32)}
                    for _ in range(15):
                        m.predict(feed)
                    ms = []
                    for _ in range(150):
                        t = time.perf_counter(); m.predict(feed); ms.append((time.perf_counter() - t) * 1000)
                    log("time", name, fn, json.dumps({"p50": round(pct(ms, 0.5), 3), "p90": round(pct(ms, 0.9), 3), "p99": round(pct(ms, 0.99), 3)}))


def pack(mp, face, out):
    import torch
    import coremltools as ct
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(mp, "movenet_mp.spec.json")))
    net = build_torch(spec, read_st(os.path.join(mp, "movenet_mp.safetensors")), "movenet")
    jobs = [("movenet_mp", net, torch.zeros(1, 3, 256, 256), ["center", "kpt_heat", "kpt_regress", "kpt_offset", "box_scale", "box_offset"])]
    if face != "-":
        fspec = json.load(open(os.path.join(face, "face.spec.json")))
        fnet = build_torch(fspec, read_st(os.path.join(face, "face.safetensors")), "face")
        fn = list(fspec["outputs"].keys())
        jobs += [("face_b1", fnet, torch.zeros(1, 3, 256, 256), fn), ("face_b4", fnet, torch.zeros(4, 3, 256, 256), fn)]
    blaze = os.environ.get("BLAZE_DIR")
    if blaze:
        for var in os.environ.get("BLAZE_VARIANTS", "lite").split():
            bspec = json.load(open(os.path.join(blaze, f"blaze_{var}.spec.json")))
            bnet = build_torch(bspec, read_st(os.path.join(blaze, f"blaze_{var}.safetensors")), "blaze")
            refp = os.path.join(blaze, f"blaze_{var}_ref.safetensors")
            if os.path.exists(refp):
                ref = read_st(refp)
                with torch.no_grad():
                    o = bnet(torch.from_numpy(ref["input_u8"]).permute(2, 0, 1)[None].contiguous())
                for nm, t in zip(bspec["outputs"].keys(), o):
                    log("parity torch-vs-tflite blaze", var, nm, "max abs", err(t.numpy().reshape(-1), ref["out_" + nm].reshape(-1)))
            bn = list(bspec["outputs"].keys())
            jobs += [(f"blaze_{var}_b1", bnet, torch.zeros(1, 3, 256, 256), bn), (f"blaze_{var}_b4", bnet, torch.zeros(4, 3, 256, 256), bn)]
    res = {}
    if os.environ.get("V2"):
        jobs = [] if os.environ.get("V2") == "only" else jobs
        pack_v2(mp, face, out, res)
    for name, mod, x, on in jobs:
        # a non-trivial trace input (a zero image would trace the same graph; this keeps the trace honest)
        x = torch.rand(x.shape, generator=torch.Generator().manual_seed(0)) * 255
        pkg = os.path.join(out, f"{name}.mlpackage")
        if os.path.exists(pkg):
            import shutil; shutil.rmtree(pkg)
        to_mlpackage(mod, x, on, ct, torch, pkg)
        sha, n = zip_dir(pkg, pkg + ".zip")
        res[name + ".mlpackage.zip"] = {"sha256": sha, "bytes": n}
        log("pack", name, sha, n)
        if os.environ.get("PLAN"):
            try:
                log("plan", name, json.dumps(compute_plan(pkg, ct)))
                feed = {"x": (np.random.default_rng(0).random(tuple(x.shape)) * 255).astype(np.float32)}
                for u in ("CPU_AND_NE", "CPU_ONLY", "CPU_AND_GPU"):
                    log("time", name, u, json.dumps(time_model(pkg, ct, feed, u, n=100, warm=10)[1]))
            except Exception as e:  # the plan is a report, not part of the shipped bytes
                log("plan", name, "failed", repr(e)[:200])
    json.dump(res, open(os.path.join(out, "pack.json"), "w"), indent=1)


def abab(rounds, n, pkgs):
    """ANE ms of multifunction crop packages (functions b1, b4), interleaved: every round runs every package and batch
    in turn (n timed predictions after 10 warm-up each), with load1 and the top CPU process per round."""
    import coremltools as ct
    import subprocess
    models = []
    for p in pkgs:
        nm = os.path.basename(p).replace(".mlpackage", "")
        for fn, b in (("b1", 1), ("b4", 4)):
            t = time.perf_counter()
            m = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn)
            spec_in = [b, 3, 256, 256]   # the shipped crop layout (NCHW RGB); a multifunction spec keeps inputs per function
            feed = {"x": (np.random.default_rng(0).random(tuple(spec_in)) * 255).astype(np.float32)}
            m.predict(feed)
            log("load", nm, fn, "shape", list(spec_in), "ms", round((time.perf_counter() - t) * 1000))
            models.append((nm, fn, m, feed))
    allms = {}
    for r in range(rounds):
        load = os.getloadavg()[0]
        top = subprocess.run(["ps", "-Ao", "pcpu=,comm=", "-r"], capture_output=True, text=True).stdout.splitlines()[:1]
        for nm, fn, m, feed in models:
            for _ in range(10):
                m.predict(feed)
            ms = []
            for _ in range(n):
                t = time.perf_counter(); m.predict(feed); ms.append((time.perf_counter() - t) * 1000)
            allms.setdefault((nm, fn), []).extend(ms)
            log("ABAB", f"r{r}", nm, fn, json.dumps({"p50": round(pct(ms, 0.5), 3), "p90": round(pct(ms, 0.9), 3)}), "load1", round(load, 2), "top", (top[0].strip()[:60] if top else ""))
    for (nm, fn), ms in allms.items():
        log("SUMMARY", nm, fn, json.dumps({"n": len(ms), "p50": round(pct(ms, 0.5), 3), "p90": round(pct(ms, 0.9), 3), "p99": round(pct(ms, 0.99), 3)}))


if __name__ == "__main__":
    if sys.argv[1] == "abab":
        abab(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
        sys.exit(0)
    if sys.argv[1] == "convert":
        convert(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "paced":
        paced(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "CPU_AND_NE",
              sys.argv[6] if len(sys.argv) > 6 else None)
    else:
        raise SystemExit(__doc__)
