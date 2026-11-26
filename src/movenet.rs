//! MoveNet MultiPose Lightning (Apache-2.0, Google) on burn 0.22.1: a tiny interpreter over the op list exported from
//! the converted graph (tools/export.py), up to the six CenterNet heads; decode.rs turns them into people.
//! One forward = one readback (all heads packed into one tensor). Works on any burn Device (flex CPU, wgpu).
use crate::decode::{self, Heads, OUT};
use crate::st::St;
use burn::tensor::module::{conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, FloatDType, Tensor, TensorData, activation};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SIZE: usize = 256;
const HEAD_ORDER: [&str; 6] = ["center", "kpt_heat", "kpt_regress", "kpt_offset", "box_scale", "box_offset"];

/// Tensor ops issued per forward (the dispatch counter; on wgpu the fused kernel count is lower, see the benchmark logs).
pub static OPS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
enum Op {
    Conv { x: usize, y: usize, w: String, b: Option<String>, k: [usize; 4], stride: [usize; 2], dil: [usize; 2], groups: usize, same: bool, pads: [usize; 4] },
    Clip { x: usize, y: usize, min: f32, max: f32 },
    Relu { x: usize, y: usize },
    Sigmoid { x: usize, y: usize },
    Add { a: usize, b: usize, y: usize },
    Resize2x { x: usize, y: usize },
}

/// Activation layout. Nchw: burn's conv2d everywhere. Nhwc: 1x1 convs as one matmul [H*W, Cin] x [Cin, Cout]
/// (the shared fmm/qmm kernels, no im2col, no layout copy); depthwise/stem convs and resizes go through NCHW
/// permutes until the NHWC depthwise kernel lands. Heads come back [H, W, C]; decode reads either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Nchw,
    Nhwc,
}

pub struct MoveNet {
    ops: Vec<Op>,
    layout: Layout,
    /// NHWC depthwise 3x3 (+ bias + the clip after it) as one WGSL dispatch (wgpu device, kernel switch on)
    dw_gpu: bool,
    /// 1x1 weights as [Cin, Cout] (Nhwc only)
    wmat: HashMap<String, Tensor<2>>,
    w: HashMap<String, Tensor<4>>,
    b: HashMap<String, Tensor<1>>,
    mean: [f32; 3],
    scale: f32,
    sub: f32,
    heads: [usize; 6],
    last_use: HashMap<usize, usize>,
    dev: Device,
    /// f16 weights and activations (the heads are cast back to f32 for the one readback)
    half: bool,
    /// the last `run`'s stages, ms: [preprocess + upload, forward (graph recording), readback wait, decode]
    stages: std::sync::Mutex<[f32; 4]>,
}

/// One forward's packed heads on the device, not yet read back (`MoveNet::launch`).
pub struct Launched {
    all: Tensor<1>,
    lens: Vec<usize>,
    hw: [usize; 2],
}

impl Launched {
    /// The readback: an owned future (Send + 'static), so another thread or a later frame can wait on it.
    pub fn read(self) -> (impl std::future::Future<Output = Result<Vec<f32>, String>> + Send + 'static, ReadShape) {
        let shape = ReadShape { lens: self.lens, hw: self.hw };
        let all = self.all;
        (async move {
            let d = all.into_data_async().await.map_err(|e| format!("readback: {e:?}"))?;
            d.try_into_vec::<f32>().map_err(|e| format!("readback: {e:?}"))
        }, shape)
    }
}

/// Where each head sits in the packed readback.
#[derive(Clone, Debug)]
pub struct ReadShape {
    lens: Vec<usize>,
    hw: [usize; 2],
}

/// An activation: 4D, or (NHWC only) 2D [N*H*W, C] with its 4D shape, between 1x1 convs.
#[derive(Clone)]
enum Act {
    T4(Tensor<4>),
    T2(Tensor<2>, [usize; 4]),
}

impl Act {
    fn t4(&self) -> Tensor<4> {
        match self {
            Act::T4(t) => t.clone(),
            Act::T2(t, s) => t.clone().reshape(*s),
        }
    }
    fn into_t4(self) -> Tensor<4> {
        match self {
            Act::T4(t) => t,
            Act::T2(t, s) => t.reshape(s),
        }
    }
    fn into_t2(self) -> (Tensor<2>, [usize; 4]) {
        match self {
            Act::T2(t, s) => (t, s),
            Act::T4(t) => {
                let s = t.dims();
                (t.reshape([s[0] * s[1] * s[2], s[3]]), s)
            }
        }
    }
    fn map(self, f4: impl FnOnce(Tensor<4>) -> Tensor<4>, f2: impl FnOnce(Tensor<2>) -> Tensor<2>) -> Act {
        match self {
            Act::T4(t) => Act::T4(f4(t)),
            Act::T2(t, s) => Act::T2(f2(t), s),
        }
    }
}

fn u(v: &serde_json::Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}
fn arr<const N: usize>(v: &serde_json::Value) -> [usize; N] {
    let mut a = [0; N];
    for (i, x) in v.as_array().into_iter().flatten().enumerate().take(N) {
        a[i] = u(x);
    }
    a
}

#[cfg(feature = "vendor-kernels")]
fn dw_gpu_wanted(dev: &Device, dw: Option<bool>) -> bool {
    // per model: the caller's choice, else the process switch (on in wasm; natively opt-in, see burn_cubecl::kernel::dwconv_wgsl::wanted)
    dw.unwrap_or_else(burn_cubecl::kernel::dwconv_wgsl::wanted) && format!("{dev:?}").to_lowercase().contains("wgpu")
}
#[cfg(not(feature = "vendor-kernels"))]
fn dw_gpu_wanted(_: &Device, _: Option<bool>) -> bool {
    false
}

/// SAME_UPPER: total = max((ceil(n/s)-1)*s + (k-1)*d + 1 - n, 0); begin = total/2, the extra one at the end.
fn same_upper(n: usize, k: usize, s: usize, d: usize) -> (usize, usize) {
    let out = n.div_ceil(s);
    let t = ((out - 1) * s + (k - 1) * d + 1).saturating_sub(n);
    (t / 2, t - t / 2)
}

impl MoveNet {
    pub fn load(spec_json: &str, weights: &[u8], dev: &Device) -> Result<Self, String> {
        Self::load_with(spec_json, weights, dev, Layout::Nchw)
    }

    pub fn load_with(spec_json: &str, weights: &[u8], dev: &Device, layout: Layout) -> Result<Self, String> {
        Self::load_full(spec_json, weights, dev, layout, false, None)
    }

    /// `half`: f16 weights and activations (GPU only; the depthwise WGSL kernel is f32-only, so it is off then).
    /// `dw`: the NHWC depthwise WGSL kernel for THIS model (Some), or the process switch (None).
    pub fn load_full(spec_json: &str, weights: &[u8], dev: &Device, layout: Layout, half: bool, dw: Option<bool>) -> Result<Self, String> {
        let h4 = |t: Tensor<4>| if half { t.cast(FloatDType::F16) } else { t };
        let h2 = |t: Tensor<2>| if half { t.cast(FloatDType::F16) } else { t };
        let h1 = |t: Tensor<1>| if half { t.cast(FloatDType::F16) } else { t };
        let spec: serde_json::Value = serde_json::from_str(spec_json).map_err(|e| format!("spec: {e}"))?;
        let st = St::parse(weights)?;
        let mut ops = Vec::new();
        for o in spec["ops"].as_array().ok_or("spec: ops")? {
            let (x, y) = (u(&o["x"]), u(&o["y"]));
            ops.push(match o["op"].as_str().unwrap_or("") {
                "conv" => Op::Conv {
                    x, y,
                    w: o["w"].as_str().ok_or("conv w")?.to_string(),
                    b: o["b"].as_str().map(str::to_string),
                    k: arr(&o["k"]), stride: arr(&o["stride"]), dil: arr(&o["dil"]), groups: u(&o["groups"]).max(1),
                    same: o["auto_pad"] == "SAME_UPPER", pads: arr(&o["pads"]),
                },
                "clip" => Op::Clip { x, y, min: o["min"].as_f64().unwrap_or(0.0) as f32, max: o["max"].as_f64().unwrap_or(6.0) as f32 },
                "relu" => Op::Relu { x, y },
                "sigmoid" => Op::Sigmoid { x, y },
                "add" => Op::Add { a: u(&o["a"]), b: u(&o["b"]), y },
                "resize2x" => Op::Resize2x { x, y },
                other => return Err(format!("spec: unknown op {other}")),
            });
        }
        let (mut w, mut b, mut wmat) = (HashMap::new(), HashMap::new(), HashMap::new());
        for op in &ops {
            if let Op::Conv { w: wn, b: bn, k, stride, groups, .. } = op {
                let (shape, data) = st.tensors.get(wn).ok_or_else(|| format!("weights: missing {wn}"))?;
                if shape.as_slice() != k {
                    return Err(format!("weights: {wn} shape {shape:?} != spec {k:?}"));
                }
                // NHWC: a 1x1 conv with stride 1 and groups 1 runs as a matmul and needs only the [Cin, Cout] copy
                // (keeping the 4D one too cost +40 MB peak on Metal)
                let as_matmul = layout == Layout::Nhwc && k[2] == 1 && k[3] == 1 && *stride == [1, 1] && *groups == 1;
                if !as_matmul {
                    w.insert(wn.clone(), h4(Tensor::<4>::from_data(TensorData::new(data.clone(), shape.clone()), dev)));
                }
                if as_matmul {
                    // [Cout, Cin, 1, 1] -> [Cin, Cout], contiguous
                    let (co, ci) = (k[0], k[1]);
                    let mut t = vec![0f32; co * ci];
                    for o in 0..co {
                        for i in 0..ci {
                            t[i * co + o] = data[o * ci + i];
                        }
                    }
                    wmat.insert(wn.clone(), h2(Tensor::<2>::from_data(TensorData::new(t, vec![ci, co]), dev)));
                }
                if let Some(bn) = bn {
                    let (s, d) = st.tensors.get(bn).ok_or_else(|| format!("weights: missing {bn}"))?;
                    b.insert(bn.clone(), h1(Tensor::<1>::from_data(TensorData::new(d.clone(), s.clone()), dev)));
                }
            }
        }
        let pre = &spec["pre"];
        let mv: Vec<f32> = pre["mean"].as_array().ok_or("pre.mean")?.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        let mut heads = [0; 6];
        for (i, h) in HEAD_ORDER.iter().enumerate() {
            heads[i] = u(spec["heads"].get(*h).ok_or_else(|| format!("spec: head {h}"))?);
        }
        // free each intermediate after its last reader (memory: the 128x128x144 maps are 9 MB each)
        let mut last_use = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            let ins: Vec<usize> = match op {
                Op::Add { a, b, .. } => vec![*a, *b],
                Op::Conv { x, .. } | Op::Clip { x, .. } | Op::Relu { x, .. } | Op::Sigmoid { x, .. } | Op::Resize2x { x, .. } => vec![*x],
            };
            for t in ins {
                last_use.insert(t, i);
            }
        }
        for h in heads {
            last_use.insert(h, usize::MAX);
        }
        Ok(MoveNet {
            dw_gpu: layout == Layout::Nhwc && !half && dw_gpu_wanted(dev, dw),
            half,
            stages: std::sync::Mutex::new([0.0; 4]),
            ops, layout, wmat, w, b, mean: [mv[0], mv[1], mv[2]],
            scale: pre["scale"].as_f64().unwrap_or(1.0) as f32, sub: pre["sub"].as_f64().unwrap_or(0.0) as f32,
            heads, last_use, dev: dev.clone(),
        })
    }

    /// RGB u8 HWC square image (side a multiple of 32: 256 default, 192/160 for CPU tiers) -> f32 in the model's
    /// layout (NCHW, or NHWC as given), normalised.
    pub fn preprocess(&self, rgb: &[u8]) -> Tensor<4> {
        let n = ((rgb.len() / 3) as f64).sqrt() as usize;
        assert!(n * n * 3 == rgb.len() && n % 32 == 0, "input must be square RGB with a side that is a multiple of 32");
        if self.layout == Layout::Nhwc {
            let v: Vec<f32> = rgb.iter().enumerate().map(|(i, &p)| (p as f32 - self.mean[i % 3]) * self.scale - self.sub).collect();
            let t = Tensor::<4>::from_data(TensorData::new(v, vec![1, n, n, 3]), &self.dev);
            return if self.half { t.cast(FloatDType::F16) } else { t };
        }
        let mut v = vec![0f32; rgb.len()];
        for c in 0..3 {
            for p in 0..n * n {
                v[c * n * n + p] = (rgb[p * 3 + c] as f32 - self.mean[c]) * self.scale - self.sub;
            }
        }
        Tensor::<4>::from_data(TensorData::new(v, vec![1, 3, n, n]), &self.dev)
    }

    /// Run the graph; `keep` names extra tensor ids to return (parity checks). Returns every kept tensor by id (4D).
    pub fn forward(&self, x: Tensor<4>, keep: &[usize]) -> HashMap<usize, Tensor<4>> {
        let mut env: HashMap<usize, Act> = HashMap::new();
        let mut kept = HashMap::new();
        env.insert(0, Act::T4(x));
        if keep.contains(&0) {
            kept.insert(0, env[&0].t4());
        }
        #[allow(unused_mut)] // set only by the fused depthwise path (feature vendor-kernels)
        let mut skip = usize::MAX;
        for (i, op) in self.ops.iter().enumerate() {
            if i == skip {
                continue;
            }
            OPS.fetch_add(1, Ordering::Relaxed);
            // at its last reader a value is MOVED out of the map, not cloned: a second handle on a matmul's output
            // stops burn-fusion's epilogue chain (vendor) from claiming the ops after it
            let last = |t: usize| self.last_use.get(&t) == Some(&i) && !keep.contains(&t);
            let mut get = |t: usize| {
                if last(t) {
                    env.remove(&t).unwrap_or_else(|| panic!("tensor {t} missing"))
                } else {
                    env.get(&t).unwrap_or_else(|| panic!("tensor {t} missing")).clone()
                }
            };
            let (y, t) = match op {
                // NHWC 1x1: one matmul on [H*W, Cin], the result stays 2D [H*W, Cout] so the bias, clip and residual
                // ops that follow reach the matmul's epilogue chain (the patched fmm kernel) with no reshape between
                Op::Conv { x, y, w, b, k, stride: [1, 1], groups: 1, .. }
                    if self.layout == Layout::Nhwc && k[2] == 1 && k[3] == 1 =>
                {
                    let (xt, [n, h, wd, _]) = get(*x).into_t2();
                    let mut m = xt.matmul(self.wmat[w].clone());
                    if let Some(b) = b {
                        m = m + self.b[b].clone().unsqueeze_dim::<2>(0);
                    }
                    (*y, Act::T2(m, [n, h, wd, k[0]]))
                }
                #[cfg(feature = "vendor-kernels")]
                Op::Conv { x, y, w, b, k, stride, dil: [1, 1], groups, same, pads }
                    if self.dw_gpu && k[1] == 1 && k[2] == 3 && k[3] == 3 && *groups == k[0] && stride[0] == stride[1] =>
                {
                    // 2D in, 2D out: no reshape between it and the matmuls around it (fusion would copy)
                    let (xt, [n, h, wd, c]) = get(*x).into_t2();
                    let padding = if *same {
                        [same_upper(h, 3, stride[0], 1), same_upper(wd, 3, stride[1], 1)]
                    } else {
                        [(pads[0], pads[2]), (pads[1], pads[3])]
                    };
                    // the clip right after it, when it is this conv's only reader and the conv output isn't kept
                    let clip = match self.ops.get(i + 1) {
                        Some(Op::Clip { x: cx, y: cy, min, max }) if cx == y && self.last_use.get(y) == Some(&(i + 1)) && !keep.contains(y) => {
                            Some((*cy, *min, *max))
                        }
                        _ => None,
                    };
                    let o = crate::dw::dwconv3_2d(xt, [h, wd], self.w[w].clone(), b.as_ref().map(|b| self.b[b].clone()), stride[0], padding,
                        clip.map(|c| (c.1, c.2)));
                    let s = [n, (h + padding[0].0 + padding[0].1 - 3) / stride[0] + 1, (wd + padding[1].0 + padding[1].1 - 3) / stride[0] + 1, c];
                    if let Some((cy, ..)) = clip {
                        skip = i + 1;
                        (cy, Act::T2(o, s))
                    } else {
                        (*y, Act::T2(o, s))
                    }
                }
                Op::Conv { x, y, w, b, k, stride, dil, groups, same, pads } => {
                    let nhwc = self.layout == Layout::Nhwc;
                    let xt = get(*x).into_t4();
                    let xt = if nhwc { xt.permute([0, 3, 1, 2]) } else { xt };
                    let [_, _, h, wd] = xt.dims();
                    let padding = if *same {
                        [same_upper(h, k[2], stride[0], dil[0]), same_upper(wd, k[3], stride[1], dil[1])]
                    } else {
                        [(pads[0], pads[2]), (pads[1], pads[3])]
                    };
                    let opts = ConvOptions { stride: *stride, padding, dilation: *dil, groups: *groups };
                    let o = conv2d(xt, self.w[w].clone(), b.as_ref().map(|b| self.b[b].clone()), opts);
                    (*y, Act::T4(if nhwc { o.permute([0, 2, 3, 1]) } else { o }))
                }
                Op::Clip { x, y, min, max } => (*y, get(*x).map(|t| t.clamp(*min, *max), |t| t.clamp(*min, *max))),
                Op::Relu { x, y } => (*y, get(*x).map(activation::relu, activation::relu)),
                Op::Sigmoid { x, y } => (*y, get(*x).map(activation::sigmoid, activation::sigmoid)),
                Op::Add { a, b, y } => {
                    let pair = if a == b {
                        let v = get(*a);
                        (v.clone(), v)
                    } else {
                        (get(*a), get(*b))
                    };
                    // NHWC: at least one side is a matmul chain (2D); add in 2D so the epilogue can claim it
                    (*y, match pair {
                        (Act::T4(p), Act::T4(q)) => Act::T4(p + q),
                        (p, q) => {
                            let ((p, s), (q, _)) = (p.into_t2(), q.into_t2());
                            Act::T2(p + q, s)
                        }
                    })
                }
                Op::Resize2x { x, y } => {
                    let mut o = InterpolateOptions::new(InterpolateMode::Bilinear).with_scale_factor([2.0, 2.0]);
                    o.align_corners = false; // ONNX half_pixel
                    if self.layout == Layout::Nhwc {
                        (*y, Act::T4(interpolate(get(*x).into_t4().permute([0, 3, 1, 2]), o).permute([0, 2, 3, 1])))
                    } else {
                        (*y, Act::T4(interpolate(get(*x).into_t4(), o)))
                    }
                }
            };
            if keep.contains(&y) {
                kept.insert(y, t.t4());
            }
            env.insert(y, t);
            let done = if skip == i + 1 { i + 1 } else { i };
            env.retain(|id, _| self.last_use.get(id).is_some_and(|&l| l > done));
        }
        for h in self.heads {
            kept.insert(h, env[&h].t4());
        }
        kept
    }

    /// Forward on the device (lazy: the GPU work is queued, nothing is read back yet).
    pub fn launch(&self, rgb: &[u8]) -> Launched {
        let t0 = std::time::Instant::now();
        let x = self.preprocess(rgb);
        let t1 = std::time::Instant::now();
        let t = self.forward(x, &[]);
        let parts: Vec<Tensor<1>> = self.heads.iter().map(|h| {
            let p = t[h].clone().flatten::<1>(0, 3);
            if self.half { p.cast(FloatDType::F32) } else { p }
        }).collect();
        let lens: Vec<usize> = parts.iter().map(|p| p.dims()[0]).collect();
        let d = t[&self.heads[0]].dims();
        let hw = if self.layout == Layout::Nhwc { [d[1], d[2]] } else { [d[2], d[3]] };
        let all = Tensor::<1>::cat(parts, 0);
        let mut st = self.stages.lock().unwrap();
        st[0] = (t1 - t0).as_secs_f32() * 1000.0;
        st[1] = t1.elapsed().as_secs_f32() * 1000.0;
        Launched { all, lens, hw }
    }

    /// The model's [6, 56] rows from a packed readback.
    pub fn rows(&self, v: &[f32], shape: &ReadShape, min_score: f32) -> Vec<[f32; OUT]> {
        let t = std::time::Instant::now();
        let mut s = Vec::new();
        let mut o = 0;
        for &l in &shape.lens {
            s.push(&v[o..o + l]);
            o += l;
        }
        let hd = Heads { h: shape.hw[0], w: shape.hw[1], hwc: self.layout == Layout::Nhwc, center: s[0], kpt_heat: s[1], kpt_regress: s[2],
            kpt_offset: s[3], box_scale: s[4], box_offset: s[5] };
        let r = decode::decode_min(&hd, min_score);
        self.stages.lock().unwrap()[3] = t.elapsed().as_secs_f32() * 1000.0;
        r
    }

    /// One frame: forward, ONE readback of all six heads, CPU decode -> the model's [6, 56] rows.
    pub async fn run(&self, rgb: &[u8]) -> Result<Vec<[f32; OUT]>, String> {
        self.run_min(rgb, 0.0).await
    }

    /// `run`, skipping the joint search for people whose centre score is under `min_score` (their rows are zero;
    /// `decode::decode_min`).
    pub async fn run_min(&self, rgb: &[u8], min_score: f32) -> Result<Vec<[f32; OUT]>, String> {
        let (fut, shape) = self.launch(rgb).read();
        let t = std::time::Instant::now();
        let v = fut.await?;
        self.stages.lock().unwrap()[2] = t.elapsed().as_secs_f32() * 1000.0;
        Ok(self.rows(&v, &shape, min_score))
    }

    /// The last `run`'s stage times, ms: [preprocess + upload, forward recording, readback wait, decode].
    pub fn stages(&self) -> [f32; 4] {
        *self.stages.lock().unwrap()
    }

    /// Record a readback wait measured by the caller (pipelined runs).
    pub fn set_read_ms(&self, ms: f32) {
        self.stages.lock().unwrap()[2] = ms;
    }

    pub fn half(&self) -> bool {
        self.half
    }

    /// Whether depthwise convs run as the NHWC WGSL kernel.
    pub fn dw_gpu(&self) -> bool {
        self.dw_gpu
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn head_ids(&self) -> [usize; 6] {
        self.heads
    }
}
