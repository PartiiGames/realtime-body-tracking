//! Native API: a camera frame at camera size in, tracked
//! and smoothed people out. One owner thread; `frame` is async only because of the GPU readback (block_on it).
//!   let mut p = Pose::new(spec, &weights, PoseOpts::default()).await?;
//!   let out = p.frame(&Frame { px: &bgra, format: PixelFormat::Bgra8, width, height, stride, t_ms, mirror: true }).await?;
//!   send_to_game(Pose::to_json(&out));
//! Camera frames stay inside this crate and the host; only `PoseFrame` (joints) needs to go further.
//! No process-wide kernel switch is touched here.
use crate::movenet::{Layout, MoveNet};
use crate::{decode, one_euro::{OneEuro, Params}, skeleton, track::Tracker};
use burn::tensor::Device;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

/// The model files this build expects: (name, sha256, bytes). The host downloads exactly these from the edge at
/// ai/pose/<sha256>/<name>, verifies the sha256, caches them, and refuses anything else (a new model = an app release).
pub fn files() -> &'static [(&'static str, &'static str, u64)] {
    &[
        ("movenet_mp.spec.json", "0ec9bfce8dd8bd780e7689a18302a4d428fd3a4cbc8e7b607ad314af450edc90", 20_902),
        ("movenet_mp.safetensors", "2987df63dcfced0b57a18fb92ca3bd1bc684b1642bc230c53669f9af7f03aceb", 18_909_080),
    ]
}

/// The Core ML models (feature `coreml`, Apple) to download on THIS device: the v2 set on macOS 15 / iOS 18 or later
/// (it needs multifunction packages), else the v1 set. Each is an .mlpackage directory shipped as one uncompressed zip
/// (stored entries, fixed timestamps): (zip name, sha256 of the zip, bytes). Unpack each into one directory
/// (unpack::unpack_zip_file) and pass that directory to `CoreMlModels::from_dir`.
/// Weights: Apache-2.0 (MoveNet, the face landmark net, BlazePose); converted by tools/coreml_ane.py (reproducible);
/// the converter (coremltools, BSD-3-Clause) is a build tool, not shipped.
#[cfg(feature = "coreml")]
pub fn coreml_files() -> &'static [(&'static str, &'static str, u64)] {
    coreml_files_for(coreml_v2_supported())
}

/// Whether this device takes the v2 Core ML set (multifunction packages: macOS 15 / iOS 18 or later). False off Apple.
#[cfg(feature = "coreml")]
pub fn coreml_v2_supported() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        crate::coreml::multifunction_supported()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

/// The v2 set when `v2`, else the v1 set (both hosted; `coreml_files()` picks by OS).
#[cfg(feature = "coreml")]
pub fn coreml_files_for(v2: bool) -> &'static [(&'static str, &'static str, u64)] {
    if v2 { &COREML_FILES_V2 } else { &COREML_FILES_V1 }
}

/// v1: float32 NCHW inputs, one package per batch size (1 and 4); iOS 17 / macOS 14.
#[cfg(feature = "coreml")]
const COREML_FILES_V1: [(&str, &str, u64); 5] = [
    ("movenet_mp.mlpackage.zip", "9b8e9f680c0ba1b59fd1fbd38d0ef3d8dc294a4b9762bb2f335e6ae6e5b5e59b", 9_592_462),
    ("face_b1.mlpackage.zip", "87cef5c5c8862b548903b9629083b0d433b2b7b7cf687074bad0078f30efe5ad", 2_607_762),
    ("face_b4.mlpackage.zip", "f4dc000e49a67e3b9829434427b6ed02d860d752b4a785524947ac5fa2e763de", 2_607_762),
    ("blaze_lite_b1.mlpackage.zip", "ab150ee10551e735dbda9fd1f881958c2a41608787f8784d524260b1e9bfac73", 2_789_890),
    ("blaze_lite_b4.mlpackage.zip", "eb3c6c1071f0c08e3c43353c3c6c4bd48ed6a979739ab9f07d58d6ddbc5e0823", 2_789_890),
];

/// v2: movenet_mp_v2 takes the camera frame as an IMAGE (BGRA/RGBA pixel buffer, letterboxed by vImage, no float copy);
/// face_v2 and blaze_lite_v2 are multifunction packages holding batch 1 and batch 4 (functions "b1", "b4") with the
/// weights stored once. macOS 15 / iOS 18 or later.
#[cfg(feature = "coreml")]
const COREML_FILES_V2: [(&str, &str, u64); 3] = [
    ("movenet_mp_v2.mlpackage.zip", "0f999e5a6ae586aad37071221cb8228ea428c1a4e26b2870521b50cccb8f600d", 9_592_750),
    ("face_v2.mlpackage.zip", "6b721bf857d93d6e98e6ea012cc108b0ce7dd65fdc3530756a69abe85a0fc941", 2_780_183),
    ("blaze_lite_v2.mlpackage.zip", "155fa853eaebe921bd67efd500e7c640a536399834ef92ee693207b0e2020a46", 2_904_015),
];

/// Optional Core ML models, not in the default set: download one only when the game asks for it. Empty for the v1 set.
/// Now: blaze_heavy_v2 (BlazePose GHUM 3D heavy, Apache-2.0; multifunction b1/b4, macOS 15 / iOS 18): forward depth
/// near true where lite shrinks it (reach: elbow 1.1 of true, lite 0.6), about 1.0 ms per person on an M5's Neural
/// Engine (lite 0.33), 28 MB. Pick it with `CoreMlModels::with_blaze`.
#[cfg(feature = "coreml")]
pub fn coreml_files_opt_in(v2: bool) -> &'static [(&'static str, &'static str, u64)] {
    if v2 { &COREML_FILES_OPT_IN_V2 } else { &[] }
}
#[cfg(feature = "coreml")]
const COREML_FILES_OPT_IN_V2: [(&str, &str, u64); 1] =
    [("blaze_heavy_v2.mlpackage.zip", "128fea50b6c120c875be131b40d80f9d320795b3547bbf039a0ff62bfd5b8357", 28_197_417)];

/// The BlazePose landmark net for the 3D bodies (`Pose::world`) on Core ML.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlazeVariant {
    /// blaze_lite (the default set): fastest; forward depth of arms and legs comes out shrunk.
    #[default]
    Lite,
    /// blaze_heavy (opt-in file, v2 set only): forward depth near true; about 3x lite's time on the Neural Engine.
    Heavy,
}

/// Where the Core ML models are on disk (unzipped .mlpackage dirs or compiled .mlmodelc), for `Pose::new_with`.
/// Ignored unless built with feature `coreml` on Apple.
#[derive(Clone, Debug, Default)]
pub struct CoreMlModels {
    /// MoveNet MultiPose, input [1, 3, side, side] (side 256 shipped).
    pub body: PathBuf,
    pub body_side: u32,
    /// Face landmark nets by batch size, e.g. [(1, face_b1.mlpackage), (4, face_b4.mlpackage)] (feature `face`).
    pub face: Vec<(usize, PathBuf)>,
    /// BlazePose landmark nets by batch size, e.g. [(1, blaze_lite_b1.mlpackage), (4, blaze_lite_b4.mlpackage)] (feature `blaze`).
    pub blaze: Vec<(usize, PathBuf)>,
    /// Where an .mlpackage is compiled to .mlmodelc once (the host's model cache); None = beside the package.
    pub cache_dir: Option<PathBuf>,
}

impl CoreMlModels {
    /// The models of `files` (a `coreml_files()` / `coreml_files_for()` list) unpacked into `dir` (each zip's
    /// `<name>.mlpackage`): v2 when the list holds movenet_mp_v2 (a multifunction package serves both batches), else v1.
    pub fn from_files(dir: &std::path::Path, files: &[(&str, &str, u64)], cache_dir: Option<PathBuf>) -> CoreMlModels {
        let has = |n: &str| files.iter().any(|(z, _, _)| z.strip_suffix(".zip") == Some(n));
        let pk = |n: &str| dir.join(format!("{n}.mlpackage"));
        if has("movenet_mp_v2.mlpackage") {
            CoreMlModels {
                body: pk("movenet_mp_v2"),
                body_side: 256,
                face: vec![(1, pk("face_v2")), (4, pk("face_v2"))],
                blaze: vec![(1, pk("blaze_lite_v2")), (4, pk("blaze_lite_v2"))],
                cache_dir,
            }
        } else {
            CoreMlModels {
                body: pk("movenet_mp"),
                body_side: 256,
                face: vec![(1, pk("face_b1")), (4, pk("face_b4"))],
                blaze: vec![(1, pk("blaze_lite_b1")), (4, pk("blaze_lite_b4"))],
                cache_dir,
            }
        }
    }

    /// The same models with the BlazePose net `v`, its package(s) in `dir`: Heavy needs the v2 set (its file is in
    /// `coreml_files_opt_in(true)`), so it is an error when `self` holds the v1 set.
    pub fn with_blaze(mut self, dir: &std::path::Path, v: BlazeVariant) -> Result<CoreMlModels, String> {
        let v2 = self.body.file_name().is_some_and(|n| n.to_string_lossy().starts_with("movenet_mp_v2"));
        let pk = |n: &str| dir.join(format!("{n}.mlpackage"));
        self.blaze = match (v, v2) {
            (BlazeVariant::Lite, true) => vec![(1, pk("blaze_lite_v2")), (4, pk("blaze_lite_v2"))],
            (BlazeVariant::Lite, false) => vec![(1, pk("blaze_lite_b1")), (4, pk("blaze_lite_b4"))],
            (BlazeVariant::Heavy, true) => vec![(1, pk("blaze_heavy_v2")), (4, pk("blaze_heavy_v2"))],
            (BlazeVariant::Heavy, false) => return Err("pose: BlazePose heavy needs the v2 Core ML set (macOS 15 / iOS 18)".into()),
        };
        Ok(self)
    }

    /// `from_files(dir, coreml_files(), ..)`: the set this device downloads.
    #[cfg(feature = "coreml")]
    pub fn from_dir(dir: &std::path::Path, cache_dir: Option<PathBuf>) -> CoreMlModels {
        Self::from_files(dir, coreml_files(), cache_dir)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// The GPU (wgpu: Metal on Apple, DX12/Vulkan elsewhere) unless it fails or is slower than the CPU.
    Auto,
    Gpu,
    Cpu,
    /// Core ML on the Neural Engine (CPU + ANE compute units; feature `coreml`, Apple). No GPU time at all.
    Ane,
}

/// The body model on one of the backends.
enum BodyNet {
    Burn(MoveNet),
    #[cfg(all(feature = "coreml", target_vendor = "apple"))]
    Ane(crate::coreml::Body),
}

impl BodyNet {
    async fn run(&mut self, rgb: &[u8]) -> Result<Vec<[f32; decode::OUT]>, String> {
        match self {
            BodyNet::Burn(n) => n.run(rgb).await,
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            BodyNet::Ane(n) => n.run(rgb),
        }
    }

    /// As `run`; on burn, people under `min_score` skip the joint search (exact for what `post` keeps).
    async fn run_min(&mut self, rgb: &[u8], min_score: f32) -> Result<Vec<[f32; decode::OUT]>, String> {
        match self {
            BodyNet::Burn(n) => n.run_min(rgb, min_score).await,
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            BodyNet::Ane(n) => n.run(rgb),
        }
    }

    fn burn(&self) -> Option<&MoveNet> {
        match self {
            BodyNet::Burn(n) => Some(n),
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            BodyNet::Ane(_) => None,
        }
    }
}

#[cfg(feature = "blaze")]
enum BlazeKind {
    Burn(crate::blaze::BlazeNet),
    #[cfg(all(feature = "coreml", target_vendor = "apple"))]
    Ane(crate::coreml::Blaze),
}

#[cfg(feature = "face")]
enum FaceNet {
    Burn(crate::face::FaceMesh),
    #[cfg(all(feature = "coreml", target_vendor = "apple"))]
    Ane(crate::coreml::Face),
}

#[derive(Clone, Copy, Debug)]
pub struct PoseOpts {
    pub backend: Backend,
    /// Model input side (multiple of 32). 0 = auto: 256 on the GPU, 192 on the CPU.
    pub side: u32,
    /// Person score threshold.
    pub min_score: f32,
    /// Warm-up frames at start (also times the backend).
    pub warmup: u32,
    /// Track at most this many people (the highest scores). The default targets 4 people at a solid 30 fps
    /// (body + head + 3D); the model itself sees up to 6.
    pub max_people: usize,
    /// f16 weights and activations on the GPU (ignored on the CPU).
    pub half: bool,
    /// The fused depthwise kernel (NHWC 3x3 + bias + clamp in one dispatch) on the GPU: Some(on/off), or None
    /// (off, or decided at start with `auto_kernels`).
    pub dw: Option<bool>,
    /// GPU, with `dw` None and `half` false: time plain, f16 and fused depthwise at start on this adapter and keep
    /// the fastest (5% margin over plain). Costs ~0.5 s of start-up.
    pub auto_kernels: bool,
}

impl Default for PoseOpts {
    fn default() -> Self {
        PoseOpts { backend: Backend::Auto, side: 0, min_score: 0.2, warmup: 10, max_people: 4, half: false, dw: None, auto_kernels: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgba8,
    /// AVFoundation's kCVPixelFormatType_32BGRA (no conversion pass needed).
    Bgra8,
}

/// One camera frame, borrowed.
pub struct Frame<'a> {
    pub px: &'a [u8],
    pub format: PixelFormat,
    pub width: u32,
    pub height: u32,
    /// Bytes per row (>= width * 4).
    pub stride: u32,
    pub t_ms: f64,
    /// Selfie view (front camera): flip x and swap left/right so "left_wrist" is the player's own left hand.
    pub mirror: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    pub id: u32,
    pub score: f32,
    /// [x, y, conf] per joint (skeleton::NAMES order); x, y in 0..1 of the frame, (0,0) top left.
    pub joints: [[f32; 3]; skeleton::N],
}

#[derive(Clone, Debug, PartialEq)]
pub struct PoseFrame {
    pub t_ms: f64,
    pub people: Vec<Person>,
    /// Time in `frame` (resize + model + decode), ms.
    pub ms: f32,
    /// The frame's size in pixels (joints are 0..1 of it; aspect = width / height).
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug)]
pub struct PoseInfo {
    pub backend: Backend,
    pub side: u32,
    pub warmup_ms: f32,
    /// Every backend tried at start: (backend, side, median ms or the error).
    pub tried: Vec<(Backend, u32, Result<f32, String>)>,
    /// Whether the fused depthwise kernel runs, and whether f16 does.
    pub dw: bool,
    pub half: bool,
    /// The start-up kernel A/B when it ran: (0 plain | 1 f16 | 2 fused depthwise, median ms).
    pub kernel_ab: Option<Vec<(u8, f32)>>,
    /// The GPU runtime and compiler cubecl picked for this adapter ("wgpu<msl>", "wgpu<wgsl>", "wgpu<spirv>"),
    /// None on the CPU.
    pub gpu_runtime: Option<&'static str>,
}

impl PoseInfo {
    /// One line for logs: backend, side, compiler, f16, fused depthwise kernel, start-up A/B.
    pub fn kernels_line(&self) -> String {
        format!("pose kernels: backend {:?} side {} runtime {} f16 {} fused-dw {} (vendor kernels built: {}) start-up A/B {:?}",
            self.backend, self.side, self.gpu_runtime.unwrap_or(if self.backend == Backend::Ane { "core ml (cpu + neural engine)" } else { "cpu (flex)" }), self.half, self.dw, cfg!(feature = "vendor-kernels"),
            self.kernel_ab)
    }
}

fn gpu_runtime_name() -> Option<&'static str> {
    #[cfg(feature = "gpu-core")]
    {
        // cubecl's Runtime trait is only re-exported under __private (cubecl 0.11.4, pinned through burn =0.22.1)
        use burn_cubecl::cubecl::__private::Runtime;
        std::panic::catch_unwind(|| <burn_wgpu::WgpuRuntime as Runtime>::client(&burn_wgpu::WgpuDevice::default()).name()).ok()
    }
    #[cfg(not(feature = "gpu-core"))]
    {
        None
    }
}

/// Median of the warm half of `n` timed runs (Metal autotunes over the first few: 3 runs read 45.8 ms on an M5
/// where warm is 15).
async fn time_runs(net: &MoveNet, px: &[u8], n: u32) -> Result<f32, String> {
    let mut ms = Vec::new();
    for _ in 0..n.max(1) {
        let t = Instant::now();
        net.run(px).await?;
        ms.push(t.elapsed().as_secs_f32() * 1000.0);
    }
    let mut ms = ms.split_off(ms.len() / 2);
    ms.sort_by(|a, b| a.total_cmp(b));
    Ok(ms[ms.len() / 2])
}

pub struct Pose {
    net: BodyNet,
    side: u32,
    min_score: f32,
    max_people: usize,
    tracker: Tracker,
    smooth: HashMap<u32, [[OneEuro; 2]; skeleton::N]>,
    buf: Vec<u8>,
    info: PoseInfo,
    #[cfg(feature = "face")]
    face: Option<FaceNet>,
    #[cfg(feature = "face")]
    face_buf: Vec<u8>,
    #[cfg(feature = "blaze")]
    blaze: Option<BlazeKind>,
    #[cfg(feature = "blaze")]
    blaze_buf: Vec<u8>,
    /// the frame in flight (frame_pipelined): its readback and what post-processing needs
    pending: Option<Pending>,
    /// the last frame's stages, ms: [letterbox, preprocess + upload, forward recording, readback wait, decode,
    /// track + smooth]
    stages: [f32; 6],
}

type ReadFut = std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<f32>, String>> + Send>>;

struct Meta {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    width: u32,
    height: u32,
    t_ms: f64,
    mirror: bool,
    t0: Instant,
}

struct Pending {
    read: ReadFut,
    /// set when the first poll already finished the readback
    done: Option<Result<Vec<f32>, String>>,
    shape: crate::movenet::ReadShape,
    meta: Meta,
}

/// Poll a future once with a no-op waker: whatever it does before its first wait (for a readback: drain the fused
/// graph and submit it to the GPU) runs now.
fn poll_once(f: &mut ReadFut) -> Option<Result<Vec<f32>, String>> {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match f.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(r) => Some(r),
        std::task::Poll::Pending => None,
    }
}

/// Letterbox a frame into side x side RGB (black bars), bilinear. Returns (scale, pad_x, pad_y): frame px * scale + pad
/// = input px.
pub fn letterbox(f: &Frame, side: u32, out: &mut Vec<u8>) -> (f32, f32, f32) {
    let (w, h, s) = (f.width as usize, f.height as usize, side as usize);
    out.clear();
    out.resize(s * s * 3, 0);
    let scale = s as f32 / w.max(h) as f32;
    let (nw, nh) = ((w as f32 * scale).round() as usize, (h as f32 * scale).round() as usize);
    let (px, py) = ((s - nw.min(s)) / 2, (s - nh.min(s)) / 2);
    let (ri, bi) = if f.format == PixelFormat::Bgra8 { (2, 0) } else { (0, 2) };
    let stride = f.stride as usize;
    // the same arithmetic as per-pixel, hoisted: column taps once per frame, then rows
    let cols: Vec<(usize, usize, f32)> = (0..nw.min(s)).map(|ox| {
        let sx = ((ox as f32 + 0.5) / scale - 0.5).clamp(0.0, (w - 1) as f32);
        let x0 = sx as usize;
        (x0 * 4, (x0 + 1).min(w - 1) * 4, sx.fract())
    }).collect();
    for oy in 0..nh.min(s) {
        let sy = ((oy as f32 + 0.5) / scale - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, fy) = (sy as usize, sy.fract());
        let y1 = (y0 + 1).min(h - 1);
        let (r0, r1) = (&f.px[y0 * stride..], &f.px[y1 * stride..]);
        let row = &mut out[((oy + py) * s + px) * 3..((oy + py) * s + px + cols.len()) * 3];
        for (o, &(a, b, fx)) in row.chunks_exact_mut(3).zip(&cols) {
            for (c, ci) in [(0usize, ri), (1, 1), (2, bi)] {
                let v = (r0[a + ci] as f32 * (1.0 - fx) + r0[b + ci] as f32 * fx) * (1.0 - fy)
                    + (r1[a + ci] as f32 * (1.0 - fx) + r1[b + ci] as f32 * fx) * fy;
                o[c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (scale, px as f32, py as f32)
}

#[cfg(all(feature = "coreml", target_vendor = "apple"))]
fn coreml_frame<'a>(f: &Frame<'a>) -> crate::coreml::FrameRef<'a> {
    crate::coreml::FrameRef { px: f.px, width: f.width as usize, height: f.height as usize, stride: f.stride as usize, rgba: f.format == PixelFormat::Rgba8 }
}

fn gpu_device() -> Result<Device, String> {
    #[cfg(feature = "gpu-core")]
    {
        #[cfg(not(any(target_vendor = "apple", target_family = "wasm")))]
        native_api()?;
        // wgpu's adapter request can panic when there is no GPU: keep that from taking the host down
        std::panic::catch_unwind(|| Device::from(burn::backend::wgpu::WgpuDevice::default())).map_err(|_| "no GPU adapter".to_string())
    }
    #[cfg(not(feature = "gpu-core"))]
    {
        Err("built without the gpu feature".into())
    }
}

/// Off Apple, bring the default wgpu device up on Vulkan (Windows: Vulkan, else DX12), never OpenGL. cubecl's Auto
/// order ends in GL, and wgpu's GL path loads libEGL: with NVIDIA's driver that makes the process abort at exit (RTX 3090,
/// 2026-11-25: "double free or corruption" / "corrupted size vs. prev_size" after main returned; gdb: _dl_fini ->
/// libGLX_nvidia.so.0 destructor -> libEGL eglReleaseThread -> free). wgpu's GL there is GL 3.3 (no compute shaders)
/// anyway, so a box without Vulkan or DX12 uses the CPU. BODY_TRACKING_GPU_API=vulkan|dx12 pins one (A/B runs).
/// Once per process: cubecl registers one client per device.
#[cfg(all(feature = "gpu", not(any(target_vendor = "apple", target_family = "wasm"))))]
fn native_api() -> Result<(), String> {
    use burn_wgpu::{graphics, try_init_setup, RuntimeOptions, WgpuDevice};
    static INIT: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let d = WgpuDevice::default();
        let want = std::env::var("BODY_TRACKING_GPU_API").unwrap_or_default();
        let order: &[&str] = match want.as_str() {
            "dx12" => &["dx12"],
            "vulkan" => &["vulkan"],
            _ if cfg!(windows) => &["vulkan", "dx12"],
            _ => &["vulkan"],
        };
        let mut errs = Vec::new();
        for api in order {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match *api {
                "dx12" => try_init_setup::<graphics::Dx12>(&d, RuntimeOptions::default()).map(|_| ()),
                _ => try_init_setup::<graphics::Vulkan>(&d, RuntimeOptions::default()).map(|_| ()),
            }));
            match r {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(e)) => errs.push(format!("{api}: {e}")),
                Err(_) => errs.push(format!("{api}: panicked")),
            }
        }
        Err(format!("no Vulkan/DX12 GPU ({})", errs.join("; ")))
    })
    .clone()
}

impl Pose {
    pub async fn new(spec_json: &str, weights: &[u8], opts: PoseOpts) -> Result<Pose, String> {
        Self::new_with(spec_json, weights, opts, None).await
    }

    /// As `new`, with the Core ML models too: Backend::Auto then tries the Neural Engine first (Apple, feature
    /// `coreml`), then the GPU, then the CPU.
    pub async fn new_with(spec_json: &str, weights: &[u8], opts: PoseOpts, coreml: Option<&CoreMlModels>) -> Result<Pose, String> {
        let ane_ok = cfg!(all(feature = "coreml", target_vendor = "apple")) && coreml.is_some();
        let cands: Vec<Backend> = match opts.backend {
            Backend::Auto if ane_ok => vec![Backend::Ane, Backend::Gpu, Backend::Cpu],
            Backend::Auto => vec![Backend::Gpu, Backend::Cpu],
            b => vec![b],
        };
        let mut tried = Vec::new();
        let mut best: Option<(BodyNet, Backend, u32, f32)> = None;
        let mut kernel_ab = None;
        for b in cands {
            if b == Backend::Ane {
                let side = coreml.map(|c| if c.body_side > 0 { c.body_side } else { 256 }).unwrap_or(256);
                match Self::try_ane(coreml, side, opts.warmup) {
                    Ok((net, ms)) => {
                        tried.push((b, side, Ok(ms)));
                        let fast = ms < 25.0;
                        best = Some((net, b, side, ms));
                        if fast {
                            break;
                        }
                    }
                    Err(e) => tried.push((b, side, Err(e))),
                }
                continue;
            }
            let side = if opts.side > 0 { opts.side } else if b == Backend::Gpu { 256 } else { 192 };
            let r = async {
                let (dev, layout) = match b {
                    Backend::Cpu => (Device::flex(), Layout::Nchw),
                    _ => (gpu_device()?, Layout::Nhwc),
                };
                let gpu = b != Backend::Cpu;
                let px = vec![96u8; (side * side * 3) as usize];
                let dw0 = if gpu { opts.dw.unwrap_or(false) } else { false };
                let net = MoveNet::load_full(spec_json, weights, &dev, layout, opts.half && gpu, Some(dw0))?;
                net.run(&px).await?; // first run: kernel compile / autotune
                // MSL (cubecl's native Metal codegen) gained nothing from f16 (M5: 4.9 vs 5.3 ms) and can't run the fused
                // depthwise WGSL kernel: plain f32 there, no start-up A/B (it was noisy enough to pick f16 at random)
                let msl = gpu_runtime_name() == Some("wgpu<msl>");
                if gpu && !msl && opts.auto_kernels && opts.dw.is_none() && !opts.half {
                    // per adapter, timed here: f16 and the fused depthwise kernel win on some GPUs and lose on others
                    // (fused dw: 3x slower on NVIDIA Vulkan, even on Metal/WGSL; f16: -40% on Metal/WGSL, nothing
                    // on Metal/MSL). Interleaved rounds, median; an alternative must be 5% faster than plain.
                    let mut cands = vec![(net, 0u8)];
                    for (half, dw, tag) in [(true, false, 1u8), (false, true, 2u8)] {
                        if dw && !cfg!(feature = "vendor-kernels") {
                            continue;
                        }
                        if let Ok(alt) = MoveNet::load_full(spec_json, weights, &dev, layout, half, Some(dw)) {
                            if alt.run(&px).await.is_ok() {
                                cands.push((alt, tag));
                            }
                        }
                    }
                    let mut t: Vec<Vec<f32>> = vec![Vec::new(); cands.len()];
                    for _ in 0..3 {
                        for (k, (n, _)) in cands.iter().enumerate() {
                            t[k].push(time_runs(n, &px, opts.warmup.max(2) / 2 + 1).await?);
                        }
                    }
                    let med: Vec<f32> = t.into_iter().map(|mut v| { v.sort_by(|a, b| a.total_cmp(b)); v[1] }).collect();
                    let mut best = 0;
                    for k in 1..cands.len() {
                        if med[k] < med[0] * 0.95 && med[k] < med[best] {
                            best = k;
                        }
                    }
                    let ab: Vec<(u8, f32)> = cands.iter().map(|c| c.1).zip(med.iter().copied()).collect();
                    let ms = med[best];
                    let (net, _) = cands.swap_remove(best);
                    return Ok::<_, String>((net, ms, Some(ab)));
                }
                let ms = time_runs(&net, &px, opts.warmup).await?;
                Ok::<_, String>((net, ms, None))
            }
            .await;
            match r {
                Ok((net, ms, ab)) => {
                    let net = BodyNet::Burn(net);
                    tried.push((b, side, Ok(ms)));
                    if ab.is_some() {
                        kernel_ab = ab;
                    }
                    // the GPU (bigger input, better accuracy) wins unless the CPU is much faster
                    let better = match &best {
                        None => true,
                        Some((_, _, bside, bms)) => ms < *bms * if side > *bside { 1.25 } else { 0.8 },
                    };
                    if better {
                        best = Some((net, b, side, ms));
                    }
                    // a GPU at 30+ fps: don't spend start-up time timing the CPU
                    if b == Backend::Gpu && ms < 25.0 {
                        break;
                    }
                }
                Err(e) => tried.push((b, side, Err(e))),
            }
        }
        let (net, backend, side, warmup_ms) = best.ok_or_else(|| format!("pose: no backend works: {tried:?}"))?;
        let (dw, half) = net.burn().map(|n| (n.dw_gpu(), n.half())).unwrap_or((false, false));
        Ok(Pose {
            net,
            side,
            min_score: opts.min_score,
            max_people: opts.max_people,
            tracker: Tracker::default(),
            smooth: HashMap::new(),
            buf: Vec::new(),
            info: PoseInfo { backend, side, warmup_ms, tried, dw, half, kernel_ab, gpu_runtime: if matches!(backend, Backend::Cpu | Backend::Ane) { None } else { gpu_runtime_name() } },
            pending: None,
            stages: [0.0; 6],
            #[cfg(feature = "face")]
            face: None,
            #[cfg(feature = "face")]
            face_buf: Vec::new(),
            #[cfg(feature = "blaze")]
            blaze: None,
            #[cfg(feature = "blaze")]
            blaze_buf: Vec::new(),
        })
    }

    #[allow(unused_variables)]
    fn try_ane(coreml: Option<&CoreMlModels>, side: u32, warmup: u32) -> Result<(BodyNet, f32), String> {
        #[cfg(all(feature = "coreml", target_vendor = "apple"))]
        {
            let c = coreml.ok_or("pose: Backend::Ane needs the Core ML models (Pose::new_with)")?;
            let mut net = crate::coreml::Body::load(&c.body, c.cache_dir.as_deref(), crate::coreml::Units::CpuAndNe, side as usize)?;
            let px = vec![96u8; (side * side * 3) as usize];
            net.run(&px)?; // first run: ANE specialisation
            let mut ms = Vec::new();
            for _ in 0..warmup.max(1) {
                let t = Instant::now();
                net.run(&px)?;
                ms.push(t.elapsed().as_secs_f32() * 1000.0);
            }
            ms.sort_by(|a, b| a.total_cmp(b));
            Ok((BodyNet::Ane(net), ms[ms.len() / 2]))
        }
        #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
        {
            Err("pose: built without the coreml feature (Apple only)".into())
        }
    }

    pub fn info(&self) -> &PoseInfo {
        &self.info
    }

    /// The model input side now in use.
    pub fn side(&self) -> u32 {
        self.side
    }

    /// Change the model input side (a multiple of 32, 128..=512) between frames, e.g. 256 -> 192 when the
    /// governor backs off. The first frame at a new side compiles / autotunes its kernels on the GPU (a hitch):
    /// call `warm_side` for every side the ladder uses at start-up.
    pub fn set_side(&mut self, side: u32) -> Result<(), String> {
        if side % 32 != 0 || !(128..=512).contains(&side) {
            return Err(format!("pose: side {side} must be a multiple of 32 in 128..=512"));
        }
        if !matches!(self.net, BodyNet::Burn(_)) && side != self.side {
            return Err(format!("pose: the Core ML model has a fixed side {}", self.side));
        }
        self.side = side;
        Ok(())
    }

    /// Run the model `n` times at `side` on a grey frame (kernel compile + autotune off the hot path).
    pub async fn warm_side(&mut self, side: u32, n: u32) -> Result<(), String> {
        if !matches!(self.net, BodyNet::Burn(_)) && side != self.side {
            return Err(format!("pose: the Core ML model has a fixed side {}", self.side));
        }
        let px = vec![96u8; (side * side * 3) as usize];
        for _ in 0..n.max(1) {
            self.net.run(&px).await?;
        }
        Ok(())
    }

    /// Core ML only (bench): the last heads() and world() calls' CPU time around the crop model (crops + layout) and
    /// the model time, ms: [(face cpu, face net), (blaze cpu, blaze net)].
    #[doc(hidden)]
    pub fn coreml_crop_ms(&self) -> Option<[(f32, f32); 2]> {
        #[cfg(all(feature = "coreml", target_vendor = "apple", feature = "face", feature = "blaze"))]
        {
            if let (Some(FaceNet::Ane(f)), Some(BlazeKind::Ane(b))) = (&self.face, &self.blaze) {
                return Some([f.0.last_ms, b.0.last_ms]);
            }
        }
        None
    }

    /// Forget every tracked person (e.g. a new round).
    pub fn reset(&mut self) {
        self.tracker = Tracker::default();
        self.smooth.clear();
    }

    /// The last frame's stages, ms: [letterbox, preprocess + upload, forward recording, readback wait, decode,
    /// track + smooth].
    pub fn stages(&self) -> [f32; 6] {
        self.stages
    }

    /// The burn MoveNet (None on Core ML).
    #[cfg(feature = "internals")]
    pub fn net(&self) -> Option<&MoveNet> {
        self.net.burn()
    }

    fn check(f: &Frame<'_>) -> Result<(), String> {
        if f.px.len() < (f.stride as usize) * (f.height as usize) || (f.stride as usize) < (f.width as usize) * 4 || f.width == 0 || f.height == 0 {
            return Err(format!("pose: bad frame {}x{} stride {} len {}", f.width, f.height, f.stride, f.px.len()));
        }
        Ok(())
    }

    fn prep(&mut self, f: &Frame<'_>) -> Meta {
        let t0 = Instant::now();
        let mut buf = std::mem::take(&mut self.buf);
        let (scale, pad_x, pad_y) = letterbox(f, self.side, &mut buf);
        self.buf = buf;
        self.stages[0] = t0.elapsed().as_secs_f32() * 1000.0;
        Meta { scale, pad_x, pad_y, width: f.width, height: f.height, t_ms: f.t_ms, mirror: f.mirror, t0 }
    }

    pub async fn frame(&mut self, f: &Frame<'_>) -> Result<PoseFrame, String> {
        Self::check(f)?;
        // Core ML v2: the camera frame straight into the model's image input (vImage letterbox, no float copy)
        #[cfg(all(feature = "coreml", target_vendor = "apple"))]
        if let BodyNet::Ane(n) = &mut self.net {
            if n.takes_frames() {
                let t0 = Instant::now();
                let (rows, (scale, pad_x, pad_y)) = n.run_frame(&coreml_frame(f))?;
                self.stages = [0.0, 0.0, t0.elapsed().as_secs_f32() * 1000.0, 0.0, 0.0, 0.0];
                let m = Meta { scale, pad_x, pad_y, width: f.width, height: f.height, t_ms: f.t_ms, mirror: f.mirror, t0 };
                return Ok(self.post(rows, &m));
            }
        }
        let m = self.prep(f);
        let t = Instant::now();
        let rows = self.net.run_min(&self.buf, self.min_score).await?;
        match self.net.burn() {
            Some(n) => self.stages[1..5].copy_from_slice(&n.stages()),
            // Core ML: one blocking predict (NCHW conversion + Neural Engine + decode), reported as the forward
            None => self.stages[1..5].copy_from_slice(&[0.0, t.elapsed().as_secs_f32() * 1000.0, 0.0, 0.0]),
        }
        Ok(self.post(rows, &m))
    }

    /// Pipelined: queue this frame's GPU work, then wait for the PREVIOUS frame's result and return it (None on the
    /// first call). The GPU runs frame N while the CPU letterboxes and records frame N+1. Throughput up, latency
    /// +1 frame. `flush()` returns the last one. On Core ML (blocking predict) this is `frame`: Some(this frame).
    pub async fn frame_pipelined(&mut self, f: &Frame<'_>) -> Result<Option<PoseFrame>, String> {
        if self.net.burn().is_none() {
            return self.frame(f).await.map(Some);
        }
        Self::check(f)?;
        let m = self.prep(f);
        let net = self.net.burn().expect("burn");
        let (fut, shape) = net.launch(&self.buf).read();
        let st = net.stages();
        self.stages[1] = st[0];
        self.stages[2] = st[1];
        let prev = self.pending.take();
        let mut read: ReadFut = Box::pin(fut);
        let out = match prev {
            Some(p) => Some(self.finish(p).await?),
            None => None,
        };
        // submit this frame now (after the previous readback, so its drain didn't wait on this one)
        let done = poll_once(&mut read);
        self.pending = Some(Pending { read, done, shape, meta: m });
        Ok(out)
    }

    /// The frame still in flight (pipelined), if any.
    pub async fn flush(&mut self) -> Result<Option<PoseFrame>, String> {
        match self.pending.take() {
            Some(p) => Ok(Some(self.finish(p).await?)),
            None => Ok(None),
        }
    }

    async fn finish(&mut self, p: Pending) -> Result<PoseFrame, String> {
        let t = Instant::now();
        let v = match p.done {
            Some(r) => r?,
            None => p.read.await?,
        };
        self.stages[3] = t.elapsed().as_secs_f32() * 1000.0;
        let net = self.net.burn().expect("pending frames are burn frames");
        let rows = net.rows(&v, &p.shape, self.min_score);
        self.stages[4] = net.stages()[3];
        Ok(self.post(rows, &p.meta))
    }

    fn post(&mut self, rows: Vec<[f32; decode::OUT]>, m: &Meta) -> PoseFrame {
        let tp = Instant::now();
        let mut dets = decode::people(&rows, self.min_score);
        dets.sort_by(|a, b| b.score.total_cmp(&a.score));
        dets.truncate(self.max_people.max(1));
        let ids = self.tracker.update(&dets);
        let live: Vec<u32> = self.tracker.tracks.iter().map(|t| t.id).collect();
        self.smooth.retain(|id, _| live.contains(id));
        let (s, w, h) = (self.side as f32, m.width as f32, m.height as f32);
        let (scale, pad_x, pad_y) = (m.scale, m.pad_x, m.pad_y);
        let t = m.t_ms / 1000.0;
        let mut people = Vec::with_capacity(ids.len());
        for (id, di) in ids {
            let d = &dets[di];
            let fl = self.smooth.entry(id).or_insert_with(|| [[OneEuro::default(); 2]; skeleton::N]);
            let mut joints = [[0f32; 3]; skeleton::N];
            for (k, j) in d.joints.iter().enumerate() {
                // model rows are [y, x, score] in 0..1 of the square input -> frame 0..1
                let x = ((j[1] * s - pad_x) / scale) / w;
                let y = ((j[0] * s - pad_y) / scale) / h;
                joints[k] = [fl[k][0].filter(&Params::DANCE, t, x), fl[k][1].filter(&Params::DANCE, t, y), j[2]];
            }
            if m.mirror {
                let src = joints;
                for k in 0..skeleton::N {
                    let mm = src[skeleton::MIRROR[k]];
                    joints[k] = [1.0 - mm[0], mm[1], mm[2]];
                }
            }
            people.push(Person { id, score: d.score, joints });
        }
        self.stages[5] = tp.elapsed().as_secs_f32() * 1000.0;
        PoseFrame { t_ms: m.t_ms, people, ms: m.t0.elapsed().as_secs_f32() * 1000.0, width: m.width, height: m.height }
    }

    /// PROTOTYPE: load the face landmark net (tools/face_export.py) on the body model's device.
    #[cfg(feature = "face")]
    pub fn load_face(&mut self, spec_json: &str, weights: &[u8]) -> Result<(), String> {
        let dev = self.burn_device();
        self.face = Some(FaceNet::Burn(crate::face::FaceMesh::load(spec_json, weights, &dev)?));
        Ok(())
    }

    /// PROTOTYPE: the face landmark net on Core ML (the Neural Engine), from `coreml.face` (batch sizes).
    #[cfg(feature = "face")]
    #[allow(unused_variables)]
    pub fn load_face_coreml(&mut self, coreml: &CoreMlModels) -> Result<(), String> {
        #[cfg(all(feature = "coreml", target_vendor = "apple"))]
        {
            let pk: Vec<(usize, &std::path::Path)> = coreml.face.iter().map(|(b, p)| (*b, p.as_path())).collect();
            self.face = Some(FaceNet::Ane(crate::coreml::Face::load(&pk, coreml.cache_dir.as_deref(), crate::coreml::Units::CpuAndNe)?));
            Ok(())
        }
        #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
        {
            Err("pose: built without the coreml feature (Apple only)".into())
        }
    }

    /// PROTOTYPE: head pose per person of `people` (this frame's `frame()` output, same order; None = no visible face
    /// or face presence < face::MIN_PRESENCE). All crops in one batched forward and one readback. Angles as the game
    /// sees the frame (mirror respected): yaw + toward image +x, pitch + up, roll + top of head toward image +x.
    #[cfg(feature = "face")]
    pub async fn heads(&mut self, f: &Frame<'_>, people: &[Person]) -> Result<Vec<Option<crate::face::Head>>, String> {
        use crate::face;
        if self.face.is_none() {
            return Err("pose: load_face first".into());
        }
        let (ri, bi) = if f.format == PixelFormat::Bgra8 { (2, 0) } else { (0, 2) };
        let crops: Vec<Option<face::Crop>> = people.iter().map(|p| face::crop_for(&model_px(f, p))).collect();
        let mut buf = std::mem::take(&mut self.face_buf);
        buf.clear();
        let cs: Vec<face::Crop> = crops.iter().flatten().copied().collect();
        let outs = if cs.is_empty() {
            Ok(Vec::new())
        } else {
            match self.face.as_mut().unwrap() {
                FaceNet::Burn(n) => {
                    for c in &cs {
                        face::sample(f.px, f.width as usize, f.height as usize, f.stride as usize, ri, bi, c, &mut buf);
                    }
                    n.run(&buf).await
                }
                #[cfg(all(feature = "coreml", target_vendor = "apple"))]
                FaceNet::Ane(n) => n.run_frame(&coreml_frame(f), &cs),
            }
        };
        self.face_buf = buf;
        Ok(heads_from(f, &crops, outs?))
    }

    /// Load the BlazePose landmark net (tools/blaze_export.py: blaze_<lite|full|heavy>) on the body model's device.
    #[cfg(feature = "blaze")]
    pub fn load_blaze(&mut self, spec_json: &str, weights: &[u8]) -> Result<(), String> {
        let dev = self.burn_device();
        self.blaze = Some(BlazeKind::Burn(crate::blaze::BlazeNet::load(spec_json, weights, &dev)?));
        Ok(())
    }

    /// The BlazePose landmark net on Core ML (the Neural Engine), from `coreml.blaze` (batch sizes).
    #[cfg(feature = "blaze")]
    #[allow(unused_variables)]
    pub fn load_blaze_coreml(&mut self, coreml: &CoreMlModels) -> Result<(), String> {
        #[cfg(all(feature = "coreml", target_vendor = "apple"))]
        {
            let pk: Vec<(usize, &std::path::Path)> = coreml.blaze.iter().map(|(b, p)| (*b, p.as_path())).collect();
            self.blaze = Some(BlazeKind::Ane(crate::coreml::Blaze::load(&pk, coreml.cache_dir.as_deref(), crate::coreml::Units::CpuAndNe)?));
            Ok(())
        }
        #[cfg(not(all(feature = "coreml", target_vendor = "apple")))]
        {
            Err("pose: built without the coreml feature (Apple only)".into())
        }
    }

    /// The burn device for a burn sub-model: the body model's, or the GPU (CPU fallback) when the body runs on Core ML.
    fn burn_device(&self) -> Device {
        match &self.net {
            BodyNet::Burn(n) => n.device().clone(),
            #[cfg(all(feature = "coreml", target_vendor = "apple"))]
            BodyNet::Ane(_) => gpu_device().unwrap_or_else(|_| Device::flex()),
        }
    }

    /// 3D body per person of `people` (this frame's `frame()` output, same order and ids; None = no confident hips and
    /// shoulders, or pose presence < blaze::MIN_PRESENCE). All crops in ONE batched forward and ONE readback. Joints in
    /// metres, hip-centred, axes as the game sees the frame (mirror respected): +x right, +y up, +z toward the camera.
    #[cfg(feature = "blaze")]
    pub async fn world(&mut self, f: &Frame<'_>, people: &[Person]) -> Result<Vec<Option<crate::blaze::Body3D>>, String> {
        use crate::{blaze, crop};
        if self.blaze.is_none() {
            return Err("pose: load_blaze first".into());
        }
        let (ri, bi) = if f.format == PixelFormat::Bgra8 { (2, 0) } else { (0, 2) };
        let crops: Vec<Option<crop::Crop>> = people.iter().map(|p| blaze::crop_for(&model_px(f, p))).collect();
        let mut buf = std::mem::take(&mut self.blaze_buf);
        buf.clear();
        let cs: Vec<crop::Crop> = crops.iter().flatten().copied().collect();
        let outs = if cs.is_empty() {
            Ok(Vec::new())
        } else {
            match self.blaze.as_mut().unwrap() {
                BlazeKind::Burn(n) => {
                    for c in &cs {
                        crop::sample(f.px, f.width as usize, f.height as usize, f.stride as usize, ri, bi, c, &mut buf);
                    }
                    n.run(&buf).await
                }
                #[cfg(all(feature = "coreml", target_vendor = "apple"))]
                BlazeKind::Ane(n) => n.run_frame(&coreml_frame(f), &cs),
            }
        };
        self.blaze_buf = buf;
        Ok(bodies_from(f, &crops, outs?))
    }

    /// `heads` and `world` together. With both nets on Core ML (the Neural Engine), the face and BlazePose crops are
    /// cut and predicted on two threads at once, so one net's CPU work overlaps the other's ANE time; otherwise the
    /// same as calling `heads` then `world`.
    #[cfg(all(feature = "face", feature = "blaze"))]
    #[allow(clippy::type_complexity)]
    pub async fn heads_and_world(
        &mut self,
        f: &Frame<'_>,
        people: &[Person],
    ) -> Result<(Vec<Option<crate::face::Head>>, Vec<Option<crate::blaze::Body3D>>), String> {
        #[cfg(all(feature = "coreml", target_vendor = "apple"))]
        if let (Some(FaceNet::Ane(fnet)), Some(BlazeKind::Ane(bnet))) = (self.face.as_mut(), self.blaze.as_mut()) {
            use crate::{blaze, crop, face};
            let px: Vec<[[f32; 3]; skeleton::N]> = people.iter().map(|p| model_px(f, p)).collect();
            let fc: Vec<Option<face::Crop>> = px.iter().map(face::crop_for).collect();
            let bc: Vec<Option<crop::Crop>> = px.iter().map(blaze::crop_for).collect();
            let (fcs, bcs): (Vec<face::Crop>, Vec<crop::Crop>) = (fc.iter().flatten().copied().collect(), bc.iter().flatten().copied().collect());
            let fr = coreml_frame(f);
            let (fo, bo) = std::thread::scope(|sc| {
                let t = sc.spawn(|| if fcs.is_empty() { Ok(Vec::new()) } else { fnet.run_frame(&fr, &fcs) });
                let bo = if bcs.is_empty() { Ok(Vec::new()) } else { bnet.run_frame(&fr, &bcs) };
                (t.join().unwrap_or_else(|_| Err("pose: face thread panicked".into())), bo)
            });
            return Ok((heads_from(f, &fc, fo?), bodies_from(f, &bc, bo?)));
        }
        let hd = self.heads(f, people).await?;
        let wd = self.world(f, people).await?;
        Ok((hd, wd))
    }

    /// What the game's partii.ai.pose() listeners get: {"t":..,"ms":..,"w":..,"h":..,"people":[{"id":..,"score":..,"joints":[[x,y,c],..17]}]}
    pub fn to_json(f: &PoseFrame) -> String {
        let mut o = format!("{{\"t\":{:.1},\"ms\":{:.1},\"w\":{},\"h\":{},\"people\":[", f.t_ms, f.ms, f.width, f.height);
        for (n, p) in f.people.iter().enumerate() {
            if n > 0 {
                o.push(',');
            }
            o.push_str(&format!("{{\"id\":{},\"score\":{:.3},\"joints\":[", p.id, p.score));
            for (k, j) in p.joints.iter().enumerate() {
                if k > 0 {
                    o.push(',');
                }
                o.push_str(&format!("[{:.4},{:.4},{:.3}]", j[0], j[1], j[2]));
            }
            o.push_str("]}");
        }
        o.push_str("]}");
        o
    }
}

/// A person's joints in the model's (unmirrored) pixel space: x un-flipped and left/right un-swapped when mirrored.
#[cfg(any(feature = "face", feature = "blaze"))]
fn model_px(f: &Frame<'_>, p: &Person) -> [[f32; 3]; skeleton::N] {
    let (w, h) = (f.width as f32, f.height as f32);
    let mut j = [[0f32; 3]; skeleton::N];
    for k in 0..skeleton::N {
        let s = if f.mirror { p.joints[skeleton::MIRROR[k]] } else { p.joints[k] };
        let x = if f.mirror { 1.0 - s[0] } else { s[0] };
        j[k] = [x * w, s[1] * h, s[2]];
    }
    j
}

/// Heads from the face net's outputs, one per crop that was Some (in order).
#[cfg(feature = "face")]
fn heads_from(f: &Frame<'_>, crops: &[Option<crate::face::Crop>], outs: Vec<crate::face::FaceOut>) -> Vec<Option<crate::face::Head>> {
    use crate::face;
    let mut outs = outs.into_iter();
    crops
        .iter()
        .map(|c| {
            let c = c.as_ref()?;
            let o = outs.next()?;
            if o.presence < face::MIN_PRESENCE {
                return None;
            }
            Some(face::head_from_landmarks(&face::to_frame_px(c, &o.lm), o.presence, f.mirror))
        })
        .collect()
}

/// 3D bodies from the BlazePose outputs, one per crop that was Some (in order).
#[cfg(feature = "blaze")]
fn bodies_from(f: &Frame<'_>, crops: &[Option<crate::crop::Crop>], outs: Vec<crate::blaze::BlazeOut>) -> Vec<Option<crate::blaze::Body3D>> {
    use crate::blaze;
    let (w, h) = (f.width as f32, f.height as f32);
    let mut outs = outs.into_iter();
    crops
        .iter()
        .map(|c| {
            let c = c.as_ref()?;
            let o = outs.next()?;
            if o.presence < blaze::MIN_PRESENCE {
                return None;
            }
            Some(blaze::body_from(c, &o, w, h, f.mirror))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "coreml")]
    #[test]
    fn coreml_set_follows_the_os() {
        let dir = std::path::Path::new("/m");
        // v2: three files, multifunction packages serve both batches
        let v2 = CoreMlModels::from_files(dir, coreml_files_for(true), None);
        assert_eq!(coreml_files_for(true).len(), 3);
        assert_eq!(v2.body, dir.join("movenet_mp_v2.mlpackage"));
        assert_eq!(v2.face, vec![(1, dir.join("face_v2.mlpackage")), (4, dir.join("face_v2.mlpackage"))]);
        assert_eq!(v2.blaze, vec![(1, dir.join("blaze_lite_v2.mlpackage")), (4, dir.join("blaze_lite_v2.mlpackage"))]);
        // v1: five files, one per batch
        let v1 = CoreMlModels::from_files(dir, coreml_files_for(false), None);
        assert_eq!(coreml_files_for(false).len(), 5);
        assert_eq!(v1.body, dir.join("movenet_mp.mlpackage"));
        assert_eq!(v1.face, vec![(1, dir.join("face_b1.mlpackage")), (4, dir.join("face_b4.mlpackage"))]);
        assert_eq!(v1.blaze, vec![(1, dir.join("blaze_lite_b1.mlpackage")), (4, dir.join("blaze_lite_b4.mlpackage"))]);
        // every path named by a set is a file of that set
        for v in [true, false] {
            let m = CoreMlModels::from_files(dir, coreml_files_for(v), None);
            let names: Vec<String> = coreml_files_for(v).iter().map(|(z, _, _)| z.trim_end_matches(".zip").to_string()).collect();
            for p in std::iter::once(&m.body).chain(m.face.iter().map(|x| &x.1)).chain(m.blaze.iter().map(|x| &x.1)) {
                assert!(names.contains(&p.file_name().unwrap().to_string_lossy().to_string()), "{p:?} not in set v2={v}");
            }
        }
        // heavy: opt-in, v2 only, never in the default lists
        assert_eq!(coreml_files_opt_in(true).len(), 1);
        assert!(coreml_files_opt_in(false).is_empty());
        assert!(coreml_files_for(true).iter().chain(coreml_files_for(false)).all(|(z, _, _)| !z.contains("heavy")));
        let h = CoreMlModels::from_files(dir, coreml_files_for(true), None).with_blaze(dir, BlazeVariant::Heavy).unwrap();
        assert_eq!(h.blaze, vec![(1, dir.join("blaze_heavy_v2.mlpackage")), (4, dir.join("blaze_heavy_v2.mlpackage"))]);
        assert_eq!(h.body, v2.body);
        assert_eq!(coreml_files_opt_in(true)[0].0.trim_end_matches(".zip"), "blaze_heavy_v2.mlpackage");
        assert!(CoreMlModels::from_files(dir, coreml_files_for(false), None).with_blaze(dir, BlazeVariant::Heavy).is_err());
        let l = h.clone().with_blaze(dir, BlazeVariant::Lite).unwrap();
        assert_eq!(l.blaze, v2.blaze);
        let l1 = CoreMlModels::from_files(dir, coreml_files_for(false), None).with_blaze(dir, BlazeVariant::Lite).unwrap();
        assert_eq!(l1.blaze, v1.blaze);
        // the OS pick: this crate needs macOS 15+ for v2; on Apple the check must agree with coreml_files()
        assert_eq!(coreml_files().len(), if coreml_v2_supported() { 3 } else { 5 });
        #[cfg(target_os = "macos")]
        {
            let ver = std::process::Command::new("sw_vers").arg("-productVersion").output().unwrap().stdout;
            let major: u32 = String::from_utf8_lossy(&ver).trim().split('.').next().unwrap().parse().unwrap();
            assert_eq!(coreml_v2_supported(), major >= 15, "macOS {major}");
        }
    }

    #[test]
    fn letterbox_maps_a_landscape_frame_centred() {
        // 4x2 BGRA frame, red on the left half (B=0,G=0,R=255), blue on the right
        let (w, h) = (4u32, 2u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                if x < 2 { px[o + 2] = 255 } else { px[o] = 255 }
                px[o + 3] = 255;
            }
        }
        let f = Frame { px: &px, format: PixelFormat::Bgra8, width: w, height: h, stride: w * 4, t_ms: 0.0, mirror: false };
        let mut out = Vec::new();
        let (scale, pad_x, pad_y) = letterbox(&f, 8, &mut out);
        assert_eq!((scale, pad_x, pad_y), (2.0, 0.0, 2.0));
        let at = |x: usize, y: usize| [out[(y * 8 + x) * 3], out[(y * 8 + x) * 3 + 1], out[(y * 8 + x) * 3 + 2]];
        assert_eq!(at(0, 0), [0, 0, 0]); // bar
        assert_eq!(at(0, 3), [255, 0, 0]); // left: red (RGB out)
        assert_eq!(at(7, 3), [0, 0, 255]); // right: blue
        assert_eq!(at(0, 7), [0, 0, 0]); // bar
    }

    #[test]
    fn json_shape() {
        let f = PoseFrame { t_ms: 12.0, people: vec![Person { id: 3, score: 0.5, joints: [[0.1, 0.2, 0.9]; 17] }], ms: 4.0, width: 640, height: 480 };
        let j = Pose::to_json(&f);
        assert!(j.starts_with("{\"t\":12.0,\"ms\":4.0,\"w\":640,\"h\":480,\"people\":[{\"id\":3,\"score\":0.500,\"joints\":[[0.1000,0.2000,0.900],"));
        assert!(j.ends_with("]}]}"));
    }
}
