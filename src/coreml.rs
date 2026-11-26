//! Core ML backend (feature `coreml`, Apple only): MoveNet MultiPose, the face landmark net and BlazePose on the Neural
//! Engine (compute units CPU + ANE: no GPU time, so a GPU-heavy game keeps the whole GPU). The models are the same graph
//! and weights as the burn path, converted by tools/coreml_ane.py (fp16, iOS 17 / macOS 14 target), and return the same
//! head tensors, so decode, tracking and One Euro are shared with the other backends.
//!
//! Two input layouts, told apart by the model's own input description:
//! - Body v2 (shipped): the model takes an IMAGE: the camera frame (BGRA or RGBA) is letterboxed by vImage straight into
//!   a reused IOSurface-backed CVPixelBuffer and Core ML converts the pixels (no float copy of ours).
//! - Crop models (shipped): float32 NCHW RGB 0..255 at fixed batches 1 and 4, as one multifunction package (functions
//!   b1, b4) or one package per batch; our bilinear sampler writes each crop straight into the input planes, one crop
//!   per thread.
//! - Also understood, not shipped: NHWC4 BGRA crop models ([B, 256, 256, 4]) fed by a vImage affine warp + vDSP. Measured
//!   (2026-11-25, 4 people): the warp cost more CPU than our sampler on upscaled face crops, the 4-channel input made the
//!   nets slower on the ANE, and the resampling moved head angles by ~6 deg vs the burn path.
//! - Body v1: float32 NCHW from our own letterbox (kept for A/B runs).
//!
//! A camera CVPixelBuffer could go in without the BGRA copy that capture.rs makes today: pass it to the image input
//! when the frame is already the model's size, or vImage-scale from its base address as here.
use crate::decode::{self, Heads, OUT};
use std::ffi::{CString, c_char, c_int, c_long, c_void};
use std::path::Path;

unsafe extern "C" {
    fn pc_ml_load(path: *const c_char, cache_dir: *const c_char, units: c_int, func: *const c_char, err: *mut c_char, n: c_int) -> *mut c_void;
    fn pc_ml_free(h: *mut c_void);
    fn pc_ml_multifunction() -> c_int;
    fn pc_ml_input_info(h: *mut c_void, name: *const c_char, is_image: *mut c_int, shape: *mut c_long, rank: *mut c_int,
                        batches: *mut c_long, nb: *mut c_int) -> c_int;
    fn pc_ml_predict(h: *mut c_void, in_name: *const c_char, x: *mut f32, shape: *const c_long, rank: c_int, n_out: c_int,
                     out_names: *const *const c_char, outs: *const *mut f32, caps: *const c_long, lens: *mut c_long,
                     err: *mut c_char, n: c_int) -> c_int;
    fn pc_ml_predict_frame(h: *mut c_void, in_name: *const c_char, px: *const u8, w: c_int, h: c_int, stride: c_long, rgba: c_int,
                           side: c_int, geom: *mut f32, n_out: c_int, out_names: *const *const c_char, outs: *const *mut f32,
                           caps: *const c_long, lens: *mut c_long, err: *mut c_char, n: c_int) -> c_int;
    fn pc_warp_crops(px: *const u8, w: c_int, h: c_int, stride: c_long, rgba: c_int, n: c_int, affine: *const f32, size: c_int,
                     dst: *mut u8, off: f32, inv: c_int) -> c_long;
    fn pc_u8_to_f32(src: *const u8, dst: *mut f32, n: c_long);
}

/// Which Core ML compute units to ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    CpuAndNe = 0,
    CpuOnly = 1,
    CpuAndGpu = 2,
    All = 3,
}

fn err_str(b: &[c_char]) -> String {
    let v: Vec<u8> = b.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
    String::from_utf8_lossy(&v).into_owned()
}

/// A model's input "x" or "image", as the model describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputInfo {
    pub name: String,
    /// An image input (body v2): shape = [height, width].
    pub image: bool,
    /// Default shape.
    pub shape: Vec<usize>,
    /// Enumerated first dimensions (empty = the default shape only).
    pub batches: Vec<usize>,
}

/// True when this OS loads multifunction packages (the v2 crop models): macOS 15 / iOS 18 or later.
pub fn multifunction_supported() -> bool {
    unsafe { pc_ml_multifunction() != 0 }
}

/// One loaded Core ML model. Predictions are made from one thread at a time (`&mut self`).
pub struct Model {
    h: *mut c_void,
    pub input: InputInfo,
}
// MLModel is thread-safe for predictions; we only ever use it from one owner at a time.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { pc_ml_free(self.h) }
    }
}

/// Output names and float capacities, as C arrays for one call.
struct Outs {
    _names: Vec<CString>,
    nptr: Vec<*const c_char>,
    bufs: Vec<Vec<f32>>,
    caps: Vec<c_long>,
    lens: Vec<c_long>,
}
impl Outs {
    fn new(outs: &[(&str, usize)]) -> Outs {
        let names: Vec<CString> = outs.iter().map(|(n, _)| CString::new(*n).unwrap()).collect();
        let nptr = names.iter().map(|n| n.as_ptr()).collect();
        Outs {
            _names: names,
            nptr,
            bufs: outs.iter().map(|(_, cap)| vec![0f32; *cap]).collect(),
            caps: outs.iter().map(|(_, c)| *c as c_long).collect(),
            lens: vec![0; outs.len()],
        }
    }
    fn finish(mut self) -> Vec<Vec<f32>> {
        for (b, l) in self.bufs.iter_mut().zip(&self.lens) {
            b.truncate(*l as usize);
        }
        self.bufs
    }
}

impl Model {
    /// `path`: an .mlpackage (compiled once into `cache_dir`/<name>.mlmodelc) or an .mlmodelc.
    pub fn load(path: &Path, cache_dir: Option<&Path>, units: Units) -> Result<Model, String> {
        Self::load_fn(path, cache_dir, units, None)
    }

    /// `func`: one function of a multifunction package (macOS 15 / iOS 18), e.g. "b1" / "b4".
    pub fn load_fn(path: &Path, cache_dir: Option<&Path>, units: Units, func: Option<&str>) -> Result<Model, String> {
        let p = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let c = cache_dir.map(|d| CString::new(d.to_string_lossy().as_bytes()).unwrap());
        let fc = func.map(|f| CString::new(f).unwrap());
        let mut err = [0 as c_char; 512];
        let h = unsafe {
            pc_ml_load(p.as_ptr(), c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), units as c_int,
                       fc.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), err.as_mut_ptr(), 512)
        };
        if h.is_null() {
            return Err(format!("coreml: {}", err_str(&err)));
        }
        let mut m = Model { h, input: InputInfo { name: String::new(), image: false, shape: vec![], batches: vec![] } };
        m.input = ["image", "x"]
            .iter()
            .find_map(|n| m.describe(n))
            .ok_or_else(|| format!("coreml: {} has no input named image or x", path.display()))?;
        Ok(m)
    }

    fn describe(&self, name: &str) -> Option<InputInfo> {
        let cn = CString::new(name).ok()?;
        let (mut img, mut rank, mut nb) = (0 as c_int, 0 as c_int, 0 as c_int);
        let mut shape = [0 as c_long; 8];
        let mut b = [0 as c_long; 8];
        let r = unsafe { pc_ml_input_info(self.h, cn.as_ptr(), &mut img, shape.as_mut_ptr(), &mut rank, b.as_mut_ptr(), &mut nb) };
        (r == 0).then(|| InputInfo {
            name: name.into(),
            image: img != 0,
            shape: shape[..rank as usize].iter().map(|v| *v as usize).collect(),
            batches: b[..nb as usize].iter().map(|v| *v as usize).collect(),
        })
    }

    /// Run with float input `x` of `shape` (dense f32); returns each named output, dense, row-major.
    pub fn predict(&mut self, x: &mut [f32], shape: &[usize], outs: &[(&str, usize)]) -> Result<Vec<Vec<f32>>, String> {
        assert_eq!(shape.iter().product::<usize>(), x.len());
        let shp: Vec<c_long> = shape.iter().map(|&s| s as c_long).collect();
        let mut o = Outs::new(outs);
        let bptr: Vec<*mut f32> = o.bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut err = [0 as c_char; 512];
        let input = CString::new(self.input.name.as_str()).unwrap();
        let r = unsafe {
            pc_ml_predict(self.h, input.as_ptr(), x.as_mut_ptr(), shp.as_ptr(), shp.len() as c_int, outs.len() as c_int, o.nptr.as_ptr(),
                          bptr.as_ptr(), o.caps.as_ptr(), o.lens.as_mut_ptr(), err.as_mut_ptr(), 512)
        };
        if r != 0 {
            return Err(format!("coreml: {}", err_str(&err)));
        }
        Ok(o.finish())
    }

    /// Image-input models: a 4-byte-per-pixel frame letterboxed into the input (side x side); returns the outputs and the
    /// letterbox (scale, pad_x, pad_y).
    pub fn predict_frame(&mut self, f: &FrameRef, side: usize, outs: &[(&str, usize)]) -> Result<(Vec<Vec<f32>>, (f32, f32, f32)), String> {
        let mut o = Outs::new(outs);
        let bptr: Vec<*mut f32> = o.bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut err = [0 as c_char; 512];
        let mut g = [0f32; 3];
        let input = CString::new(self.input.name.as_str()).unwrap();
        let r = unsafe {
            pc_ml_predict_frame(self.h, input.as_ptr(), f.px.as_ptr(), f.width as c_int, f.height as c_int, f.stride as c_long, f.rgba as c_int,
                                side as c_int, g.as_mut_ptr(), outs.len() as c_int, o.nptr.as_ptr(), bptr.as_ptr(), o.caps.as_ptr(),
                                o.lens.as_mut_ptr(), err.as_mut_ptr(), 512)
        };
        if r != 0 {
            return Err(format!("coreml: {}", err_str(&err)));
        }
        Ok((o.finish(), (g[0], g[1], g[2])))
    }
}

/// A 4-byte-per-pixel frame (the parts of native::Frame the Core ML path needs).
pub struct FrameRef<'a> {
    pub px: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    /// RGBA (else BGRA)
    pub rgba: bool,
}

/// RGB u8 HWC square images -> float32 NCHW 0..255 (the v1 models normalise inside).
pub fn hwc_to_nchw(rgb: &[u8], n: usize, out: &mut Vec<f32>) {
    let p = n * n;
    out.clear();
    out.resize(3 * p * (rgb.len() / (3 * p)), 0.0);
    for (b, img) in rgb.chunks_exact(3 * p).enumerate() {
        let o = &mut out[b * 3 * p..(b + 1) * 3 * p];
        for (i, px) in img.chunks_exact(3).enumerate() {
            o[i] = px[0] as f32;
            o[p + i] = px[1] as f32;
            o[2 * p + i] = px[2] as f32;
        }
    }
}

/// The body model on Core ML: fixed input side (256 for the shipped model).
pub struct Body {
    m: Model,
    pub side: usize,
    x: Vec<f32>,
}

const HEADS: [(&str, usize); 6] = [("center", 1), ("kpt_heat", 17), ("kpt_regress", 34), ("kpt_offset", 34), ("box_scale", 2), ("box_offset", 2)];

impl Body {
    pub fn load(pkg: &Path, cache_dir: Option<&Path>, units: Units, side: usize) -> Result<Body, String> {
        let m = Model::load(pkg, cache_dir, units)?;
        let side = if m.input.image { m.input.shape[0] } else { side };
        Ok(Body { m, side, x: Vec::new() })
    }

    /// The model takes the camera frame itself (v2): use `run_frame`.
    pub fn takes_frames(&self) -> bool {
        self.m.input.image
    }

    fn rows(&self, v: &[Vec<f32>]) -> Result<Vec<[f32; OUT]>, String> {
        let g = self.side / 4;
        for ((n, c), o) in HEADS.iter().zip(v) {
            if o.len() != c * g * g {
                return Err(format!("coreml body: {n} has {} values, expected {}", o.len(), c * g * g));
            }
        }
        let hd = Heads { h: g, w: g, hwc: false, center: &v[0], kpt_heat: &v[1], kpt_regress: &v[2], kpt_offset: &v[3], box_scale: &v[4], box_offset: &v[5] };
        Ok(decode::decode(&hd))
    }

    fn outs(&self) -> Vec<(&'static str, usize)> {
        let g = self.side / 4;
        HEADS.iter().map(|(n, c)| (*n, c * g * g)).collect()
    }

    /// Letterboxed RGB (side x side x 3) -> the model's [6, 56] rows, as MoveNet::run (v1 models; v2 letterboxes the
    /// RGB into its image input first).
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<[f32; OUT]>, String> {
        let s = self.side;
        if rgb.len() != s * s * 3 {
            return Err(format!("coreml body: input is {} bytes, the model takes {s}x{s}x3", rgb.len()));
        }
        if self.m.input.image {
            let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
            let f = FrameRef { px: &rgba, width: s, height: s, stride: s * 4, rgba: true };
            return Ok(self.run_frame(&f)?.0);
        }
        let mut x = std::mem::take(&mut self.x);
        hwc_to_nchw(rgb, s, &mut x);
        let outs = self.outs();
        let r = self.m.predict(&mut x, &[1, 3, s, s], &outs);
        self.x = x;
        self.rows(&r?)
    }

    /// v2: the frame letterboxed by vImage into the model's image input; rows + (scale, pad_x, pad_y).
    pub fn run_frame(&mut self, f: &FrameRef) -> Result<(Vec<[f32; OUT]>, (f32, f32, f32)), String> {
        let outs = self.outs();
        let (v, g) = self.m.predict_frame(f, self.side, &outs)?;
        Ok((self.rows(&v)?, g))
    }
}

/// How our crop map is handed to vImage's affine warp: `inv` = pass frame -> crop (else crop -> frame), `off` = a pixel
/// shift, `flip` = bottom-up y on both sides. Checked by tests::warp_matches_the_reference_sampler, which tries them all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpCfg {
    pub inv: bool,
    pub off: f32,
    pub flip: bool,
}
/// Measured (warp test): vImage's affine warp works bottom-up (y flipped), with the frame -> crop map; mean |diff| 0.68
/// of 255 vs our bilinear sampler (every other convention 1.2 or far worse).
pub const WARP: WarpCfg = WarpCfg { inv: true, off: 0.0, flip: true };

/// The crop's affine map, crop pixel (u, v) -> frame pixel (x, y), integer pixel centres: [a, b, c, d, tx, ty] with
/// x = a u + c v + tx, y = b u + d v + ty (crop::Crop::to_frame shifted by half a pixel on both sides).
#[cfg(any(feature = "face", feature = "blaze"))]
pub fn affine(c: &crate::crop::Crop) -> [f32; 6] {
    let s = c.side / crate::crop::SIZE as f32;
    let (co, sn) = (c.theta.cos(), c.theta.sin());
    let h = 0.5 - crate::crop::SIZE as f32 * 0.5;
    [co * s, sn * s, -sn * s, co * s, c.cx - 0.5 + (co * h - sn * h) * s, c.cy - 0.5 + (sn * h + co * h) * s]
}

/// Crops of a frame by vImage: n x 256 x 256 x 4 bytes, BGRA.
#[cfg(any(feature = "face", feature = "blaze"))]
pub fn warp(f: &FrameRef, crops: &[crate::crop::Crop], cfg: WarpCfg, out: &mut Vec<u8>) -> Result<(), String> {
    use crate::crop::SIZE;
    let s1 = SIZE as f32 - 1.0;
    let h1 = f.height as f32 - 1.0;
    let aff: Vec<f32> = crops
        .iter()
        .flat_map(|c| {
            let [a, b, c_, d, tx, ty] = affine(c);
            if cfg.flip { [a, -b, -c_, d, c_ * s1 + tx, h1 - d * s1 - ty] } else { [a, b, c_, d, tx, ty] }
        })
        .collect();
    out.clear();
    out.resize(crops.len() * SIZE * SIZE * 4, 0);
    let r = unsafe {
        pc_warp_crops(f.px.as_ptr(), f.width as c_int, f.height as c_int, f.stride as c_long, f.rgba as c_int, crops.len() as c_int,
                      aff.as_ptr(), SIZE as c_int, out.as_mut_ptr(), cfg.off, cfg.inv as c_int)
    };
    if r != 0 { Err(format!("coreml: vImage warp error {r}")) } else { Ok(()) }
}

/// A per-crop sub-model on Core ML (face landmarks, BlazePose), batched. v2: one package with enumerated batches
/// (e.g. 1 and 4), input [B, 256, 256, 4] float BGRA. v1: one package per fixed batch, input [B, 3, 256, 256] float
/// RGB. A frame's crops go to the smallest batch that holds them (padded with black crops: a batch costs the same);
/// more than the largest batch run in several calls.
#[cfg(any(feature = "face", feature = "blaze"))]
pub struct Crops {
    ms: Vec<Model>,
    /// (batch, model index), smallest batch first
    plan: Vec<(usize, usize)>,
    nhwc4: bool,
    /// output names and floats per crop
    outs: Vec<(&'static str, usize)>,
    x: Vec<f32>,
    pad: Vec<u8>,
    /// the last call's CPU time around predict (crops + layout) and the predict time, ms
    pub last_ms: (f32, f32),
}

#[cfg(any(feature = "face", feature = "blaze"))]
impl Crops {
    /// `pkgs`: (batch, package). A package listed under several batches is a multifunction package with one function
    /// per batch, named "b<batch>" (the shipped v2 crop models: b1 and b4). Otherwise the batch is a hint (the model's
    /// own input shape wins).
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units, outs: &[(&'static str, usize)]) -> Result<Crops, String> {
        let mut ms = Vec::new();
        let mut plan = Vec::new();
        let mut nhwc4 = None;
        for (i, (hint, p)) in pkgs.iter().enumerate() {
            let multi = pkgs.iter().filter(|(_, q)| q == p).count() > 1;
            let func = multi.then(|| format!("b{hint}"));
            let m = Model::load_fn(p, cache_dir, units, func.as_deref())?;
            let four = m.input.shape.len() == 4 && m.input.shape[3] == 4;
            if *nhwc4.get_or_insert(four) != four {
                return Err("coreml: crop packages mix input layouts".into());
            }
            if m.input.batches.is_empty() {
                plan.push((m.input.shape.first().copied().unwrap_or(*hint), i));
            } else {
                plan.extend(m.input.batches.iter().map(|b| (*b, i)));
            }
            ms.push(m);
        }
        if ms.is_empty() {
            return Err("coreml: no crop models".into());
        }
        plan.sort();
        plan.dedup_by_key(|p| p.0);
        Ok(Crops { ms, plan, nhwc4: nhwc4.unwrap_or(false), outs: outs.to_vec(), x: Vec::new(), pad: Vec::new(), last_ms: (0.0, 0.0) })
    }

    pub fn batches(&self) -> Vec<usize> {
        self.plan.iter().map(|p| p.0).collect()
    }

    /// The crops of frame `f` -> for each crop, each output's floats.
    pub fn run_frame(&mut self, f: &FrameRef, crops: &[crate::crop::Crop]) -> Result<Vec<Vec<Vec<f32>>>, String> {
        use crate::crop::SIZE;
        let (mut cpu, mut net) = (0f32, 0f32);
        let mut res = Vec::with_capacity(crops.len());
        let mut off = 0;
        while off < crops.len() {
            let left = crops.len() - off;
            let (batch, mi) = *self.plan.iter().find(|(b, _)| *b >= left).unwrap_or(self.plan.last().unwrap());
            let k = left.min(batch);
            let t0 = std::time::Instant::now();
            let mut pad = std::mem::take(&mut self.pad);
            let mut x = std::mem::take(&mut self.x);
            let shape;
            if self.nhwc4 {
                warp(f, &crops[off..off + k], WARP, &mut pad)?;
                pad.resize(batch * SIZE * SIZE * 4, 0);
                x.resize(pad.len(), 0.0);
                unsafe { pc_u8_to_f32(pad.as_ptr(), x.as_mut_ptr(), pad.len() as c_long) };
                shape = [batch, SIZE, SIZE, 4];
            } else {
                // straight into the model's float NCHW planes, one crop per thread (no u8 pass, no transpose)
                let (ri, bi) = if f.rgba { (0, 2) } else { (2, 0) };
                let per = 3 * SIZE * SIZE;
                x.resize(batch * per, 0.0);
                x[k * per..].fill(0.0);
                let cs = &crops[off..off + k];
                if k == 1 {
                    crate::crop::sample_planes(f.px, f.width, f.height, f.stride, ri, bi, &cs[0], &mut x[..per]);
                } else {
                    std::thread::scope(|sc| {
                        for (c, planes) in cs.iter().zip(x.chunks_mut(per)) {
                            sc.spawn(move || crate::crop::sample_planes(f.px, f.width, f.height, f.stride, ri, bi, c, planes));
                        }
                    });
                }
                shape = [batch, 3, SIZE, SIZE];
            }
            let t1 = std::time::Instant::now();
            let want: Vec<(&str, usize)> = self.outs.iter().map(|(n, c)| (*n, c * batch)).collect();
            let r = self.ms[mi].predict(&mut x, &shape, &want);
            let t2 = std::time::Instant::now();
            self.x = x;
            self.pad = pad;
            let v = r?;
            for ((n, c), o) in self.outs.iter().zip(&v) {
                if o.len() != c * batch {
                    return Err(format!("coreml: {n} has {} values, expected {}", o.len(), c * batch));
                }
            }
            for b in 0..k {
                res.push(self.outs.iter().zip(&v).map(|((_, c), o)| o[b * c..(b + 1) * c].to_vec()).collect());
            }
            cpu += (t1 - t0).as_secs_f32() * 1000.0;
            net += (t2 - t1).as_secs_f32() * 1000.0;
            off += k;
        }
        self.last_ms = (cpu, net);
        Ok(res)
    }
}

/// The face landmark net on Core ML (batched crops).
#[cfg(feature = "face")]
pub struct Face(pub Crops);

#[cfg(feature = "face")]
impl Face {
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units) -> Result<Face, String> {
        use crate::face::N_LM;
        Ok(Face(Crops::load(pkgs, cache_dir, units, &[("Identity", N_LM * 3), ("Identity_1", 1)])?))
    }

    /// The crops of frame `f` -> one result each (as FaceMesh::run).
    pub fn run_frame(&mut self, f: &FrameRef, crops: &[crate::crop::Crop]) -> Result<Vec<crate::face::FaceOut>, String> {
        Ok(self.0.run_frame(f, crops)?.into_iter().map(|o| crate::face::FaceOut {
            lm: o[0].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            presence: 1.0 / (1.0 + (-o[1][0]).exp()),
        }).collect())
    }
}

/// The BlazePose GHUM 3D landmark net on Core ML (batched crops).
#[cfg(feature = "blaze")]
pub struct Blaze(pub Crops);

#[cfg(feature = "blaze")]
impl Blaze {
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units) -> Result<Blaze, String> {
        use crate::blaze::N_OUT;
        Ok(Blaze(Crops::load(pkgs, cache_dir, units, &[("Identity", N_OUT * 5), ("Identity_1", 1), ("Identity_4", N_OUT * 3)])?))
    }

    /// The crops of frame `f` -> one result each (as BlazeNet::run; the presence is already a probability).
    pub fn run_frame(&mut self, f: &FrameRef, crops: &[crate::crop::Crop]) -> Result<Vec<crate::blaze::BlazeOut>, String> {
        Ok(self.0.run_frame(f, crops)?.into_iter().map(|o| crate::blaze::BlazeOut {
            lm: o[0].chunks_exact(5).map(|c| [c[0], c[1], c[2], c[3], c[4]]).collect(),
            presence: o[1][0],
            world: o[2].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        }).collect())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn hwc_to_nchw_planes() {
        let rgb = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; // 2x2
        let mut o = Vec::new();
        super::hwc_to_nchw(&rgb, 2, &mut o);
        assert_eq!(o, vec![1., 4., 7., 10., 2., 5., 8., 11., 3., 6., 9., 12.]);
    }

    /// The vImage warp against our bilinear sampler on a smooth frame. Prints the mean |diff| for every convention
    /// (direction, shift, y flip) so a wrong WARP shows which one fits, and asserts the chosen one is close and the best.
    #[cfg(any(feature = "face", feature = "blaze"))]
    #[test]
    fn warp_matches_the_reference_sampler() {
        use crate::crop::{Crop, SIZE};
        let (w, h) = (640usize, 480usize);
        let stride = w * 4 + 32;
        let mut px = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32, y as f32);
                let o = y * stride + x * 4;
                px[o] = (127.5 + 120.0 * (fx * 0.031 + fy * 0.017).sin()) as u8;
                px[o + 1] = (127.5 + 120.0 * (fy * 0.043).cos()) as u8;
                px[o + 2] = (127.5 + 120.0 * (fx * 0.023 - fy * 0.029).sin()) as u8;
                px[o + 3] = 255;
            }
        }
        let f = super::FrameRef { px: &px, width: w, height: h, stride, rgba: false };
        let crops = [
            Crop { cx: 320.0, cy: 240.0, side: 200.0, theta: 0.0 },
            Crop { cx: 300.0, cy: 200.0, side: 330.0, theta: 0.4 },
            Crop { cx: 380.0, cy: 260.0, side: 120.0, theta: -0.9 },
        ];
        let mut want = Vec::new();
        for c in &crops {
            crate::crop::sample(&px, w, h, stride, 2, 0, c, &mut want); // RGB
        }
        let diff = |got: &[u8]| -> f64 {
            let mut s = 0f64;
            for i in 0..crops.len() * SIZE * SIZE {
                for (ch, gi) in [(0usize, 2usize), (1, 1), (2, 0)] {
                    s += (want[i * 3 + ch] as f64 - got[i * 4 + gi] as f64).abs();
                }
            }
            s / (crops.len() * SIZE * SIZE * 3) as f64
        };
        let mut table = Vec::new();
        for inv in [true, false] {
            for flip in [false, true] {
                for off in [0.0f32, 0.5, -0.5] {
                    let cfg = super::WarpCfg { inv, off, flip };
                    let mut got = Vec::new();
                    super::warp(&f, &crops, cfg, &mut got).unwrap();
                    table.push((cfg, diff(&got)));
                }
            }
        }
        println!("WARP mean |diff| by convention: {table:?} (WARP = {:?})", super::WARP);
        let chosen = table.iter().find(|(c, _)| *c == super::WARP).unwrap().1;
        let best = table.iter().map(|t| t.1).fold(f64::MAX, f64::min);
        assert!(chosen <= best + 1e-9, "WARP is not the best convention: {table:?}");
        assert!(chosen < 2.0, "warp differs from the reference sampler by {chosen} on average: {table:?}");
    }
}
