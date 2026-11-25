//! Core ML backend (feature `coreml`, Apple only): MoveNet MultiPose, the face landmark net and BlazePose on the Neural Engine
//! (compute units CPU + ANE: no GPU time, so a GPU-heavy game keeps the whole GPU). The models are the same graph and
//! weights as the burn path, converted by tools/coreml_ane.py (fp16, iOS 17 / macOS 14 target), and return the same
//! head tensors, so decode, tracking and One Euro are shared with the other backends.
//! Input today is our letterboxed RGB buffer as float32 NCHW 0..255 (normalisation is inside the model). Later the
//! camera's CVPixelBuffer can go straight in: convert with an ImageType (BGRA) input, letterbox / scale with vImage or
//! a CoreImage lanczos into an IOSurface-backed CVPixelBuffer, and pass MLFeatureValue(pixelBuffer:): no float copy.
use crate::decode::{self, Heads, OUT};
use std::ffi::{CString, c_char, c_int, c_long, c_void};
use std::path::Path;

unsafe extern "C" {
    fn pc_ml_load(path: *const c_char, cache_dir: *const c_char, units: c_int, err: *mut c_char, n: c_int) -> *mut c_void;
    fn pc_ml_free(h: *mut c_void);
    fn pc_ml_predict(h: *mut c_void, in_name: *const c_char, x: *mut f32, shape: *const c_long, rank: c_int, n_out: c_int,
                     out_names: *const *const c_char, outs: *const *mut f32, caps: *const c_long, lens: *mut c_long,
                     err: *mut c_char, n: c_int) -> c_int;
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

/// One loaded Core ML model. Predictions are made from one thread at a time (`&mut self`).
pub struct Model {
    h: *mut c_void,
}
// MLModel is thread-safe for predictions; we only ever use it from one owner at a time.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { pc_ml_free(self.h) }
    }
}

impl Model {
    /// `path`: an .mlpackage (compiled once into `cache_dir`/<name>.mlmodelc) or an .mlmodelc.
    pub fn load(path: &Path, cache_dir: Option<&Path>, units: Units) -> Result<Model, String> {
        let p = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let c = cache_dir.map(|d| CString::new(d.to_string_lossy().as_bytes()).unwrap());
        let mut err = [0 as c_char; 512];
        let h = unsafe { pc_ml_load(p.as_ptr(), c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()), units as c_int, err.as_mut_ptr(), 512) };
        if h.is_null() { Err(format!("coreml: {}", err_str(&err))) } else { Ok(Model { h }) }
    }

    /// Run with input "x" of `shape` (dense f32); returns each named output, dense, row-major.
    pub fn predict(&mut self, x: &mut [f32], shape: &[usize], outs: &[(&str, usize)]) -> Result<Vec<Vec<f32>>, String> {
        assert_eq!(shape.iter().product::<usize>(), x.len());
        let shp: Vec<c_long> = shape.iter().map(|&s| s as c_long).collect();
        let names: Vec<CString> = outs.iter().map(|(n, _)| CString::new(*n).unwrap()).collect();
        let nptr: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        let mut bufs: Vec<Vec<f32>> = outs.iter().map(|(_, cap)| vec![0f32; *cap]).collect();
        let bptr: Vec<*mut f32> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let caps: Vec<c_long> = outs.iter().map(|(_, c)| *c as c_long).collect();
        let mut lens = vec![0 as c_long; outs.len()];
        let mut err = [0 as c_char; 512];
        let input = CString::new("x").unwrap();
        let r = unsafe {
            pc_ml_predict(self.h, input.as_ptr(), x.as_mut_ptr(), shp.as_ptr(), shp.len() as c_int, outs.len() as c_int, nptr.as_ptr(),
                          bptr.as_ptr(), caps.as_ptr(), lens.as_mut_ptr(), err.as_mut_ptr(), 512)
        };
        if r != 0 {
            return Err(format!("coreml: {}", err_str(&err)));
        }
        for (b, l) in bufs.iter_mut().zip(lens) {
            b.truncate(l as usize);
        }
        Ok(bufs)
    }
}

/// RGB u8 HWC square image -> float32 NCHW 0..255 (the models normalise inside).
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
        Ok(Body { m: Model::load(pkg, cache_dir, units)?, side, x: Vec::new() })
    }

    /// Letterboxed RGB (side x side x 3) -> the model's [6, 56] rows, as MoveNet::run.
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<[f32; OUT]>, String> {
        let s = self.side;
        if rgb.len() != s * s * 3 {
            return Err(format!("coreml body: input is {} bytes, the model takes {s}x{s}x3", rgb.len()));
        }
        let mut x = std::mem::take(&mut self.x);
        hwc_to_nchw(rgb, s, &mut x);
        let g = s / 4;
        let outs: Vec<(&str, usize)> = HEADS.iter().map(|(n, c)| (*n, c * g * g)).collect();
        let r = self.m.predict(&mut x, &[1, 3, s, s], &outs);
        self.x = x;
        let v = r?;
        for ((n, c), o) in HEADS.iter().zip(&v) {
            if o.len() != c * g * g {
                return Err(format!("coreml body: {n} has {} values, expected {}", o.len(), c * g * g));
            }
        }
        let hd = Heads { h: g, w: g, hwc: false, center: &v[0], kpt_heat: &v[1], kpt_regress: &v[2], kpt_offset: &v[3], box_scale: &v[4], box_offset: &v[5] };
        Ok(decode::decode(&hd))
    }
}

/// A per-crop sub-model on Core ML (face landmarks, BlazePose), batched. Each model takes a fixed [B, 3, 256, 256]
/// (shipped: B = 1 and B = 4); a frame's crops go to the smallest model that holds them (padded with black crops: a
/// batch costs the same), more than the largest B run in several batches.
#[cfg(any(feature = "face", feature = "blaze"))]
pub struct Crops {
    /// (batch, model), smallest batch first
    ms: Vec<(usize, Model)>,
    /// output names and floats per crop
    outs: Vec<(&'static str, usize)>,
    x: Vec<f32>,
    pad: Vec<u8>,
}

#[cfg(any(feature = "face", feature = "blaze"))]
impl Crops {
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units, outs: &[(&'static str, usize)]) -> Result<Crops, String> {
        let mut ms = Vec::new();
        for (b, p) in pkgs {
            ms.push((*b, Model::load(p, cache_dir, units)?));
        }
        if ms.is_empty() {
            return Err("coreml: no crop models".into());
        }
        ms.sort_by_key(|(b, _)| *b);
        Ok(Crops { ms, outs: outs.to_vec(), x: Vec::new(), pad: Vec::new() })
    }

    /// N crops (N x 256 x 256 x 3 RGB u8) -> for each crop, each output's floats.
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<Vec<Vec<f32>>>, String> {
        use crate::crop::SIZE;
        let per = SIZE * SIZE * 3;
        let mut left = rgb.len() / per;
        let mut res = Vec::with_capacity(left);
        let mut off = 0;
        while left > 0 {
            let i = self.ms.iter().position(|(b, _)| *b >= left).unwrap_or(self.ms.len() - 1);
            let batch = self.ms[i].0;
            let k = left.min(batch);
            let mut pad = std::mem::take(&mut self.pad);
            pad.clear();
            pad.extend_from_slice(&rgb[off * per..(off + k) * per]);
            pad.resize(per * batch, 0);
            let mut x = std::mem::take(&mut self.x);
            hwc_to_nchw(&pad, SIZE, &mut x);
            let want: Vec<(&str, usize)> = self.outs.iter().map(|(n, c)| (*n, c * batch)).collect();
            let r = self.ms[i].1.predict(&mut x, &[batch, 3, SIZE, SIZE], &want);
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
            off += k;
            left -= k;
        }
        Ok(res)
    }
}

/// The face landmark net on Core ML (batched crops).
#[cfg(feature = "face")]
pub struct Face(Crops);

#[cfg(feature = "face")]
impl Face {
    /// `pkgs`: (batch, .mlpackage path) for each shipped batch size.
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units) -> Result<Face, String> {
        use crate::face::N_LM;
        Ok(Face(Crops::load(pkgs, cache_dir, units, &[("Identity", N_LM * 3), ("Identity_1", 1)])?))
    }

    /// N crops -> N results (as FaceMesh::run).
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<crate::face::FaceOut>, String> {
        Ok(self.0.run(rgb)?.into_iter().map(|o| crate::face::FaceOut {
            lm: o[0].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            presence: 1.0 / (1.0 + (-o[1][0]).exp()),
        }).collect())
    }
}

/// The BlazePose GHUM 3D landmark net on Core ML (batched crops).
#[cfg(feature = "blaze")]
pub struct Blaze(Crops);

#[cfg(feature = "blaze")]
impl Blaze {
    pub fn load(pkgs: &[(usize, &Path)], cache_dir: Option<&Path>, units: Units) -> Result<Blaze, String> {
        use crate::blaze::N_OUT;
        Ok(Blaze(Crops::load(pkgs, cache_dir, units, &[("Identity", N_OUT * 5), ("Identity_1", 1), ("Identity_4", N_OUT * 3)])?))
    }

    /// N crops -> N results (as BlazeNet::run; the presence is already a probability: the graph's LOGISTIC ran).
    pub fn run(&mut self, rgb: &[u8]) -> Result<Vec<crate::blaze::BlazeOut>, String> {
        Ok(self.0.run(rgb)?.into_iter().map(|o| crate::blaze::BlazeOut {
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
}
