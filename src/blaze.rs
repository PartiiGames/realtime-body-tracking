//! 3D body joints per person: MediaPipe Pose Landmarker's landmark net (BlazePose GHUM 3D; lite / full / heavy; the
//! model card says Apache-2.0) on burn, flex (CPU) or wgpu (Metal). tools/blaze_export.py turns the .task's
//! pose_landmarks_detector.tflite into blaze_<v>.spec.json + blaze_<v>.safetensors for this interpreter (only the paths
//! to the landmark outputs: the segmentation and heatmap heads are pruned).
//! Net: 256x256 RGB 0..1 crop -> 39 x (x, y, z, visibility, presence) in crop pixels, the pose presence (0..1), and
//! 39 x (x, y, z) WORLD metres, hip-centred (first 33 = BlazePose's body landmarks; 33, 34 = aux hip centre / body circle).
//! Pipeline per frame (Pose::world): no BlazePose detector; one crop per MoveNet person, MediaPipe-style (centre at the
//! hips, rotated so hips -> shoulders points up, square side 2.5 x the body-circle radius, i.e. the body circle plus 25%
//! margin), ALL crops in ONE batched forward and ONE readback; landmarks mapped back to the frame and world points
//! rotated by the crop angle (MediaPipe's WorldLandmarkProjectionCalculator).
use crate::crop::{Crop, SIZE};
use crate::skeleton;
use crate::st::St;
use burn::tensor::module::{conv2d, max_pool2d};
use burn::tensor::ops::{ConvOptions, MaxPoolOptions};
use burn::tensor::{Device, Tensor, TensorData, activation};
use std::collections::HashMap;

/// Landmarks the net outputs (33 body + 6 auxiliary).
pub const N_OUT: usize = 39;
/// BlazePose body landmarks.
pub const N: usize = 33;
pub const NAMES: [&str; N] = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer", "left_ear",
    "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index",
    "right_foot_index",
];
/// Left/right partner of each landmark (front camera mirroring).
pub const MIRROR: [usize; N] = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31];
/// BlazePose index of each MoveNet / COCO-17 joint (skeleton::NAMES order).
pub const COCO: [usize; skeleton::N] = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
/// MoveNet joint score needed to use a joint for the crop.
pub const MIN_JOINT: f32 = 0.3;
/// Pose presence below this = no 3D body for that person (MediaPipe's min_pose_presence_confidence default).
pub const MIN_PRESENCE: f32 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    None,
    Relu,
    Relu6,
}

#[derive(Clone, Debug)]
enum Op {
    /// pads: explicit [top, bottom, left, right] (a folded TFLite PAD) unless `same`
    Conv { x: usize, y: usize, w: String, b: Option<String>, k: [usize; 4], stride: [usize; 2], groups: usize, same: bool, pads: [usize; 4], act: Act },
    Add { a: usize, b: usize, y: usize, act: Act },
    Pad { x: usize, y: usize, pads: [usize; 4] },
    MaxPool { x: usize, y: usize, k: [usize; 2], stride: [usize; 2] },
    Sigmoid { x: usize, y: usize },
}

/// The landmark net on any burn Device (flex CPU, wgpu/Metal). Batch = number of crops.
pub struct BlazeNet {
    ops: Vec<Op>,
    w: HashMap<String, Tensor<4>>,
    v: HashMap<String, Tensor<1>>,
    last_use: HashMap<usize, usize>,
    /// landmarks [N,195,1,1], presence (after the graph's sigmoid) [N,1,1,1], world [N,117,1,1]
    lm: usize,
    flag: usize,
    world: usize,
    pub variant: String,
    dev: Device,
}

/// One crop's raw result: 39 x (x, y, z, visibility logit, presence logit) in crop pixels, the pose presence (0..1),
/// 39 x world (x, y, z) metres in the crop's axes (x right, y down, z away from the camera; hip-centred).
#[derive(Clone, Debug)]
pub struct BlazeOut {
    pub lm: Vec<[f32; 5]>,
    pub presence: f32,
    pub world: Vec<[f32; 3]>,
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
fn act(v: &serde_json::Value) -> Result<Act, String> {
    match v.as_str() {
        None => Ok(Act::None),
        Some("relu") => Ok(Act::Relu),
        Some("relu6") => Ok(Act::Relu6),
        Some(o) => Err(format!("blaze spec: unknown act {o}")),
    }
}
fn apply(t: Tensor<4>, a: Act) -> Tensor<4> {
    match a {
        Act::None => t,
        Act::Relu => activation::relu(t),
        Act::Relu6 => t.clamp(0.0, 6.0),
    }
}
/// TF SAME = ONNX SAME_UPPER: the extra pad at the end.
fn same_upper(n: usize, k: usize, s: usize) -> (usize, usize) {
    let out = n.div_ceil(s);
    let t = ((out - 1) * s + k).saturating_sub(n);
    (t / 2, t - t / 2)
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl BlazeNet {
    pub fn load(spec_json: &str, weights: &[u8], dev: &Device) -> Result<Self, String> {
        let spec: serde_json::Value = serde_json::from_str(spec_json).map_err(|e| format!("blaze spec: {e}"))?;
        let st = St::parse(weights)?;
        let mut ops = Vec::new();
        for o in spec["ops"].as_array().ok_or("blaze spec: ops")? {
            let (x, y) = (u(&o["x"]), u(&o["y"]));
            ops.push(match o["op"].as_str().unwrap_or("") {
                "conv" => Op::Conv {
                    x,
                    y,
                    w: o["w"].as_str().ok_or("conv w")?.into(),
                    b: o["b"].as_str().map(str::to_string),
                    k: arr(&o["k"]),
                    stride: arr(&o["stride"]),
                    groups: u(&o["groups"]).max(1),
                    same: o["auto_pad"] == "SAME_UPPER",
                    pads: arr(&o["pads"]),
                    act: act(&o["act"])?,
                },
                "add" => Op::Add { a: u(&o["a"]), b: u(&o["b"]), y, act: act(&o["act"])? },
                "pad" => Op::Pad { x, y, pads: arr(&o["pads"]) },
                "maxpool" => Op::MaxPool { x, y, k: arr(&o["k"]), stride: arr(&o["stride"]) },
                "sigmoid" => Op::Sigmoid { x, y },
                other => return Err(format!("blaze spec: unknown op {other}")),
            });
        }
        let get = |n: &str| st.tensors.get(n).ok_or_else(|| format!("blaze weights: missing {n}"));
        let (mut w, mut v) = (HashMap::new(), HashMap::new());
        for op in &ops {
            if let Op::Conv { w: wn, b, k, .. } = op {
                let (s, d) = get(wn)?;
                if s.as_slice() != k {
                    return Err(format!("blaze weights: {wn} {s:?} != {k:?}"));
                }
                w.insert(wn.clone(), Tensor::<4>::from_data(TensorData::new(d.clone(), s.clone()), dev));
                if let Some(b) = b {
                    let (s, d) = get(b)?;
                    v.insert(b.clone(), Tensor::<1>::from_data(TensorData::new(d.clone(), s.clone()), dev));
                }
            }
        }
        let outs = &spec["outputs"];
        let (lm, flag, world) = (u(&outs["Identity"]), u(&outs["Identity_1"]), u(&outs["Identity_4"]));
        let mut last_use = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            let ins = match op {
                Op::Add { a, b, .. } => vec![*a, *b],
                Op::Conv { x, .. } | Op::Pad { x, .. } | Op::MaxPool { x, .. } | Op::Sigmoid { x, .. } => vec![*x],
            };
            for t in ins {
                last_use.insert(t, i);
            }
        }
        for o in [lm, flag, world] {
            last_use.insert(o, usize::MAX);
        }
        let variant = spec["variant"].as_str().unwrap_or("?").to_string();
        Ok(BlazeNet { ops, w, v, last_use, lm, flag, world, variant, dev: dev.clone() })
    }

    /// N square RGB u8 crops (N * 256 * 256 * 3, HWC rows top-down) -> [N, 3, 256, 256] f32 0..1.
    pub fn input(&self, rgb: &[u8]) -> Tensor<4> {
        let p = SIZE * SIZE;
        let n = rgb.len() / (p * 3);
        assert!(n * p * 3 == rgb.len() && n > 0, "blaze input: N x 256 x 256 x 3");
        let mut v = vec![0f32; rgb.len()];
        for b in 0..n {
            for c in 0..3 {
                for i in 0..p {
                    v[(b * 3 + c) * p + i] = rgb[(b * p + i) * 3 + c] as f32 * (1.0 / 255.0);
                }
            }
        }
        Tensor::<4>::from_data(TensorData::new(v, vec![n, 3, SIZE, SIZE]), &self.dev)
    }

    /// Run the graph; returns every id in `keep` plus the three outputs.
    pub fn forward(&self, x: Tensor<4>, keep: &[usize]) -> HashMap<usize, Tensor<4>> {
        let mut env: HashMap<usize, Tensor<4>> = HashMap::new();
        let mut kept = HashMap::new();
        env.insert(0, x);
        for (i, op) in self.ops.iter().enumerate() {
            let mut get = |t: usize| {
                if self.last_use.get(&t) == Some(&i) && !keep.contains(&t) {
                    env.remove(&t).unwrap_or_else(|| panic!("blaze: tensor {t} missing"))
                } else {
                    env.get(&t).unwrap_or_else(|| panic!("blaze: tensor {t} missing")).clone()
                }
            };
            let (y, t) = match op {
                Op::Conv { x, y, w, b, k, stride, groups, same, pads, act } => {
                    let xt = get(*x);
                    let [_, _, h, wd] = xt.dims();
                    let padding = if *same { [same_upper(h, k[2], stride[0]), same_upper(wd, k[3], stride[1])] } else { [(pads[0], pads[1]), (pads[2], pads[3])] };
                    let o = ConvOptions { stride: *stride, padding, dilation: [1, 1], groups: *groups };
                    (*y, apply(conv2d(xt, self.w[w].clone(), b.as_ref().map(|b| self.v[b].clone()), o), *act))
                }
                Op::Add { a, b, y, act } => {
                    let p = get(*a);
                    let q = if a == b { p.clone() } else { get(*b) };
                    (*y, apply(p + q, *act))
                }
                Op::Pad { x, y, pads } => {
                    let xt = get(*x);
                    let [n, c, h, wd] = xt.dims();
                    let z = |hh: usize, ww: usize| Tensor::<4>::zeros([n, c, hh, ww], &self.dev);
                    let mut t = xt;
                    if pads[0] + pads[1] > 0 {
                        t = Tensor::cat(vec![z(pads[0], wd), t, z(pads[1], wd)], 2);
                    }
                    if pads[2] + pads[3] > 0 {
                        let hh = h + pads[0] + pads[1];
                        t = Tensor::cat(vec![z(hh, pads[2]), t, z(hh, pads[3])], 3);
                    }
                    (*y, t)
                }
                Op::MaxPool { x, y, k, stride } => (*y, max_pool2d(get(*x), MaxPoolOptions::new(*k).with_stride(*stride))),
                Op::Sigmoid { x, y } => (*y, activation::sigmoid(get(*x))),
            };
            if keep.contains(&y) {
                kept.insert(y, t.clone());
            }
            env.insert(y, t);
            env.retain(|id, _| self.last_use.get(id).is_some_and(|&l| l > i));
        }
        for o in [self.lm, self.flag, self.world] {
            kept.insert(o, env[&o].clone());
        }
        kept
    }

    pub fn output_ids(&self) -> (usize, usize, usize) {
        (self.lm, self.flag, self.world)
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// N crops -> N results, one forward and ONE readback (landmarks, presence and world packed in one tensor).
    pub async fn run(&self, rgb: &[u8]) -> Result<Vec<BlazeOut>, String> {
        let out = self.forward(self.input(rgb), &[]);
        let n = out[&self.lm].dims()[0];
        let lm = out[&self.lm].clone().reshape([n, N_OUT * 5]);
        let fl = out[&self.flag].clone().reshape([n, 1]);
        let wo = out[&self.world].clone().reshape([n, N_OUT * 3]);
        let all = Tensor::cat(vec![lm, fl, wo], 1).into_data_async().await.map_err(|e| format!("blaze readback: {e:?}"))?;
        let v = all.try_to_vec::<f32>().map_err(|e| format!("blaze readback: {e:?}"))?;
        let row = N_OUT * 8 + 1;
        Ok((0..n)
            .map(|b| {
                let r = &v[b * row..(b + 1) * row];
                BlazeOut {
                    lm: r[..N_OUT * 5].chunks_exact(5).map(|c| [c[0], c[1], c[2], c[3], c[4]]).collect(),
                    presence: r[N_OUT * 5], // the graph's own LOGISTIC already ran
                    world: r[N_OUT * 5 + 1..].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                }
            })
            .collect())
    }
}

/// The crop for one person from MoveNet joints in frame pixels ([x, y, score], skeleton order, NOT mirrored).
/// MediaPipe's pose ROI: centre at the hip midpoint, rotated so hips -> shoulders points up (crop -v), side = 2.5 x the
/// body-circle radius (the circle around the hip centre that holds the whole body, plus MediaPipe's 25% margin).
/// Radius = max(1.1 x the farthest confident joint, 1.7 x the hip-shoulder distance) so a crouch or missing legs still
/// get a full-body crop. None without a confident hip and shoulder.
pub fn crop_for(j: &[[f32; 3]; skeleton::N]) -> Option<Crop> {
    let ok = |k: usize| j[k][2] >= MIN_JOINT;
    let mid = |a: usize, b: usize| -> Option<(f32, f32)> {
        match (ok(a), ok(b)) {
            (true, true) => Some(((j[a][0] + j[b][0]) * 0.5, (j[a][1] + j[b][1]) * 0.5)),
            (true, false) => Some((j[a][0], j[a][1])),
            (false, true) => Some((j[b][0], j[b][1])),
            _ => None,
        }
    };
    let (hx, hy) = mid(11, 12)?;
    let (sx, sy) = mid(5, 6)?;
    let (ux, uy) = (sx - hx, sy - hy);
    let torso = (ux * ux + uy * uy).sqrt();
    if torso < 4.0 {
        return None;
    }
    let far = (0..skeleton::N).filter(|&k| ok(k)).map(|k| ((j[k][0] - hx).powi(2) + (j[k][1] - hy).powi(2)).sqrt()).fold(0f32, f32::max);
    let r = (1.1 * far).max(1.7 * torso);
    // crop +v (down) = -up, so +u = (cos t, sin t) with -sin t = -ux / torso, cos t = -uy / torso
    let theta = (ux / torso).atan2(-uy / torso);
    Some(Crop { cx: hx, cy: hy, side: 2.5 * r, theta })
}

/// One person's 3D body. Axes as the game sees the frame (mirror respected): +x image right, +y up, +z toward the
/// camera; metres, origin at the hip midpoint (BlazePose's world landmarks, rotated by the crop angle).
#[derive(Clone, Debug, PartialEq)]
pub struct Body3D {
    /// 33 BlazePose landmarks (NAMES order), metres.
    pub joints: [[f32; 3]; N],
    /// Visibility 0..1 per landmark (in frame and not occluded).
    pub vis: [f32; N],
    /// Image landmarks: x, y in 0..1 of the frame ((0,0) top left), and presence 0..1 (in frame).
    pub img: [[f32; 3]; N],
    /// Pose presence 0..1.
    pub presence: f32,
}

impl Body3D {
    /// Landmark names, `joints` order.
    pub const NAMES: [&'static str; N] = NAMES;
    /// The 17 MoveNet / COCO joints (skeleton::NAMES order), metres.
    pub fn coco(&self) -> [[f32; 3]; skeleton::N] {
        let mut o = [[0f32; 3]; skeleton::N];
        for (k, &b) in COCO.iter().enumerate() {
            o[k] = self.joints[b];
        }
        o
    }
}

/// A crop's raw output -> Body3D in frame terms. `w`, `h`: frame size in pixels.
pub fn body_from(c: &Crop, o: &BlazeOut, w: f32, h: f32, mirror: bool) -> Body3D {
    let (cs, sn) = (c.theta.cos(), c.theta.sin());
    let mut b = Body3D { joints: [[0f32; 3]; N], vis: [0f32; N], img: [[0f32; 3]; N], presence: o.presence };
    for k in 0..N {
        // world: crop axes (x right, y down, z away) -> image axes by the crop rotation -> +y up, +z toward the camera
        let [x, y, z] = o.world[k];
        let (xi, yi) = (cs * x - sn * y, sn * x + cs * y);
        let (fx, fy) = c.to_frame(o.lm[k][0], o.lm[k][1]);
        b.joints[k] = [xi, -yi, -z];
        b.vis[k] = sigmoid(o.lm[k][3]);
        b.img[k] = [fx / w, fy / h, sigmoid(o.lm[k][4])];
    }
    if mirror {
        let src = b.clone();
        for k in 0..N {
            let m = MIRROR[k];
            b.joints[k] = [-src.joints[m][0], src.joints[m][1], src.joints[m][2]];
            b.vis[k] = src.vis[m];
            b.img[k] = [1.0 - src.img[m][0], src.img[m][1], src.img[m][2]];
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_is_an_involution_and_swaps_sides() {
        for i in 0..N {
            assert_eq!(MIRROR[MIRROR[i]], i);
            let (a, b) = (NAMES[i], NAMES[MIRROR[i]]);
            assert_eq!(a.replace("left", "X").replace("right", "left").replace('X', "right"), b, "{a}");
        }
        for (k, &b) in COCO.iter().enumerate() {
            assert_eq!(skeleton::NAMES[k], NAMES[b]);
        }
    }

    fn upright() -> [[f32; 3]; skeleton::N] {
        // a standing person facing the camera, hips at (100, 200), shoulders 60 px above, ankles 100 px below
        let mut j = [[0f32; 3]; skeleton::N];
        let p: [(f32, f32); 17] = [
            (100.0, 115.0), (104.0, 111.0), (96.0, 111.0), (108.0, 113.0), (92.0, 113.0), (120.0, 140.0), (80.0, 140.0), (125.0, 170.0),
            (75.0, 170.0), (127.0, 198.0), (73.0, 198.0), (112.0, 200.0), (88.0, 200.0), (112.0, 250.0), (88.0, 250.0), (112.0, 300.0), (88.0, 300.0),
        ];
        for k in 0..17 {
            j[k] = [p[k].0, p[k].1, 0.9];
        }
        j
    }

    #[test]
    fn crop_for_an_upright_person_and_rotated() {
        let j = upright();
        let c = crop_for(&j).unwrap();
        assert!(c.theta.abs() < 1e-6 && (c.cx - 100.0).abs() < 1e-4 && (c.cy - 200.0).abs() < 1e-4, "{c:?}");
        // farthest = the ankles (sqrt(12^2 + 100^2) px); 1.1 x that > 1.7 x 60 (torso)
        assert!((c.side - 2.5 * 1.1 * 10144f32.sqrt()).abs() < 0.01, "{c:?}");
        // crop centre maps to the hips; the crop's top-centre maps straight up
        let (x, y) = c.to_frame(128.0, 0.0);
        assert!((x - 100.0).abs() < 1e-3 && y < 200.0);
        // the person lying with head to image +x (hips -> shoulders = +x): crop up must point to +x
        let mut r = j;
        for k in 0..17 {
            let (dx, dy) = (j[k][0] - 100.0, j[k][1] - 200.0);
            r[k] = [100.0 - dy, 200.0 + dx, 0.9]; // rotate by -90 deg in image axes: up (0,-1) -> (+1, 0)
        }
        let c = crop_for(&r).unwrap();
        let (x, y) = c.to_frame(128.0, 0.0);
        assert!(x > 150.0 && (y - 200.0).abs() < 1e-2, "{c:?} {x} {y}");
        let mut none = j;
        none[5][2] = 0.0;
        none[6][2] = 0.0;
        assert!(crop_for(&none).is_none());
    }

    #[test]
    fn body_axes_rotation_and_mirror() {
        // a world point at crop (x right, y down, z away) = (0, -0.5, 0.2): above the hips, behind them
        let mut o = BlazeOut { lm: vec![[128.0, 128.0, 0.0, 10.0, 10.0]; N_OUT], presence: 0.9, world: vec![[0.0; 3]; N_OUT] };
        o.world[0] = [0.0, -0.5, 0.2];
        o.world[11] = [0.1, -0.4, 0.0];
        let up = Crop { cx: 50.0, cy: 50.0, side: 100.0, theta: 0.0 };
        let b = body_from(&up, &o, 100.0, 100.0, false);
        assert_eq!(b.joints[0], [0.0, 0.5, -0.2]);
        assert!((b.img[0][0] - 0.5).abs() < 1e-6 && b.vis[0] > 0.99);
        // crop rotated so its up points to image +x (theta = +90 deg: +u = +y down, +v = -x): the head is at +x
        let side = Crop { theta: std::f32::consts::FRAC_PI_2, ..up };
        let b = body_from(&side, &o, 100.0, 100.0, false);
        assert!((b.joints[0][0] - 0.5).abs() < 1e-6 && b.joints[0][1].abs() < 1e-6, "{:?}", b.joints[0]);
        // mirror: x flips and left/right swap
        let m = body_from(&up, &o, 100.0, 100.0, true);
        assert!((m.joints[12][0] + 0.1).abs() < 1e-6 && (m.joints[12][1] - 0.4).abs() < 1e-6, "{:?}", m.joints[12]);
        assert_eq!(m.joints[11], [0.0, 0.0, 0.0]);
    }
}
