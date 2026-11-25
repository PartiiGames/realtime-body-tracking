//! PROTOTYPE per-person head pose (yaw / pitch / roll), not wired into the default frame path.
//! Model: MediaPipe Face Landmarker's face landmark net (face_landmarks_detector.tflite: 256x256 RGB 0..1 crop ->
//! 478 3D landmarks in crop pixels + a face-presence logit). Weights: Apache-2.0 per Google's model card "MediaPipe
//! FaceMesh" (2022-09-15, page 1: "LICENSED UNDER Apache License, Version 2.0"); see NOTICE. tools/face_export.py turns the .tflite into face.spec.json + face.safetensors for this interpreter.
//! Pipeline per frame: one rotation-aligned square crop per MoveNet person (eyes / ears / nose / shoulders), ALL crops
//! in ONE batched forward and ONE readback, landmarks mapped back to frame pixels, then a rotation fit (Horn's
//! quaternion method, scale free) of a rigid landmark subset to MediaPipe's canonical face (face_canonical.rs).
//! Angles in degrees, image convention (as the game sees the frame): yaw + = face turned toward image +x,
//! pitch + = face up, roll + = head tilted toward image +x (top of head moves to +x).
use crate::face_canonical::CANON;
use crate::skeleton;
use crate::st::St;
use burn::tensor::module::{conv2d, max_pool2d};
use burn::tensor::ops::{ConvOptions, MaxPoolOptions};
use burn::tensor::{Device, Tensor, TensorData, activation};
use std::collections::HashMap;

pub const SIZE: usize = 256;
pub const N_LM: usize = 478;

#[derive(Clone, Debug)]
enum Op {
    Conv { x: usize, y: usize, w: String, b: Option<String>, k: [usize; 4], stride: [usize; 2], groups: usize, same: bool },
    Prelu { x: usize, y: usize, a: String },
    Add { a: usize, b: usize, y: usize },
    MaxPool { x: usize, y: usize, k: [usize; 2], stride: [usize; 2] },
    PadC { x: usize, y: usize, c: usize },
    Sigmoid { x: usize, y: usize },
}

/// The face landmark net on any burn Device (flex CPU, wgpu/Metal). Batch = number of crops.
pub struct FaceMesh {
    ops: Vec<Op>,
    w: HashMap<String, Tensor<4>>,
    v: HashMap<String, Tensor<1>>,
    last_use: HashMap<usize, usize>,
    /// landmarks [N,1434,1,1], presence logit [N,1,1,1]
    lm: usize,
    flag: usize,
    dev: Device,
}

/// One crop's raw result: 478 landmarks (x, y in crop pixels 0..256, z same scale, smaller = nearer) and presence 0..1.
#[derive(Clone, Debug)]
pub struct FaceOut {
    pub lm: Vec<[f32; 3]>,
    pub presence: f32,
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
/// TF SAME = ONNX SAME_UPPER: the extra pad at the end.
fn same_upper(n: usize, k: usize, s: usize) -> (usize, usize) {
    let out = n.div_ceil(s);
    let t = ((out - 1) * s + k).saturating_sub(n);
    (t / 2, t - t / 2)
}

impl FaceMesh {
    pub fn load(spec_json: &str, weights: &[u8], dev: &Device) -> Result<Self, String> {
        let spec: serde_json::Value = serde_json::from_str(spec_json).map_err(|e| format!("face spec: {e}"))?;
        let st = St::parse(weights)?;
        let mut ops = Vec::new();
        for o in spec["ops"].as_array().ok_or("face spec: ops")? {
            let (x, y) = (u(&o["x"]), u(&o["y"]));
            ops.push(match o["op"].as_str().unwrap_or("") {
                "conv" => Op::Conv {
                    x, y,
                    w: o["w"].as_str().ok_or("conv w")?.into(),
                    b: o["b"].as_str().map(str::to_string),
                    k: arr(&o["k"]), stride: arr(&o["stride"]), groups: u(&o["groups"]).max(1), same: o["auto_pad"] == "SAME_UPPER",
                },
                "prelu" => Op::Prelu { x, y, a: o["a"].as_str().ok_or("prelu a")?.into() },
                "add" => Op::Add { a: u(&o["a"]), b: u(&o["b"]), y },
                "maxpool" => Op::MaxPool { x, y, k: arr(&o["k"]), stride: arr(&o["stride"]) },
                "padc" => Op::PadC { x, y, c: u(&o["c"]) },
                "sigmoid" => Op::Sigmoid { x, y },
                other => return Err(format!("face spec: unknown op {other}")),
            });
        }
        let get = |n: &str| st.tensors.get(n).ok_or_else(|| format!("face weights: missing {n}"));
        let (mut w, mut v) = (HashMap::new(), HashMap::new());
        for op in &ops {
            match op {
                Op::Conv { w: wn, b, k, .. } => {
                    let (s, d) = get(wn)?;
                    if s.as_slice() != k {
                        return Err(format!("face weights: {wn} {s:?} != {k:?}"));
                    }
                    w.insert(wn.clone(), Tensor::<4>::from_data(TensorData::new(d.clone(), s.clone()), dev));
                    if let Some(b) = b {
                        let (s, d) = get(b)?;
                        v.insert(b.clone(), Tensor::<1>::from_data(TensorData::new(d.clone(), s.clone()), dev));
                    }
                }
                Op::Prelu { a, .. } => {
                    let (s, d) = get(a)?;
                    v.insert(a.clone(), Tensor::<1>::from_data(TensorData::new(d.clone(), s.clone()), dev));
                }
                _ => {}
            }
        }
        let outs = &spec["outputs"];
        let (lm, flag) = (u(&outs["Identity"]), u(&outs["Identity_1"]));
        let mut last_use = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            let ins = match op {
                Op::Add { a, b, .. } => vec![*a, *b],
                Op::Conv { x, .. } | Op::Prelu { x, .. } | Op::MaxPool { x, .. } | Op::PadC { x, .. } | Op::Sigmoid { x, .. } => vec![*x],
            };
            for t in ins {
                last_use.insert(t, i);
            }
        }
        last_use.insert(lm, usize::MAX);
        last_use.insert(flag, usize::MAX);
        Ok(FaceMesh { ops, w, v, last_use, lm, flag, dev: dev.clone() })
    }

    /// N square RGB u8 crops (N * 256 * 256 * 3, HWC rows top-down) -> [N, 3, 256, 256] f32 0..1.
    pub fn input(&self, rgb: &[u8]) -> Tensor<4> {
        let p = SIZE * SIZE;
        let n = rgb.len() / (p * 3);
        assert!(n * p * 3 == rgb.len() && n > 0, "face input: N x 256 x 256 x 3");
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

    /// Run the graph; returns every id in `keep` plus the landmark and presence outputs.
    pub fn forward(&self, x: Tensor<4>, keep: &[usize]) -> HashMap<usize, Tensor<4>> {
        let mut env: HashMap<usize, Tensor<4>> = HashMap::new();
        let mut kept = HashMap::new();
        env.insert(0, x);
        for (i, op) in self.ops.iter().enumerate() {
            let mut get = |t: usize| {
                if self.last_use.get(&t) == Some(&i) && !keep.contains(&t) {
                    env.remove(&t).unwrap_or_else(|| panic!("face: tensor {t} missing"))
                } else {
                    env.get(&t).unwrap_or_else(|| panic!("face: tensor {t} missing")).clone()
                }
            };
            let (y, t) = match op {
                Op::Conv { x, y, w, b, k, stride, groups, same } => {
                    let xt = get(*x);
                    let [_, _, h, wd] = xt.dims();
                    let padding = if *same { [same_upper(h, k[2], stride[0]), same_upper(wd, k[3], stride[1])] } else { [(0, 0), (0, 0)] };
                    let o = ConvOptions { stride: *stride, padding, dilation: [1, 1], groups: *groups };
                    (*y, conv2d(xt, self.w[w].clone(), b.as_ref().map(|b| self.v[b].clone()), o))
                }
                Op::Prelu { x, y, a } => (*y, activation::prelu(get(*x), self.v[a].clone())),
                Op::Add { a, b, y } => {
                    let p = get(*a);
                    let q = if a == b { p.clone() } else { get(*b) };
                    (*y, p + q)
                }
                Op::MaxPool { x, y, k, stride } => (*y, max_pool2d(get(*x), MaxPoolOptions::new(*k).with_stride(*stride))),
                Op::PadC { x, y, c } => {
                    let xt = get(*x);
                    let [n, _, h, wd] = xt.dims();
                    (*y, Tensor::cat(vec![xt, Tensor::<4>::zeros([n, *c, h, wd], &self.dev)], 1))
                }
                Op::Sigmoid { x, y } => (*y, activation::sigmoid(get(*x))),
            };
            if keep.contains(&y) {
                kept.insert(y, t.clone());
            }
            env.insert(y, t);
            env.retain(|id, _| self.last_use.get(id).is_some_and(|&l| l > i));
        }
        kept.insert(self.lm, env[&self.lm].clone());
        kept.insert(self.flag, env[&self.flag].clone());
        kept
    }

    pub fn output_ids(&self) -> (usize, usize) {
        (self.lm, self.flag)
    }

    /// N crops -> N results, one forward and ONE readback (landmarks and presence packed).
    pub async fn run(&self, rgb: &[u8]) -> Result<Vec<FaceOut>, String> {
        let out = self.forward(self.input(rgb), &[]);
        let n = out[&self.lm].dims()[0];
        let lm = out[&self.lm].clone().reshape([n, N_LM * 3]);
        let fl = out[&self.flag].clone().reshape([n, 1]);
        let all = Tensor::cat(vec![lm, fl], 1).into_data_async().await.map_err(|e| format!("face readback: {e:?}"))?;
        let v = all.try_to_vec::<f32>().map_err(|e| format!("face readback: {e:?}"))?;
        let row = N_LM * 3 + 1;
        Ok((0..n)
            .map(|b| {
                let r = &v[b * row..(b + 1) * row];
                FaceOut { lm: r[..N_LM * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(), presence: 1.0 / (1.0 + (-r[N_LM * 3]).exp()) }
            })
            .collect())
    }
}

pub use crate::crop::{Crop, sample};

/// Joint score needed to use a face / shoulder point for the crop.
pub const MIN_JOINT: f32 = 0.3;
/// Face presence below this = no head pose for that person.
pub const MIN_PRESENCE: f32 = 0.5;

/// Crop for one person from MoveNet joints in frame pixels ([x, y, score], skeleton order, NOT mirrored: the person's
/// left eye is skeleton::NAMES "left_eye" as the model reported it). MediaPipe-style: ~1.5x the face box, square,
/// rotated so the eye line is horizontal. None when the face points aren't visible.
pub fn crop_for(j: &[[f32; 3]; skeleton::N]) -> Option<Crop> {
    let ok = |k: usize| j[k][2] >= MIN_JOINT;
    let p = |k: usize| (j[k][0], j[k][1]);
    let d = |a: usize, b: usize| ((j[a][0] - j[b][0]).powi(2) + (j[a][1] - j[b][1]).powi(2)).sqrt();
    let (nose, le, re, lear, rear, ls, rs) = (0, 1, 2, 3, 4, 5, 6);
    let mut side: f32 = 0.0;
    if ok(le) && ok(re) {
        side = side.max(4.0 * d(le, re));
    }
    if ok(lear) && ok(rear) {
        side = side.max(1.8 * d(lear, rear));
    }
    if ok(ls) && ok(rs) {
        side = side.max(0.7 * d(ls, rs));
    }
    // the eye line (person's right eye -> left eye points to image +x when upright and facing the camera)
    let theta = if ok(le) && ok(re) {
        (j[le][1] - j[re][1]).atan2(j[le][0] - j[re][0])
    } else if ok(lear) && ok(rear) {
        (j[lear][1] - j[rear][1]).atan2(j[lear][0] - j[rear][0])
    } else {
        0.0
    };
    let (cx, cy) = if ok(nose) && ok(le) && ok(re) {
        let (mx, my) = ((j[le][0] + j[re][0]) * 0.5, (j[le][1] + j[re][1]) * 0.5);
        (mx + 0.7 * (j[nose][0] - mx), my + 0.7 * (j[nose][1] - my))
    } else if ok(nose) {
        p(nose)
    } else if ok(lear) && ok(rear) {
        ((j[lear][0] + j[rear][0]) * 0.5, (j[lear][1] + j[rear][1]) * 0.5)
    } else {
        return None;
    };
    if !ok(nose) && !(ok(le) && ok(re)) || side < 8.0 {
        return None;
    }
    Some(Crop { cx, cy, side, theta })
}

/// One person's head pose, degrees (see the module doc for signs), conf = face presence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub conf: f32,
}

/// Rigid landmarks for the fit (nose bridge / tip, eye corners, brows, forehead, cheekbones, face sides); no mouth or
/// jaw, so talking and smiling don't move the angles.
pub const RIGID: [usize; 34] = [
    1, 4, 5, 6, 168, 197, 195, 33, 133, 362, 263, 70, 300, 105, 334, 10, 109, 338, 67, 297, 151, 9, 8, 234, 454, 93, 323, 116, 345, 50, 280, 98,
    327, 2,
];

/// Rotation (row-major 3x3) that best maps the canonical points onto `obs` (right-handed: +x image right, +y up,
/// +z toward the camera), Horn's quaternion method.
pub fn fit_rotation(obs: &[[f32; 3]], idx: &[usize]) -> [[f64; 3]; 3] {
    let n = idx.len() as f64;
    let (mut pc, mut qc) = ([0f64; 3], [0f64; 3]);
    for (k, &i) in idx.iter().enumerate() {
        for a in 0..3 {
            pc[a] += CANON[i][a] as f64 / n;
            qc[a] += obs[k][a] as f64 / n;
        }
    }
    let mut s = [[0f64; 3]; 3];
    for (k, &i) in idx.iter().enumerate() {
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += (CANON[i][a] as f64 - pc[a]) * (obs[k][b] as f64 - qc[b]);
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let mut m = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let q = top_eigvec4(&mut m);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// Eigenvector of the largest eigenvalue of a symmetric 4x4 (cyclic Jacobi).
fn top_eigvec4(a: &mut [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0f64; 4]; 4];
    for (i, r) in v.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    for _ in 0..50 {
        let off: f64 = (0..4).flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i][j] * a[i][j]).sum();
        if off < 1e-24 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for r in v.iter_mut() {
                    let (vp, vq) = (r[p], r[q]);
                    r[p] = c * vp - s * vq;
                    r[q] = s * vp + c * vq;
                }
            }
        }
    }
    let best = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
    [v[0][best], v[1][best], v[2][best], v[3][best]]
}

/// Head rotation -> (yaw, pitch, roll) degrees. forward f = R e_z, up u = R e_y.
pub fn angles(r: &[[f64; 3]; 3]) -> (f32, f32, f32) {
    let f = [r[0][2], r[1][2], r[2][2]];
    let up = [r[0][1], r[1][1], r[2][1]];
    let yaw = f[0].atan2(f[2]);
    let pitch = f[1].clamp(-1.0, 1.0).asin();
    // the no-roll up direction: world up made perpendicular to f; its right-hand partner x0 = u0 x f
    let mut u0 = [-f[1] * f[0], 1.0 - f[1] * f[1], -f[1] * f[2]];
    let l = (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]).sqrt().max(1e-12);
    u0.iter_mut().for_each(|c| *c /= l);
    let x0 = [u0[1] * f[2] - u0[2] * f[1], u0[2] * f[0] - u0[0] * f[2], u0[0] * f[1] - u0[1] * f[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let roll = dot(up, x0).atan2(dot(up, u0));
    (yaw.to_degrees() as f32, pitch.to_degrees() as f32, roll.to_degrees() as f32)
}

/// Landmarks in FRAME pixels (x right, y down, z like x, smaller = nearer) -> head pose. `mirror`: the game sees the
/// frame flipped in x, so yaw and roll flip sign.
pub fn head_from_landmarks(lm_px: &[[f32; 3]], presence: f32, mirror: bool) -> Head {
    let obs: Vec<[f32; 3]> = RIGID.iter().map(|&i| [lm_px[i][0], -lm_px[i][1], -lm_px[i][2]]).collect();
    let (yaw, pitch, roll) = angles(&fit_rotation(&obs, &RIGID));
    let m = if mirror { -1.0 } else { 1.0 };
    Head { yaw: yaw * m, pitch, roll: roll * m, conf: presence }
}

/// Crop-space landmarks -> frame pixels (x, y through the crop transform; z scaled like them).
pub fn to_frame_px(c: &Crop, lm: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let s = c.side / SIZE as f32;
    lm.iter()
        .map(|p| {
            let (x, y) = c.to_frame(p[0], p[1]);
            [x, y, p[2] * s]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot(yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] {
        // constructive, from the sign convention: yaw = Ry(+yaw) (nose to +x), pitch up = Rx(-pitch) (nose to +y),
        // roll toward +x = Rz(-roll) (top of head to +x); applied roll, then pitch, then yaw
        let (y, p, r) = (yaw.to_radians(), -pitch.to_radians(), -roll.to_radians());
        let ry = [[y.cos(), 0.0, y.sin()], [0.0, 1.0, 0.0], [-y.sin(), 0.0, y.cos()]];
        let rx = [[1.0, 0.0, 0.0], [0.0, p.cos(), -p.sin()], [0.0, p.sin(), p.cos()]];
        let rz = [[r.cos(), -r.sin(), 0.0], [r.sin(), r.cos(), 0.0], [0.0, 0.0, 1.0]];
        let mm = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            o
        };
        mm(ry, mm(rx, rz))
    }

    /// A canonical face rotated by R, scaled to pixels and placed in an image (x right, y down, z smaller = nearer).
    fn render(r: [[f64; 3]; 3]) -> Vec<[f32; 3]> {
        let (s, cx, cy) = (12.0, 320.0, 240.0);
        let mut v: Vec<[f32; 3]> = CANON
            .iter()
            .map(|p| {
                let q: Vec<f64> = (0..3).map(|i| (0..3).map(|k| r[i][k] * p[k] as f64).sum()).collect();
                [(cx + s * q[0]) as f32, (cy - s * q[1]) as f32, (-s * q[2]) as f32]
            })
            .collect();
        v.resize(N_LM, [cx as f32, cy as f32, 0.0]); // the 10 iris points: unused by the fit
        v
    }

    #[test]
    fn head_pose_signs_on_a_rotated_canonical_face() {
        let front = render(rot(0.0, 0.0, 0.0));
        let h = head_from_landmarks(&front, 1.0, false);
        assert!(h.yaw.abs() < 0.1 && h.pitch.abs() < 0.1 && h.roll.abs() < 0.1, "{h:?}");
        // independent of the fit: what each rotation does in the image
        let nose = 1;
        let (fore, chin) = (10, 152);
        let y30 = render(rot(30.0, 0.0, 0.0));
        assert!(y30[nose][0] > front[nose][0] + 10.0, "yaw +: nose moves to image +x");
        let p20 = render(rot(0.0, 20.0, 0.0));
        assert!(p20[nose][1] < front[nose][1] - 5.0, "pitch +: nose moves up (image y smaller)");
        let r15 = render(rot(0.0, 0.0, 15.0));
        assert!(r15[fore][0] - r15[chin][0] > 20.0, "roll +: top of head to image +x");
        for (yw, pt, rl) in [(30.0, 0.0, 0.0), (-45.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, -25.0, 0.0), (0.0, 0.0, 15.0), (0.0, 0.0, -30.0), (25.0, -15.0, 10.0), (-60.0, 10.0, -20.0)] {
            let h = head_from_landmarks(&render(rot(yw, pt, rl)), 1.0, false);
            println!("HEADPOSE true ({yw}, {pt}, {rl}) got ({:.2}, {:.2}, {:.2})", h.yaw, h.pitch, h.roll);
            assert!((h.yaw as f64 - yw).abs() < 0.5 && (h.pitch as f64 - pt).abs() < 0.5 && (h.roll as f64 - rl).abs() < 0.5, "{yw} {pt} {rl}: {h:?}");
            let m = head_from_landmarks(&render(rot(yw, pt, rl)), 1.0, true);
            assert!((m.yaw + h.yaw).abs() < 1e-3 && (m.roll + h.roll).abs() < 1e-3 && (m.pitch - h.pitch).abs() < 1e-3);
        }
    }

    #[test]
    fn crop_roundtrip_and_roll_from_the_crop() {
        let c = Crop { cx: 100.0, cy: 80.0, side: 64.0, theta: 0.3 };
        let (x, y) = c.to_frame(128.0, 128.0);
        assert!((x - 100.0).abs() < 1e-4 && (y - 80.0).abs() < 1e-4);
        // a face upright in the crop, crop rotated by theta (image y down): in the frame the head is rolled; theta > 0
        // turns +u toward +y (down), so the head's up (-v) turns toward +x: roll + = toward +x
        let front = render(rot(0.0, 0.0, 0.0));
        let in_crop: Vec<[f32; 3]> = front.iter().map(|p| [(p[0] - 320.0) * 2.0 + 128.0, (p[1] - 240.0) * 2.0 + 128.0, p[2] * 2.0]).collect();
        let h = head_from_landmarks(&to_frame_px(&c, &in_crop), 1.0, false);
        assert!((h.roll - 0.3f32.to_degrees()).abs() < 0.5 && h.yaw.abs() < 0.5 && h.pitch.abs() < 0.5, "{h:?}");
    }

    #[test]
    fn crop_for_a_frontal_person() {
        let mut j = [[0f32; 3]; skeleton::N];
        // nose, left eye (image right), right eye (image left), left ear, right ear, shoulders
        j[0] = [100.0, 100.0, 0.9];
        j[1] = [110.0, 90.0, 0.9];
        j[2] = [90.0, 90.0, 0.9];
        j[3] = [122.0, 95.0, 0.9];
        j[4] = [78.0, 95.0, 0.9];
        j[5] = [150.0, 150.0, 0.9];
        j[6] = [50.0, 150.0, 0.9];
        let c = crop_for(&j).unwrap();
        assert!(c.theta.abs() < 1e-6 && (c.side - 80.0).abs() < 1e-3, "{c:?}"); // max(4*20, 1.8*44, 0.7*100)
        j[0][2] = 0.0;
        j[1][2] = 0.0;
        assert!(crop_for(&j).is_none());
    }
}
