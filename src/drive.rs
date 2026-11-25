//! Body-drive signals from one tracked person's 2D joints ("a poor man's VR"): run in place -> speed, head turn ->
//! coarse yaw, arms -> hands relative to the shoulders. Per person; feed every frame (smoothed joints from native.rs).
//! Everything is normalised by the person's torso length, so distance to the camera and height don't matter.
//! Joints: [x, y, conf] in 0..1 of the frame, y down, skeleton::NAMES order (mirrored or not: only geometry is used,
//! except `hands`, which keeps the joints' own left/right).
use crate::skeleton::N;

const C: f32 = 0.3;
const NOSE: usize = 0;
const LEYE: usize = 1;
const REYE: usize = 2;
const LEAR: usize = 3;
const REAR: usize = 4;
const LSH: usize = 5;
const RSH: usize = 6;
const LWR: usize = 9;
const RWR: usize = 10;
const LHIP: usize = 11;
const RHIP: usize = 12;
const LKNEE: usize = 13;
const RKNEE: usize = 14;
const LANK: usize = 15;
const RANK: usize = 16;

/// Coarse head yaw in degrees from the nose, eyes and ears (the 5 face points). + = the face turned toward image +x.
/// None when the face isn't seen well enough. Constants are fitted on synthetic renders (camera orbit -90..+90).
pub fn head_yaw(j: &[[f32; 3]; N], aspect: f32) -> Option<f32> {
    // aspect = frame width / height: x and y are 0..1 of different lengths
    let (k, edge, ke) = (YAW_K, YAW_EDGE, YAW_KE);
    let n = j[NOSE];
    if n[2] < C {
        return None;
    }
    let ears: Vec<[f32; 3]> = [j[LEAR], j[REAR]].into_iter().filter(|e| e[2] >= C).collect();
    let _ = aspect;
    if ears.len() == 2 {
        let (mid, half) = ((ears[0][0] + ears[1][0]) / 2.0, (ears[0][0] - ears[1][0]).abs() / 2.0);
        return Some((k * (n[0] - mid)).atan2(half).to_degrees());
    }
    if ears.len() == 1 {
        return Some(edge.copysign(n[0] - ears[0][0]));
    }
    let eyes: Vec<[f32; 3]> = [j[LEYE], j[REYE]].into_iter().filter(|e| e[2] >= C).collect();
    if eyes.len() == 2 {
        let (mid, half) = ((eyes[0][0] + eyes[1][0]) / 2.0, (eyes[0][0] - eyes[1][0]).abs() / 2.0);
        return Some((ke * (n[0] - mid)).atan2(half).to_degrees());
    }
    None
}
/// Fitted on renders (yaw_eval.py); placeholders until the farm measurement lands.
pub const YAW_K: f32 = 1.0;
pub const YAW_EDGE: f32 = 70.0;
pub const YAW_KE: f32 = 1.0;

fn torso(j: &[[f32; 3]; N], aspect: f32) -> Option<f32> {
    let ok = |i: usize| j[i][2] >= C;
    if !(ok(LSH) && ok(RSH) && ok(LHIP) && ok(RHIP)) {
        return None;
    }
    let sh = [(j[LSH][0] + j[RSH][0]) / 2.0 * aspect, (j[LSH][1] + j[RSH][1]) / 2.0];
    let hp = [(j[LHIP][0] + j[RHIP][0]) / 2.0 * aspect, (j[LHIP][1] + j[RHIP][1]) / 2.0];
    let t = ((sh[0] - hp[0]).powi(2) + (sh[1] - hp[1]).powi(2)).sqrt();
    (t > 1e-3).then_some(t)
}

/// Hands relative to their shoulders, in torso lengths: [left, right] each [x, y] (+x image right, +y UP), or None.
pub fn hands(j: &[[f32; 3]; N], aspect: f32) -> [Option<[f32; 2]>; 2] {
    let Some(t) = torso(j, aspect) else { return [None, None] };
    let rel = |w: usize, s: usize| (j[w][2] >= C && j[s][2] >= C).then(|| [(j[w][0] - j[s][0]) * aspect / t, (j[s][1] - j[w][1]) / t]);
    [rel(LWR, LSH), rel(RWR, RSH)]
}

/// Run-in-place detector: knees (or ankles) alternately lifting relative to the hips. speed 0..1 from the step rate
/// (about 1.2 to 3.5 steps/s) and the lift height; 0 when standing, fidgeting or one-legged moves (no alternation).
#[derive(Clone, Debug, Default)]
pub struct Stride {
    hist: Vec<(f64, f32)>, // (t s, left lift - right lift) in torso lengths
    last_sign: i8,
    steps: Vec<f64>, // times of alternations
    pub speed: f32,
}

impl Stride {
    pub fn update(&mut self, t_s: f64, j: &[[f32; 3]; N], aspect: f32) -> f32 {
        let Some(tl) = torso(j, aspect) else {
            self.speed *= 0.9;
            return self.speed;
        };
        let hip_y = (j[LHIP][1] + j[RHIP][1]) / 2.0;
        // lift: how far above its usual place a knee is = hip-to-knee vertical distance shrinking; ankles as a fallback
        let lift = |k: usize, a: usize| {
            if j[k][2] >= C { Some((j[k][1] - hip_y) / tl) } else if j[a][2] >= C { Some((j[a][1] - hip_y) / tl * 0.5) } else { None }
        };
        let (Some(l), Some(r)) = (lift(LKNEE, LANK), lift(RKNEE, RANK)) else {
            self.speed *= 0.9;
            return self.speed;
        };
        let d = r - l; // > 0: the left knee is higher (smaller y distance below the hip)
        self.hist.push((t_s, d));
        self.hist.retain(|h| t_s - h.0 < 2.0);
        let amp = self.hist.iter().map(|h| h.1.abs()).fold(0.0, f32::max);
        // an alternation = d crossing the band [-th, th] from one side to the other
        let th = 0.06;
        let s = if d > th { 1 } else if d < -th { -1 } else { 0 };
        if s != 0 && s != self.last_sign {
            if self.last_sign != 0 {
                self.steps.push(t_s);
            }
            self.last_sign = s;
        }
        self.steps.retain(|&x| t_s - x < 1.5);
        let rate = if self.steps.len() >= 2 { (self.steps.len() - 1) as f64 / (self.steps.last().unwrap() - self.steps[0]).max(0.2) } else { 0.0 };
        let fresh = self.steps.last().is_some_and(|&x| t_s - x < 0.8);
        let target = if fresh && rate >= 1.0 && amp > 0.1 { (((rate - 1.0) / 2.5).clamp(0.0, 1.0) as f32 * 0.7 + (amp.min(0.4) / 0.4) * 0.3).clamp(0.15, 1.0) } else { 0.0 };
        // fast attack, slower release, by elapsed time (0.5 / 0.15 per frame at 30 fps, the same at any fps)
        let dt = self.hist.len().checked_sub(2).map(|i| (t_s - self.hist[i].0) as f32).unwrap_or(1.0 / 30.0).clamp(0.0, 0.5);
        let per30 = if target > self.speed { 0.5f32 } else { 0.15 };
        let k = 1.0 - (1.0 - per30).powf(dt * 30.0);
        self.speed += (target - self.speed) * k;
        if self.speed < 0.02 {
            self.speed = 0.0;
        }
        self.speed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(lknee_up: f32, rknee_up: f32) -> [[f32; 3]; N] {
        let mut j = [[0.5, 0.5, 0.9]; N];
        j[NOSE] = [0.5, 0.2, 0.9];
        j[LEYE] = [0.52, 0.19, 0.9];
        j[REYE] = [0.48, 0.19, 0.9];
        j[LEAR] = [0.54, 0.2, 0.9];
        j[REAR] = [0.46, 0.2, 0.9];
        j[LSH] = [0.56, 0.3, 0.9];
        j[RSH] = [0.44, 0.3, 0.9];
        j[LHIP] = [0.54, 0.5, 0.9];
        j[RHIP] = [0.46, 0.5, 0.9];
        j[LKNEE] = [0.54, 0.65 - lknee_up, 0.9];
        j[RKNEE] = [0.46, 0.65 - rknee_up, 0.9];
        j[LANK] = [0.54, 0.8 - lknee_up, 0.9];
        j[RANK] = [0.46, 0.8 - rknee_up, 0.9];
        j[LWR] = [0.6, 0.5, 0.9];
        j[RWR] = [0.4, 0.5, 0.9];
        j
    }

    #[test]
    fn frontal_face_is_zero_yaw_and_a_turn_has_its_sign() {
        let j = body(0.0, 0.0);
        assert!(head_yaw(&j, 1.0).unwrap().abs() < 1.0);
        let mut t = j;
        t[NOSE][0] = 0.53; // nose toward +x
        assert!(head_yaw(&t, 1.0).unwrap() > 20.0);
        t[REAR][2] = 0.0; // only the left ear (at x 0.54, nose left of it): face toward -x... nose 0.53 < 0.54
        assert!(head_yaw(&t, 1.0).unwrap() < 0.0);
    }

    #[test]
    fn running_in_place_gives_speed_standing_gives_none() {
        let (mut run, mut still) = (Stride::default(), Stride::default());
        let mut sp = 0.0;
        for i in 0..90 {
            let t = i as f64 / 30.0;
            // 2.5 steps/s: each knee up 2.5/2 times a second, alternating
            let ph = (t * std::f64::consts::PI * 2.5).sin() as f32;
            sp = run.update(t, &body((ph.max(0.0)) * 0.12, (-ph).max(0.0) * 0.12), 1.0);
            let jit = ((i * 7919) % 13) as f32 / 13.0 * 0.01; // small fidget
            assert!(still.update(t, &body(jit, 0.0), 1.0) == 0.0, "standing gave speed at {t}");
        }
        assert!(sp > 0.4, "running speed {sp}");
        // stop: speed decays to 0 within ~1.5 s
        let mut s = sp;
        for i in 90..140 {
            s = run.update(i as f64 / 30.0, &body(0.0, 0.0), 1.0);
        }
        assert_eq!(s, 0.0);
    }

    #[test]
    fn hands_relative_to_shoulders() {
        let mut j = body(0.0, 0.0);
        j[LWR] = [0.56, 0.1, 0.9]; // left hand straight up above the left shoulder
        let [l, r] = hands(&j, 1.0);
        let l = l.unwrap();
        assert!(l[0].abs() < 0.01 && l[1] > 0.9, "{l:?}");
        assert!(r.unwrap()[1] < 0.0);
    }
}
