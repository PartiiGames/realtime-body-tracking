//! Multi-person tracking: greedy OKS matching of this frame's detections to live tracks; stable ids.
use crate::{Pose2D, skeleton};

#[derive(Clone, Debug)]
pub struct Track {
    pub id: u32,
    pub last: Pose2D,
    pub missed: u32,
    pub age: u32,
}

pub struct Tracker {
    pub tracks: Vec<Track>,
    next_id: u32,
    /// Minimum OKS to keep the same id.
    pub min_oks: f32,
    /// Frames a track survives without a match.
    pub max_missed: u32,
    /// Joint confidence below this is ignored in OKS.
    pub min_conf: f32,
}

impl Default for Tracker {
    fn default() -> Self {
        Tracker { tracks: Vec::new(), next_id: 1, min_oks: 0.3, max_missed: 6, min_conf: 0.2 }
    }
}

/// Object keypoint similarity with the person's box area as scale (normalised coords).
pub fn oks(a: &Pose2D, b: &Pose2D, min_conf: f32) -> f32 {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for j in &b.joints {
        if j[2] >= min_conf {
            x0 = x0.min(j[0]);
            y0 = y0.min(j[1]);
            x1 = x1.max(j[0]);
            y1 = y1.max(j[1]);
        }
    }
    if x1 < x0 {
        return 0.0;
    }
    let area = ((x1 - x0) * (y1 - y0)).max(1e-4);
    let (mut s, mut n) = (0.0, 0);
    for k in 0..skeleton::N {
        let (p, q) = (a.joints[k], b.joints[k]);
        if p[2] < min_conf || q[2] < min_conf {
            continue;
        }
        let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
        let var = (2.0 * skeleton::OKS_SIGMA[k]).powi(2);
        s += (-d2 / (2.0 * area * var)).exp();
        n += 1;
    }
    if n == 0 { 0.0 } else { s / n as f32 }
}

impl Tracker {
    /// Returns (track id, detection index) for every detection kept this frame.
    pub fn update(&mut self, dets: &[Pose2D]) -> Vec<(u32, usize)> {
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, t) in self.tracks.iter().enumerate() {
            for (di, d) in dets.iter().enumerate() {
                let s = oks(&t.last, d, self.min_conf);
                if s >= self.min_oks {
                    pairs.push((s, ti, di));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut t_used, mut d_used) = (vec![false; self.tracks.len()], vec![false; dets.len()]);
        let mut out = Vec::new();
        for (_, ti, di) in pairs {
            if t_used[ti] || d_used[di] {
                continue;
            }
            t_used[ti] = true;
            d_used[di] = true;
            let t = &mut self.tracks[ti];
            t.last = dets[di].clone();
            t.missed = 0;
            t.age += 1;
            out.push((t.id, di));
        }
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            if !t_used[ti] {
                t.missed += 1;
            }
        }
        self.tracks.retain(|t| t.missed <= self.max_missed);
        for (di, d) in dets.iter().enumerate() {
            if !d_used[di] {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(Track { id, last: d.clone(), missed: 0, age: 1 });
                out.push((id, di));
            }
        }
        out.sort_by_key(|p| p.1);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn person(cx: f32) -> Pose2D {
        let mut joints = [[0.0f32; 3]; skeleton::N];
        for (k, j) in joints.iter_mut().enumerate() {
            *j = [cx + 0.01 * ((k % 3) as f32 - 1.0), 0.2 + 0.04 * k as f32, 0.9];
        }
        Pose2D { joints, score: 0.9 }
    }
    fn shift(p: &Pose2D, dx: f32) -> Pose2D {
        let mut q = p.clone();
        for j in q.joints.iter_mut() {
            j[0] += dx;
        }
        q
    }
    #[test]
    fn ids_stay_with_people_when_order_swaps() {
        let mut t = Tracker::default();
        let (a, b) = (person(0.3), person(0.7));
        let m1 = t.update(&[a.clone(), b.clone()]);
        let (id_a, id_b) = (m1[0].0, m1[1].0);
        // next frame: both moved a little, detector returned them in the other order
        let m2 = t.update(&[shift(&b, 0.01), shift(&a, -0.01)]);
        assert_eq!(m2, vec![(id_b, 0), (id_a, 1)]);
    }
    #[test]
    fn lost_track_expires_and_new_person_gets_new_id() {
        let mut t = Tracker::default();
        let id = t.update(&[person(0.5)])[0].0;
        for _ in 0..=t.max_missed {
            t.update(&[]);
        }
        assert!(t.tracks.is_empty());
        assert_ne!(t.update(&[person(0.5)])[0].0, id);
    }
    #[test]
    fn oks_is_one_for_identical_and_falls_with_distance() {
        let a = person(0.5);
        assert!((oks(&a, &a, 0.2) - 1.0).abs() < 1e-6);
        assert!(oks(&a, &shift(&a, 0.05), 0.2) < oks(&a, &shift(&a, 0.01), 0.2));
    }
}
