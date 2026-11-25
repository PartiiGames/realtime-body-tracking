//! MoveNet MultiPose CenterNet decode, on the CPU, over the six head outputs at the 1/4-resolution grid.
//! Reconstructed from the TFLite graph (converted to ONNX; constants read from its initializers):
//! - centre heatmap: sigmoid, a 5x5 max-pool peak test (|h - maxpool| < ~1e-6), top-6 peaks;
//! - centre offset and box size at the peak (size through ReLU), box clipped to the grid;
//! - regressed joints = peak + regression (dy, dx);
//! - each joint: argmax over the grid of heatmap * exp(-d^2 / (0.3 * min(H, W))) inside the box, + offset there;
//! - joint score = heatmap at that point; person score = mean of joint scores above 0.127.
//! Output matches the model's [6, 56]: 17 x (y, x, score) normalised to 0..1, then ymin, xmin, ymax, xmax, score.
//! The parity test against the ONNX reference decides; this file is the spec until then.

pub const MAX_PEOPLE: usize = 6;
pub const K: usize = 17;
pub const OUT: usize = K * 3 + 5;
const PEAK_EPS: f32 = 1.013_278_96e-6;
const SIGMA_SCALE: f32 = 0.300_048_83;
const KPT_THRESH: f32 = 0.126_953_13;
const NMS: usize = 5;

/// Head outputs at the same grid, channel-major [C, H, W] or, with `hwc`, [H, W, C]. Heatmaps already sigmoid.
pub struct Heads<'a> {
    pub h: usize,
    pub w: usize,
    pub hwc: bool,
    pub center: &'a [f32],     // [1, H, W] sigmoid
    pub kpt_heat: &'a [f32],   // [17, H, W] sigmoid
    pub kpt_regress: &'a [f32], // [34, H, W]: (dy, dx) per joint
    pub kpt_offset: &'a [f32], // [34, H, W]: (dy, dx) per joint
    pub box_scale: &'a [f32],  // [2, H, W]: (h, w)
    pub box_offset: &'a [f32], // [2, H, W]: (dy, dx)
}

impl Heads<'_> {
    #[inline]
    fn at(&self, t: &[f32], c: usize, y: usize, x: usize, h: usize, w: usize) -> f32 {
        if self.hwc { t[(y * w + x) * (t.len() / (h * w)) + c] } else { t[(c * h + y) * w + x] }
    }
}

/// Top peaks of the centre heatmap after the max-pool test, by score, row-major tie order.
pub fn peaks(center: &[f32], h: usize, w: usize, k: usize) -> Vec<(usize, usize, f32)> {
    let r = (NMS / 2) as isize;
    let mut cand = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = center[y * w + x];
            let mut m = f32::MIN;
            for dy in -r..=r {
                for dx in -r..=r {
                    let (yy, xx) = (y as isize + dy, x as isize + dx);
                    if yy >= 0 && xx >= 0 && (yy as usize) < h && (xx as usize) < w {
                        m = m.max(center[yy as usize * w + xx as usize]);
                    }
                }
            }
            let s = if (v - m).abs() < PEAK_EPS { v } else { 0.0 };
            cand.push((y, x, s));
        }
    }
    // stable sort by score desc keeps row-major order among ties (like TopK sorted)
    cand.sort_by(|a, b| b.2.total_cmp(&a.2));
    cand.truncate(k.min(h * w));
    cand
}

/// Decode up to 6 people into the model's [6, 56] layout. As the graph does it:
/// - per person and joint, the pixel maximising heat * exp(-d^2 / var) * inside_box (d from that person's regressed joint);
/// - the joint's score is that weighted map at the chosen pixel, maximised over ALL people (ReduceMax over persons);
/// - person score = centre score * mean of the joint scores above 0.127 (count clamped to >= 1).
pub fn decode(hd: &Heads) -> Vec<[f32; OUT]> {
    decode_min(hd, 0.0)
}

/// `decode`, but a person whose centre score is below `min_score` (so whose person score, centre x mean joint
/// score <= centre, can't reach it) gets no joint search: its row is zero but for the box and centre score 0.
/// Every other row is exactly `decode`'s (the skipped person still counts in the joint scores' max over people).
/// The joint search scans only the person's box (outside it the weighted map is 0); an all-zero box falls back to
/// the whole-grid scan, so ties resolve as before.
pub fn decode_min(hd: &Heads, min_score: f32) -> Vec<[f32; OUT]> {
    let (h, w) = (hd.h, hd.w);
    let (hf, wf) = (h as f32, w as f32);
    let var = SIGMA_SCALE * hf.min(wf);
    struct P { c: f32, b: [f32; 4], reg: [[f32; 2]; K] }
    let ps: Vec<P> = peaks(hd.center, h, w, MAX_PEOPLE).into_iter().map(|(py, px, c)| {
        let cy = py as f32 + hd.at(hd.box_offset, 0, py, px, h, w);
        let cx = px as f32 + hd.at(hd.box_offset, 1, py, px, h, w);
        let bh = hd.at(hd.box_scale, 0, py, px, h, w).max(0.0);
        let bw = hd.at(hd.box_scale, 1, py, px, h, w).max(0.0);
        let b = [(cy - bh * 0.5).min(hf).max(0.0), (cx - bw * 0.5).min(wf).max(0.0),
                 (cy + bh * 0.5).min(hf).max(0.0), (cx + bw * 0.5).min(wf).max(0.0)];
        let mut reg = [[0f32; 2]; K];
        for (k, r) in reg.iter_mut().enumerate() {
            *r = [py as f32 + hd.at(hd.kpt_regress, 2 * k, py, px, h, w), px as f32 + hd.at(hd.kpt_regress, 2 * k + 1, py, px, h, w)];
        }
        P { c, b, reg }
    }).collect();
    let weighted = |p: &P, k: usize, y: usize, x: usize| -> f32 {
        let (yf, xf) = (y as f32, x as f32);
        if !(yf >= p.b[0] && yf < p.b[2] && xf >= p.b[1] && xf < p.b[3]) {
            return 0.0;
        }
        let d2 = (yf - p.reg[k][0]).powi(2) + (xf - p.reg[k][1]).powi(2);
        hd.at(hd.kpt_heat, k, y, x, h, w) * (-d2 / var).exp()
    };
    // [y0, y1) x [x0, x1): the grid cells inside a box (yf >= b0 && yf < b2)
    let cells = |b: &[f32; 4]| -> (usize, usize, usize, usize) {
        let lo = |v: f32, n: usize| (v.max(0.0).ceil() as usize).min(n);
        (lo(b[0], h), lo(b[2], h), lo(b[1], w), lo(b[3], w))
    };
    let mut out = Vec::new();
    for p in &ps {
        let mut row = [0f32; OUT];
        if p.c < min_score {
            out.push(row);
            continue;
        }
        let (mut sum, mut n) = (0f32, 0f32);
        let (y0, y1, x0, x1) = cells(&p.b);
        for k in 0..K {
            let (mut best, mut by, mut bx) = (f32::MIN, 0usize, 0usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    let s = weighted(p, k, y, x);
                    if s > best {
                        best = s;
                        by = y;
                        bx = x;
                    }
                }
            }
            if best <= 0.0 {
                // nothing positive in the box: the full scan's answer (its first cell, or a 0 in row-major order)
                best = f32::MIN;
                for y in 0..h {
                    for x in 0..w {
                        let s = weighted(p, k, y, x);
                        if s > best {
                            best = s;
                            by = y;
                            bx = x;
                        }
                    }
                }
            }
            let score = ps.iter().map(|q| weighted(q, k, by, bx)).fold(f32::MIN, f32::max);
            row[3 * k] = (by as f32 + hd.at(hd.kpt_offset, 2 * k, by, bx, h, w)) / hf;
            row[3 * k + 1] = (bx as f32 + hd.at(hd.kpt_offset, 2 * k + 1, by, bx, h, w)) / wf;
            row[3 * k + 2] = score;
            if score > KPT_THRESH {
                sum += score;
                n += 1.0;
            }
        }
        row[3 * K] = (p.b[0] / hf).clamp(0.0, 1.0);
        row[3 * K + 1] = (p.b[1] / wf).clamp(0.0, 1.0);
        row[3 * K + 2] = (p.b[2] / hf).clamp(0.0, 1.0);
        row[3 * K + 3] = (p.b[3] / wf).clamp(0.0, 1.0);
        row[3 * K + 4] = p.c * sum / n.max(1.0);
        out.push(row);
    }
    out
}

/// Rows above a person score threshold, as Pose2D.
pub fn people(rows: &[[f32; OUT]], min_score: f32) -> Vec<crate::Pose2D> {
    rows.iter()
        .filter(|r| r[3 * K + 4] >= min_score)
        .map(|r| {
            let mut joints = [[0f32; 3]; K];
            for (k, j) in joints.iter_mut().enumerate() {
                *j = [r[3 * k], r[3 * k + 1], r[3 * k + 2]];
            }
            crate::Pose2D { joints, score: r[3 * K + 4] }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_synthetic_person_decodes_where_it_was_drawn() {
        let (h, w) = (16usize, 16usize);
        let n = h * w;
        let mut center = vec![0.01f32; n];
        center[8 * w + 6] = 0.9;
        let mut heat = vec![0.01f32; K * n];
        let mut reg = vec![0f32; 2 * K * n];
        for k in 0..K {
            let (ty, tx) = (4 + (k % 8), 4 + (k % 5));
            heat[(k * h + ty) * w + tx] = 0.8;
            reg[(2 * k * h + 8) * w + 6] = ty as f32 - 8.0;
            reg[((2 * k + 1) * h + 8) * w + 6] = tx as f32 - 6.0;
        }
        let off = vec![0f32; 2 * K * n];
        let mut bs = vec![0f32; 2 * n];
        bs[8 * w + 6] = 14.0;
        bs[(h + 8) * w + 6] = 12.0;
        let bo = vec![0f32; 2 * n];
        let hd = Heads { h, w, hwc: false, center: &center, kpt_heat: &heat, kpt_regress: &reg, kpt_offset: &off, box_scale: &bs, box_offset: &bo };
        let rows = decode(&hd);
        assert_eq!(rows.len(), MAX_PEOPLE);
        let p = &rows[0];
        for k in 0..K {
            let (ty, tx) = (4 + (k % 8), 4 + (k % 5));
            assert!((p[3 * k] - ty as f32 / h as f32).abs() < 1e-6, "joint {k} y");
            assert!((p[3 * k + 1] - tx as f32 / w as f32).abs() < 1e-6, "joint {k} x");
            assert!((p[3 * k + 2] - 0.8).abs() < 1e-6);
        }
        assert!((p[3 * K + 4] - 0.9 * 0.8).abs() < 1e-6);
        assert_eq!(people(&rows, 0.2).len(), 1);
    }
    #[test]
    fn box_limited_search_equals_full_scan() {
        // pseudo-random heads; the reference is the full-grid scan (min_score 0 and a min_score that skips some)
        let (h, w) = (24usize, 20usize);
        let n = h * w;
        let mut seed = 12345u32;
        let mut r = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 };
        let center: Vec<f32> = (0..n).map(|_| r()).collect();
        let heat: Vec<f32> = (0..K * n).map(|_| r()).collect();
        let reg: Vec<f32> = (0..2 * K * n).map(|_| (r() - 0.5) * 8.0).collect();
        let off: Vec<f32> = (0..2 * K * n).map(|_| r() - 0.5).collect();
        let bs: Vec<f32> = (0..2 * n).map(|_| r() * 14.0).collect();
        let bo: Vec<f32> = (0..2 * n).map(|_| r() - 0.5).collect();
        for hwc in [false, true] {
            let hd = Heads { h, w, hwc, center: &center, kpt_heat: &heat, kpt_regress: &reg, kpt_offset: &off, box_scale: &bs, box_offset: &bo };
            let full = full_scan(&hd);
            assert_eq!(decode(&hd), full);
            let m = decode_min(&hd, 0.995);
            for (a, b) in m.iter().zip(&full) {
                if a[3 * K + 4] != 0.0 || a[0] != 0.0 { assert_eq!(a, b) }
            }
        }
    }

    /// The original decode (whole grid per joint), kept as the reference.
    fn full_scan(hd: &Heads) -> Vec<[f32; OUT]> {
        let (h, w) = (hd.h, hd.w);
        let (hf, wf) = (h as f32, w as f32);
        let var = SIGMA_SCALE * hf.min(wf);
        let ps: Vec<(f32, [f32; 4], [[f32; 2]; K])> = peaks(hd.center, h, w, MAX_PEOPLE).into_iter().map(|(py, px, c)| {
            let cy = py as f32 + hd.at(hd.box_offset, 0, py, px, h, w);
            let cx = px as f32 + hd.at(hd.box_offset, 1, py, px, h, w);
            let bh = hd.at(hd.box_scale, 0, py, px, h, w).max(0.0);
            let bw = hd.at(hd.box_scale, 1, py, px, h, w).max(0.0);
            let b = [(cy - bh * 0.5).min(hf).max(0.0), (cx - bw * 0.5).min(wf).max(0.0),
                     (cy + bh * 0.5).min(hf).max(0.0), (cx + bw * 0.5).min(wf).max(0.0)];
            let mut reg = [[0f32; 2]; K];
            for (k, r) in reg.iter_mut().enumerate() {
                *r = [py as f32 + hd.at(hd.kpt_regress, 2 * k, py, px, h, w), px as f32 + hd.at(hd.kpt_regress, 2 * k + 1, py, px, h, w)];
            }
            (c, b, reg)
        }).collect();
        let wt = |p: &(f32, [f32; 4], [[f32; 2]; K]), k: usize, y: usize, x: usize| -> f32 {
            let (yf, xf) = (y as f32, x as f32);
            if !(yf >= p.1[0] && yf < p.1[2] && xf >= p.1[1] && xf < p.1[3]) { return 0.0 }
            let d2 = (yf - p.2[k][0]).powi(2) + (xf - p.2[k][1]).powi(2);
            hd.at(hd.kpt_heat, k, y, x, h, w) * (-d2 / var).exp()
        };
        let mut out = Vec::new();
        for p in &ps {
            let mut row = [0f32; OUT];
            let (mut sum, mut n) = (0f32, 0f32);
            for k in 0..K {
                let (mut best, mut by, mut bx) = (f32::MIN, 0usize, 0usize);
                for y in 0..h { for x in 0..w { let s = wt(p, k, y, x); if s > best { best = s; by = y; bx = x } } }
                let score = ps.iter().map(|q| wt(q, k, by, bx)).fold(f32::MIN, f32::max);
                row[3 * k] = (by as f32 + hd.at(hd.kpt_offset, 2 * k, by, bx, h, w)) / hf;
                row[3 * k + 1] = (bx as f32 + hd.at(hd.kpt_offset, 2 * k + 1, by, bx, h, w)) / wf;
                row[3 * k + 2] = score;
                if score > KPT_THRESH { sum += score; n += 1.0 }
            }
            row[3 * K] = (p.1[0] / hf).clamp(0.0, 1.0);
            row[3 * K + 1] = (p.1[1] / wf).clamp(0.0, 1.0);
            row[3 * K + 2] = (p.1[2] / hf).clamp(0.0, 1.0);
            row[3 * K + 3] = (p.1[3] / wf).clamp(0.0, 1.0);
            row[3 * K + 4] = p.0 * sum / n.max(1.0);
            out.push(row);
        }
        out
    }

    #[test]
    fn peak_test_drops_shoulders_of_a_peak() {
        let (h, w) = (8, 8);
        let mut c = vec![0f32; h * w];
        c[3 * w + 3] = 0.9;
        c[3 * w + 4] = 0.8;
        c[7 * w + 7] = 0.5;
        let p = peaks(&c, h, w, 2);
        assert_eq!((p[0].0, p[0].1), (3, 3));
        assert_eq!((p[1].0, p[1].1), (7, 7));
    }
}
