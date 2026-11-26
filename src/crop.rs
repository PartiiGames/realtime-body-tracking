//! Square, rotation-aligned crops of a camera frame for the per-person sub-models (face landmarks, BlazePose): the
//! crop geometry and a bilinear sampler. Both sub-models take 256 x 256 RGB crops.
pub const SIZE: usize = 256;

/// A square, rotation-aligned crop in frame pixels: centre, side, angle (rad, image axes, y down) of the crop's +u axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub cx: f32,
    pub cy: f32,
    pub side: f32,
    pub theta: f32,
}

impl Crop {
    /// crop pixel (u, v) in 0..SIZE -> frame pixel
    pub fn to_frame(&self, u: f32, v: f32) -> (f32, f32) {
        let s = self.side / SIZE as f32;
        let (dx, dy) = ((u - SIZE as f32 * 0.5) * s, (v - SIZE as f32 * 0.5) * s);
        let (c, sn) = (self.theta.cos(), self.theta.sin());
        (self.cx + c * dx - sn * dy, self.cy + sn * dx + c * dy)
    }
}

/// Sample a crop (bilinear, zero outside) from a 4-byte-per-pixel frame into `out` (SIZE x SIZE RGB u8, appended).
/// `ri`/`bi`: byte offsets of R and B (BGRA: 2, 0; RGBA: 0, 2). The crop is an affine map, so the source point steps
/// by a constant per crop pixel (no trig per pixel), and interior pixels skip the bounds checks.
pub fn sample(px: &[u8], width: usize, height: usize, stride: usize, ri: usize, bi: usize, c: &Crop, out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + SIZE * SIZE * 3, 0);
    let s = c.side / SIZE as f32;
    let (co, sn) = (c.theta.cos(), c.theta.sin());
    let (dxu, dyu, dxv, dyv) = (co * s, sn * s, -sn * s, co * s);
    let (w, h) = (width as f32, height as f32);
    let half = SIZE as f32 * 0.5;
    let g = |x: f32, y: f32, ci: usize| {
        if x < 0.0 || y < 0.0 || x >= w || y >= h { 0.0 } else { px[y as usize * stride + x as usize * 4 + ci] as f32 }
    };
    let chans = [(0usize, ri), (1, 1), (2, bi)];
    for v in 0..SIZE {
        let (du, dv) = (0.5 - half, v as f32 + 0.5 - half);
        let (mut sx, mut sy) = (c.cx + dxu * du + dxv * dv - 0.5, c.cy + dyu * du + dyv * dv - 0.5);
        let row = &mut out[base + v * SIZE * 3..base + (v + 1) * SIZE * 3];
        for u in 0..SIZE {
            if !(sx < -1.0 || sy < -1.0 || sx > w || sy > h) {
                let (x0, y0) = (sx.floor(), sy.floor());
                let (ax, ay) = (sx - x0, sy - y0);
                let o = u * 3;
                if x0 >= 0.0 && y0 >= 0.0 && x0 + 1.0 < w && y0 + 1.0 < h {
                    let p00 = y0 as usize * stride + x0 as usize * 4;
                    let (p10, p01) = (p00 + 4, p00 + stride);
                    let p11 = p01 + 4;
                    let (w00, w10, w01, w11) = ((1.0 - ax) * (1.0 - ay), ax * (1.0 - ay), (1.0 - ax) * ay, ax * ay);
                    for (ch, ci) in chans {
                        let val = px[p00 + ci] as f32 * w00 + px[p10 + ci] as f32 * w10 + px[p01 + ci] as f32 * w01 + px[p11 + ci] as f32 * w11;
                        row[o + ch] = (val + 0.5).min(255.0) as u8;
                    }
                } else {
                    for (ch, ci) in chans {
                        let val = (g(x0, y0, ci) * (1.0 - ax) + g(x0 + 1.0, y0, ci) * ax) * (1.0 - ay)
                            + (g(x0, y0 + 1.0, ci) * (1.0 - ax) + g(x0 + 1.0, y0 + 1.0, ci) * ax) * ay;
                        row[o + ch] = val.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
            sx += dxu;
            sy += dyu;
        }
    }
}

/// As `sample`, but straight into float planes (R, G, B; each SIZE x SIZE; values 0..255, rounded exactly as `sample`
/// rounds to u8, so a model sees the same numbers): the Core ML crop models' NCHW input with no u8 pass and no
/// transpose. `planes` must hold 3 * SIZE * SIZE floats; it is overwritten (outside the frame = 0).
pub fn sample_planes(px: &[u8], width: usize, height: usize, stride: usize, ri: usize, bi: usize, c: &Crop, planes: &mut [f32]) {
    let p = SIZE * SIZE;
    assert!(planes.len() >= 3 * p);
    let (r_, rest) = planes.split_at_mut(p);
    let (g_, b_) = rest.split_at_mut(p);
    let s = c.side / SIZE as f32;
    let (co, sn) = (c.theta.cos(), c.theta.sin());
    let (dxu, dyu, dxv, dyv) = (co * s, sn * s, -sn * s, co * s);
    let (w, h) = (width as f32, height as f32);
    let half = SIZE as f32 * 0.5;
    let g = |x: f32, y: f32, ci: usize| {
        if x < 0.0 || y < 0.0 || x >= w || y >= h { 0.0 } else { px[y as usize * stride + x as usize * 4 + ci] as f32 }
    };
    for v in 0..SIZE {
        let (du, dv) = (0.5 - half, v as f32 + 0.5 - half);
        let (mut sx, mut sy) = (c.cx + dxu * du + dxv * dv - 0.5, c.cy + dyu * du + dyv * dv - 0.5);
        let row = v * SIZE;
        for u in 0..SIZE {
            let o = row + u;
            if sx < -1.0 || sy < -1.0 || sx > w || sy > h {
                r_[o] = 0.0;
                g_[o] = 0.0;
                b_[o] = 0.0;
            } else {
                let (x0, y0) = (sx.floor(), sy.floor());
                let (ax, ay) = (sx - x0, sy - y0);
                if x0 >= 0.0 && y0 >= 0.0 && x0 + 1.0 < w && y0 + 1.0 < h {
                    let p00 = y0 as usize * stride + x0 as usize * 4;
                    let (p10, p01) = (p00 + 4, p00 + stride);
                    let p11 = p01 + 4;
                    let (w00, w10, w01, w11) = ((1.0 - ax) * (1.0 - ay), ax * (1.0 - ay), (1.0 - ax) * ay, ax * ay);
                    let f = |ci: usize| ((px[p00 + ci] as f32 * w00 + px[p10 + ci] as f32 * w10 + px[p01 + ci] as f32 * w01 + px[p11 + ci] as f32 * w11) + 0.5).min(255.0).floor();
                    r_[o] = f(ri);
                    g_[o] = f(1);
                    b_[o] = f(bi);
                } else {
                    let f = |ci: usize| {
                        ((g(x0, y0, ci) * (1.0 - ax) + g(x0 + 1.0, y0, ci) * ax) * (1.0 - ay) + (g(x0, y0 + 1.0, ci) * (1.0 - ax) + g(x0 + 1.0, y0 + 1.0, ci) * ax) * ay)
                            .round()
                            .clamp(0.0, 255.0)
                    };
                    r_[o] = f(ri);
                    g_[o] = f(1);
                    b_[o] = f(bi);
                }
            }
            sx += dxu;
            sy += dyu;
        }
    }
}

/// The plain per-pixel sampler `sample` replaced (the reference for its test).
#[cfg(test)]
pub fn sample_ref(px: &[u8], width: usize, height: usize, stride: usize, ri: usize, bi: usize, c: &Crop, out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + SIZE * SIZE * 3, 0);
    for v in 0..SIZE {
        for u in 0..SIZE {
            let (fx, fy) = c.to_frame(u as f32 + 0.5, v as f32 + 0.5);
            let (sx, sy) = (fx - 0.5, fy - 0.5);
            if sx < -1.0 || sy < -1.0 || sx > width as f32 || sy > height as f32 {
                continue;
            }
            let (x0, y0) = (sx.floor(), sy.floor());
            let (ax, ay) = (sx - x0, sy - y0);
            let o = base + (v * SIZE + u) * 3;
            for (ch, ci) in [(0usize, ri), (1, 1), (2, bi)] {
                let g = |x: f32, y: f32| {
                    if x < 0.0 || y < 0.0 || x >= width as f32 || y >= height as f32 { 0.0 } else { px[y as usize * stride + x as usize * 4 + ci] as f32 }
                };
                let val = (g(x0, y0) * (1.0 - ax) + g(x0 + 1.0, y0) * ax) * (1.0 - ay) + (g(x0, y0 + 1.0) * (1.0 - ax) + g(x0 + 1.0, y0 + 1.0) * ax) * ay;
                out[o + ch] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn planes_equal_the_u8_sampler() {
        let (w, h) = (300usize, 200usize);
        let stride = w * 4 + 12;
        let px: Vec<u8> = (0..stride * h).map(|i| ((i * 7919) % 251) as u8).collect();
        let n = super::SIZE * super::SIZE;
        for c in [super::Crop { cx: 150.0, cy: 100.0, side: 120.0, theta: 0.3 }, super::Crop { cx: 20.0, cy: 190.0, side: 260.0, theta: -1.2 }] {
            let mut a = Vec::new();
            super::sample(&px, w, h, stride, 2, 0, &c, &mut a);
            let mut p = vec![-1f32; 3 * n];
            super::sample_planes(&px, w, h, stride, 2, 0, &c, &mut p);
            for i in 0..n {
                for ch in 0..3 {
                    assert_eq!(a[i * 3 + ch] as f32, p[ch * n + i], "{c:?} pixel {i} channel {ch}");
                }
            }
        }
    }

    #[test]
    fn fast_sample_matches_the_reference() {
        let (w, h) = (300usize, 200usize);
        let stride = w * 4 + 12;
        let px: Vec<u8> = (0..stride * h).map(|i| ((i * 7919) % 251) as u8).collect();
        for c in [
            super::Crop { cx: 150.0, cy: 100.0, side: 120.0, theta: 0.3 },
            super::Crop { cx: 20.0, cy: 190.0, side: 260.0, theta: -1.2 },
            super::Crop { cx: 150.0, cy: 100.0, side: 64.0, theta: 0.0 },
        ] {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            super::sample(&px, w, h, stride, 2, 0, &c, &mut a);
            super::sample_ref(&px, w, h, stride, 2, 0, &c, &mut b);
            let bad = a.iter().zip(&b).filter(|(x, y)| (**x as i32 - **y as i32).abs() > 1).count();
            assert!(bad * 1000 <= a.len(), "{c:?}: {bad} of {} differ by more than 1", a.len());
        }
    }
}
