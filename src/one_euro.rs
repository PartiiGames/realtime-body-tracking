//! One Euro filter (Casiez, Roussel, Vogel, CHI 2012): adaptive low-pass, low jitter when still, low lag when moving.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub min_cutoff: f32,
    pub beta: f32,
    pub d_cutoff: f32,
}
impl Params {
    /// Tuned for dance: some jitter allowed in exchange for low lag. To be re-tuned on recorded joints.
    pub const DANCE: Params = Params { min_cutoff: 1.5, beta: 0.4, d_cutoff: 1.0 };
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OneEuro {
    x: Option<f32>,
    dx: f32,
    t: f64,
}

fn alpha(cutoff: f32, dt: f32) -> f32 {
    let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff);
    1.0 / (1.0 + tau / dt)
}

impl OneEuro {
    /// `t` in seconds (monotonic). Returns the filtered value.
    pub fn filter(&mut self, p: &Params, t: f64, x: f32) -> f32 {
        let Some(prev) = self.x else {
            self.x = Some(x);
            self.t = t;
            return x;
        };
        let dt = ((t - self.t) as f32).max(1e-4);
        self.t = t;
        let a_d = alpha(p.d_cutoff, dt);
        self.dx = a_d * ((x - prev) / dt) + (1.0 - a_d) * self.dx;
        let cutoff = p.min_cutoff + p.beta * self.dx.abs();
        let a = alpha(cutoff, dt);
        let y = a * x + (1.0 - a) * prev;
        self.x = Some(y);
        y
    }
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn noise(i: u32) -> f32 {
        // deterministic pseudo-noise in [-1, 1]
        let h = i.wrapping_mul(2654435761).rotate_left(13) ^ 0x9e3779b9;
        (h % 20001) as f32 / 10000.0 - 1.0
    }
    #[test]
    fn still_signal_jitter_drops() {
        let (p, mut f) = (Params::DANCE, OneEuro::default());
        let (mut raw, mut out, mut last) = (0.0f32, 0.0f32, None::<f32>);
        for i in 0..600 {
            let x = 0.5 + 0.01 * noise(i);
            let y = f.filter(&p, i as f64 / 60.0, x);
            if let Some(l) = last {
                if i > 60 {
                    out += (y - l).abs();
                    raw += (0.01 * (noise(i) - noise(i - 1))).abs();
                }
            }
            last = Some(y);
        }
        assert!(out < raw * 0.5, "frame-to-frame jitter {out} vs raw {raw}");
    }
    #[test]
    fn fast_move_has_small_lag() {
        let (p, mut f) = (Params::DANCE, OneEuro::default());
        let mut y = 0.0;
        for i in 0..60 {
            let x = i as f32 * 0.02; // 1.2 units/s ramp at 60 Hz
            y = f.filter(&p, i as f64 / 60.0, x);
        }
        let lag = 59.0 * 0.02 - y;
        assert!(lag < 0.06, "lag {lag} (~3 frames max)");
    }
}
