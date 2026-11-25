//! The v0 joint set: the 17 COCO keypoints MoveNet outputs, in MoveNet's order.
pub const N: usize = 17;
pub const NAMES: [&str; N] = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle",
];
/// Per-joint OKS sigmas (COCO), used by the tracker's similarity.
pub const OKS_SIGMA: [f32; N] = [
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089,
    0.089,
];
/// Left/right partner of each joint (for mirroring the front camera).
pub const MIRROR: [usize; N] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15];

pub fn index(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| *n == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mirror_is_an_involution_and_swaps_sides() {
        for i in 0..N {
            assert_eq!(MIRROR[MIRROR[i]], i);
            let (a, b) = (NAMES[i], NAMES[MIRROR[i]]);
            assert_eq!(a.replace("left", "X").replace("right", "left").replace('X', "right"), b);
        }
    }
}
