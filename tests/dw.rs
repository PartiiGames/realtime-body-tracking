//! The NHWC depthwise 3x3 WGSL kernel (vendor dwconv_wgsl via src/dw.rs) against burn's conv2d (groups = C) on the
//! CPU (flex): odd sizes, stride 1 and 2, SAME_UPPER and symmetric pads, with and without bias and clip, and an input
//! that is a slice of a bigger buffer (unaligned offset). Needs a GPU: POSE_GPU=1 MOTIONII_DWCONV=1.
#![cfg(feature = "vendor-kernels")]
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s % 2001) as f32 / 1000.0 - 1.0 }).collect()
}

#[test]
fn dw_kernel_matches_burn_conv() {
    if std::env::var("POSE_GPU").is_err() || std::env::var("MOTIONII_DWCONV").as_deref() != Ok("1") {
        eprintln!("skipped: set POSE_GPU=1 MOTIONII_DWCONV=1");
        return;
    }
    let gpu = Device::from(burn::backend::wgpu::WgpuDevice::default());
    let cpu = Device::flex();
    let l0 = burn_cubecl::kernel::dwconv_wgsl::dwconv_launches();
    let d0 = burn_cubecl::kernel::dwconv_wgsl::dwconv_declines();
    // (h, w, c, stride, pads, bias, clip, sliced)
    let cases: &[(usize, usize, usize, usize, [(usize, usize); 2], bool, bool, bool)] = &[
        (16, 16, 24, 1, [(1, 1), (1, 1)], true, true, false),
        (16, 16, 24, 2, [(0, 1), (0, 1)], true, true, false),
        (7, 5, 3, 1, [(1, 1), (1, 1)], true, false, false),
        (9, 11, 17, 2, [(1, 1), (1, 1)], false, true, false),
        (9, 11, 17, 2, [(1, 1), (0, 1)], true, true, true),
        (3, 3, 1, 1, [(0, 0), (0, 0)], false, false, false),
        (128, 128, 48, 1, [(1, 1), (1, 1)], true, true, false),
    ];
    let mut worst = 0f32;
    for (n, &(h, w, c, s, pads, bias, clip, sliced)) in cases.iter().enumerate() {
        let xv = data(h * w * c + 7, n as u32);
        let wv = data(c * 9, 100 + n as u32);
        let bv = data(c, 200 + n as u32);
        let mk = |dev: &Device| {
            let x = if sliced {
                Tensor::<1>::from_data(TensorData::new(xv.clone(), vec![h * w * c + 7]), dev).slice([7..h * w * c + 7]).reshape([1, h, w, c])
            } else {
                Tensor::<1>::from_data(TensorData::new(xv[..h * w * c].to_vec(), vec![h * w * c]), dev).reshape([1, h, w, c])
            };
            let wt = Tensor::<4>::from_data(TensorData::new(wv.clone(), vec![c, 1, 3, 3]), dev);
            let bt = bias.then(|| Tensor::<1>::from_data(TensorData::new(bv.clone(), vec![c]), dev));
            (x, wt, bt)
        };
        let lim = clip.then_some((0.0f32, 0.6f32));
        let (x, wt, bt) = mk(&gpu);
        let got: Vec<f32> = realtime_body_tracking::dw::dwconv3(x, wt, bt, s, pads, lim).into_data().to_vec().unwrap();
        // the 2D form [H*W, C] (as the interpreter calls it, straight from a pointwise matmul) must give the same
        let (x, wt, bt) = mk(&gpu);
        let got2: Vec<f32> = realtime_body_tracking::dw::dwconv3_2d(x.reshape([h * w, c]), [h, w], wt, bt, s, pads, lim).into_data().to_vec().unwrap();
        assert_eq!(got, got2, "case {n}: 2D form differs from 4D");
        let (x, wt, bt) = mk(&cpu);
        let opts = ConvOptions { stride: [s, s], padding: pads, dilation: [1, 1], groups: c };
        let mut r = conv2d(x.permute([0, 3, 1, 2]), wt, bt, opts);
        if let Some((lo, hi)) = lim {
            r = r.clamp(lo, hi);
        }
        let want: Vec<f32> = r.permute([0, 2, 3, 1]).into_data().to_vec().unwrap();
        assert_eq!(got.len(), want.len(), "case {n} size");
        let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("DW case {n} {h}x{w}x{c} s{s} pads {pads:?} bias {bias} clip {clip} sliced {sliced}: maxabs {e:.3e}");
        worst = worst.max(e);
    }
    let (l, d) = (burn_cubecl::kernel::dwconv_wgsl::dwconv_launches() - l0, burn_cubecl::kernel::dwconv_wgsl::dwconv_declines() - d0);
    println!("DW worst {worst:.3e}, launches {l}, declines {d}");
    assert!(worst < 1e-5, "dw kernel differs from burn's conv: {worst}");
    assert_eq!(l as usize, 2 * cases.len(), "every case (4D and 2D) should launch the kernel (declines {d})");
}
