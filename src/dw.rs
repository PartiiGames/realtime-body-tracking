//! GPU (wgpu/WebGPU) glue for the NHWC depthwise 3x3 kernel (burn-cubecl dwconv_wgsl, from the patched burn crates):
//! one burn backend extension op, so a depthwise conv + bias + clip is one dispatch, through burn's fusion like any
//! other op. The activation comes in as the pointwise matmul left it, 2D [H*W, C] with H and W as parameters, and
//! leaves 2D for the next matmul: a reshape next to an extension op would be materialised by fusion as a copy.
//! Declines (layout, alignment, aliasing) run the same math on the backend's ops.
use burn::backend::backend_extension;
use burn::backend::tensor::FloatTensor;
use burn::tensor::Tensor;

/// flags: 1 bias, 2 clip.
#[backend_extension(Cube, Fusion: cfg(feature = "gpu"))]
pub trait DwBackend: burn::backend::Backend {
    #[fusion(dtype = x, shape = { burn::tensor::Shape::from(burn_cubecl::kernel::dwconv_wgsl::out_shape(x, [*h, *w], *stride,
        [(*pt, *pb), (*pl, *pr)]).expect("dwconv3 shape")) })]
    fn dwconv3(x: FloatTensor<Self>, wt: FloatTensor<Self>, b: FloatTensor<Self>, h: usize, w: usize, stride: usize, pt: usize,
        pb: usize, pl: usize, pr: usize, lo: f32, hi: f32, flags: u32) -> FloatTensor<Self>;
}

impl DwBackend for burn_cubecl::CubeBackend {
    fn dwconv3(x: FloatTensor<Self>, wt: FloatTensor<Self>, b: FloatTensor<Self>, h: usize, w: usize, stride: usize, pt: usize,
        pb: usize, pl: usize, pr: usize, lo: f32, hi: f32, flags: u32) -> FloatTensor<Self> {
        use burn_cubecl::kernel::dwconv_wgsl as k;
        let clip = (flags & 2 != 0).then_some((lo, hi));
        let pads = [(pt, pb), (pl, pr)];
        if let Some(y) = k::try_dwconv3(&x, &wt, (flags & 1 != 0).then_some(&b), [h, w], stride, pads, clip) {
            return y;
        }
        k::dwconv_declined();
        use burn::backend::ops::{FloatTensorOps, ModuleOps};
        use burn::tensor::ops::ConvOptions;
        type B = burn_cubecl::CubeBackend;
        let xs = x.meta.shape().to_vec();
        let oshape = k::out_shape(&xs, [h, w], stride, pads).expect("dwconv3 shape");
        let c = xs[xs.len() - 1];
        let x4 = if xs.len() == 2 {
            <B as FloatTensorOps<B>>::float_reshape(x, burn::tensor::Shape::from(vec![xs[0] / (h * w), h, w, c]))
        } else {
            x
        };
        let xn = <B as FloatTensorOps<B>>::float_permute(x4, &[0, 3, 1, 2]);
        let opts = ConvOptions { stride: [stride, stride], padding: pads, dilation: [1, 1], groups: c };
        let mut y = <B as ModuleOps<B>>::conv2d(xn, wt, (flags & 1 != 0).then_some(b), opts);
        if let Some((lo, hi)) = clip {
            y = <B as FloatTensorOps<B>>::float_clamp(y, lo.into(), hi.into());
        }
        let y = <B as FloatTensorOps<B>>::float_permute(y, &[0, 2, 3, 1]);
        <B as FloatTensorOps<B>>::float_reshape(y, burn::tensor::Shape::from(oshape))
    }
}

fn call(x: burn::tensor::DispatchTensor, w: Tensor<4>, b: Option<Tensor<1>>, hw: [usize; 2], stride: usize, pads: [(usize, usize); 2],
    clip: Option<(f32, f32)>) -> burn::tensor::DispatchTensor {
    let flags = b.is_some() as u32 | (clip.is_some() as u32) << 1;
    let (lo, hi) = clip.unwrap_or((f32::MIN, f32::MAX));
    // no bias: pass the weight in its slot (never read with flag 1 off)
    let bt = b.map(|b| b.into_dispatch()).unwrap_or_else(|| w.clone().into_dispatch());
    <burn::backend::Dispatch as DwBackend>::dwconv3(x, w.into_dispatch(), bt, hw[0], hw[1], stride, pads[0].0, pads[0].1, pads[1].0,
        pads[1].1, lo, hi, flags)
}

/// `x [B, H, W, C]` NHWC, `w [C, 1, 3, 3]`, `b [C]`; `pads` [(top, bottom), (left, right)]. Only call on a wgpu device.
pub fn dwconv3(x: Tensor<4>, w: Tensor<4>, b: Option<Tensor<1>>, stride: usize, pads: [(usize, usize); 2], clip: Option<(f32, f32)>) -> Tensor<4> {
    let [_, h, wd, _] = x.dims();
    Tensor::<4>::from_dispatch(call(x.into_dispatch(), w, b, [h, wd], stride, pads, clip))
}

/// The same on the 2D form `[B*H*W, C]` with `hw` = [H, W]; returns `[B*Ho*Wo, C]`.
pub fn dwconv3_2d(x: Tensor<2>, hw: [usize; 2], w: Tensor<4>, b: Option<Tensor<1>>, stride: usize, pads: [(usize, usize); 2],
    clip: Option<(f32, f32)>) -> Tensor<2> {
    Tensor::<2>::from_dispatch(call(x.into_dispatch(), w, b, hw, stride, pads, clip))
}
