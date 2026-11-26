//! Real-time multi-person body pose on the device: MoveNet MultiPose (Apache-2.0) on burn, wgpu (Metal, Vulkan,
//! DX12, WebGPU) or the flex CPU backend, with tracking ids and One Euro smoothing.
//!
//! Public API: [`native`] (load the model, pose a frame, JSON for games), [`capture`] (camera and video frames on
//! Apple platforms, feature `camera`), [`skeleton`] (the 17 COCO joints), [`drive`] (body-drive helpers), [`Body3D`]
//! (3D joints per person in metres, feature `blaze`: `Pose::load_blaze` / `Pose::world`).
//! Other modules are internals (public only with the `internals` feature, for tests and benches; not a stable API).
//! Weights are data, fetched by the host and pinned by sha256: see [`native::files`] and NOTICE. With feature
//! `download`, `weights::ensure` fetches and checks them into a per-user cache.
/// Internal modules: `pub` (hidden from docs) with the `internals` feature for tests and benches, private otherwise.
macro_rules! internal {
    ($($(#[$m:meta])* $name:ident;)*) => {$(
        $(#[$m])* #[cfg(feature = "internals")] #[doc(hidden)] pub mod $name;
        $(#[$m])* #[cfg(not(feature = "internals"))] #[allow(dead_code, unused_imports)] mod $name;
    )*};
}
internal! {
    #[cfg(all(feature = "coreml", target_vendor = "apple"))] coreml;
    decode;
    #[cfg(feature = "vendor-kernels")] dw;
    movenet;
    st;
    one_euro;
    track;
    #[cfg(feature = "blaze")] blaze;
    #[cfg(any(feature = "face", feature = "blaze"))] crop;
    #[cfg(feature = "face")] face;
    #[cfg(feature = "face")] face_canonical;
}
#[cfg(feature = "blaze")]
pub use blaze::Body3D;
#[cfg(feature = "face")]
pub use face::Head;

#[cfg(all(feature = "camera", target_vendor = "apple"))]
pub mod capture;
pub mod drive;
pub mod governor;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
pub mod skeleton;
#[cfg(not(target_arch = "wasm32"))]
pub mod unpack;
#[cfg(all(feature = "web", target_arch = "wasm32"))]
pub mod web;
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
pub mod weights;

/// One person's 2D joints in normalised image coords: [y, x, score] per joint (MoveNet's order), plus the box.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose2D {
    pub joints: [[f32; 3]; skeleton::N],
    /// Person score.
    pub score: f32,
}

