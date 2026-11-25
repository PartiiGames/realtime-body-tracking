//! Browser entry (feature `web`, wasm32-unknown-unknown): MoveNet on WebGPU for a browser A/B bench (a fresh page per
//! setting) and a pose Worker. WebGPU init: exclusive memory pages, the default tasks_max, the I32 int dtype.
//!   const p = await Pose.load(specJson, weights, "nhwc", fmm, dw, 5);   // 5 warm-up frames
//!   const rows = await p.run(rgb);   // Float32Array [6*56], the model's rows (one readback, awaited inside)
//! `fmm` and `dw` set PROCESS-WIDE kernel switches: in the browser the page/Worker is the process, so they apply to
//! that page only. Both default to off until a browser A/B shows a win.
//! For games (via a JS Worker): `frame(rgb, t_ms, min_score)` returns tracked, One-Euro-smoothed people
//! as JSON; the camera frames never leave the Worker.
use crate::movenet::{Layout, MoveNet, OPS};
use crate::{decode, one_euro::{OneEuro, Params}, skeleton, track::Tracker};
use burn::tensor::Device;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Pose {
    net: MoveNet,
    tracker: RefCell<Tracker>,
    /// per track id: x and y filters per joint
    smooth: RefCell<HashMap<u32, [[OneEuro; 2]; skeleton::N]>>,
}

#[allow(dead_code)]
fn err(e: impl std::fmt::Debug) -> JsError {
    JsError::new(&format!("{e:?}"))
}

/// A smooth deterministic test frame (no camera image), as the native bench.
fn pattern(n: usize) -> Vec<u8> {
    (0..n * n * 3).map(|i| (((i / 3) % n * 7 + (i / 3) / n * 3 + i % 3 * 50) % 256) as u8).collect()
}

#[wasm_bindgen]
impl Pose {
    /// `layout`: "nchw" or "nhwc"; `fmm`: the patched WGSL f32 matmul (+ epilogue fold); `dw`: the NHWC depthwise
    /// kernel; `warmup`: frames run on a test pattern before returning.
    pub async fn load(spec_json: String, weights: Vec<u8>, layout: String, fmm: bool, dw: bool, warmup: u32) -> Result<Pose, JsError> {
        Self::load_on(spec_json, weights, layout, fmm, dw, warmup, "webgpu".into(), 256).await
    }

    /// As `load`; `backend`: "webgpu" or "cpu" (flex, wasm simd128, one thread); `side`: input size (multiple of 32;
    /// 256, 192 or 160) for the warm-up frames.
    pub async fn load_on(spec_json: String, weights: Vec<u8>, layout: String, fmm: bool, dw: bool, warmup: u32, backend: String, side: u32) -> Result<Pose, JsError> {
        #[cfg(not(feature = "gpu-core"))]
        let device = {
            let _ = (fmm, dw, &backend);
            Device::flex()
        };
        #[cfg(feature = "gpu-core")]
        let device = if backend == "cpu" {
            Device::flex()
        } else {
            use burn::tensor::IntDType;
            // switches before the first op
            #[cfg(feature = "vendor-kernels")]
            {
                burn_cubecl::kernel::fmm_wgsl::set_enabled(fmm);
                burn_cubecl::kernel::dwconv_wgsl::set_enabled(dw);
            }
            #[cfg(not(feature = "vendor-kernels"))]
            let _ = (fmm, dw);
            use burn_wgpu::{MemoryConfiguration, RuntimeOptions, WgpuDevice, graphics::AutoGraphicsApi, init_setup_async};
            let mut o = RuntimeOptions::default();
            o.memory_config = MemoryConfiguration::ExclusivePages;
            let wd = WgpuDevice::new(Default::default());
            init_setup_async::<AutoGraphicsApi>(&wd, o).await;
            let mut device = Device::from(wd);
            device.configure(IntDType::I32).map_err(err)?;
            device
        };
        let layout = match layout.as_str() {
            "nchw" => Layout::Nchw,
            "nhwc" => Layout::Nhwc,
            o => return Err(JsError::new(&format!("layout {o}: nchw or nhwc"))),
        };
        let net = MoveNet::load_with(&spec_json, &weights, &device, layout).map_err(|e| JsError::new(&e))?;
        let frame = pattern(side as usize);
        for _ in 0..warmup {
            net.run(&frame).await.map_err(|e| JsError::new(&e))?;
        }
        Ok(Pose { net, tracker: RefCell::new(Tracker::default()), smooth: RefCell::new(HashMap::new()) })
    }

    /// One frame: RGB u8 [side*side*3] (side a multiple of 32; 256 default) -> the model's rows [6*56] (y, x, score
    /// per joint; box; person score), after the single readback.
    pub async fn run(&self, rgb: Vec<u8>) -> Result<Vec<f32>, JsError> {
        OPS.store(0, Ordering::Relaxed);
        let rows = self.net.run(&rgb).await.map_err(|e| JsError::new(&e))?;
        Ok(rows.iter().flatten().copied().collect())
    }

    /// One camera frame for a game: RGB u8 [side*side*3] (letterboxed square), `t_ms` a monotonic time. Returns JSON
    /// `[{"id":1,"score":0.71,"joints":[[x,y,conf],...17 in skeleton order]}]`, x/y in 0..1 of the square input,
    /// smoothed (One Euro, dance tuning) and tracked (stable ids across frames).
    pub async fn frame(&self, rgb: Vec<u8>, t_ms: f64, min_score: f32) -> Result<String, JsError> {
        OPS.store(0, Ordering::Relaxed);
        let rows = self.net.run(&rgb).await.map_err(|e| JsError::new(&e))?;
        let dets = decode::people(&rows, min_score);
        let ids = self.tracker.borrow_mut().update(&dets);
        let live: Vec<u32> = self.tracker.borrow().tracks.iter().map(|t| t.id).collect();
        let mut sm = self.smooth.borrow_mut();
        sm.retain(|id, _| live.contains(id));
        let t = t_ms / 1000.0;
        let mut out = String::from("[");
        for (n, (id, di)) in ids.iter().enumerate() {
            let d = &dets[*di];
            let f = sm.entry(*id).or_insert_with(|| [[OneEuro::default(); 2]; skeleton::N]);
            if n > 0 { out.push(','); }
            out.push_str(&format!("{{\"id\":{},\"score\":{:.3},\"joints\":[", id, d.score));
            for (k, j) in d.joints.iter().enumerate() {
                // rows are [y, x, score]
                let x = f[k][0].filter(&Params::DANCE, t, j[1]);
                let y = f[k][1].filter(&Params::DANCE, t, j[0]);
                if k > 0 { out.push(','); }
                out.push_str(&format!("[{x:.4},{y:.4},{:.3}]", j[2]));
            }
            out.push_str("]}");
        }
        out.push(']');
        Ok(out)
    }

    /// Joint names in the order `frame` uses (COCO-17).
    pub fn joint_names() -> Vec<String> {
        skeleton::NAMES.iter().map(|s| s.to_string()).collect()
    }

    /// Interpreter ops issued by the last `run`.
    pub fn ops(&self) -> u32 {
        OPS.load(Ordering::Relaxed) as u32
    }

    /// Whether the depthwise convs run as the WGSL kernel (dw switch on, NHWC, WebGPU).
    pub fn dw_kernel(&self) -> bool {
        self.net.dw_gpu()
    }

    /// The test frame the bench can feed (256x256x3).
    pub fn test_frame() -> Vec<u8> {
        pattern(256)
    }
}
