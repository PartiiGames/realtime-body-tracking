//! CPU (flex) timing of the whole pose model, native or wasm32-wasip1 (wasmtime --dir).
//!   bench <dir with movenet_mp.spec.json + movenet_mp.safetensors> [iters] [sizes, e.g. 256,192,160] [flex|wgpu] [nchw|nhwc]
//! Prints one line per size: BENCH size N p50 .. p90 .. ms (forward + one readback + decode).
use burn::tensor::Device;
use realtime_body_tracking::movenet::{Layout, MoveNet, OPS};
use std::sync::atomic::Ordering;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("usage: bench <dir> [iters] [sizes]");
    let iters: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let sizes: Vec<usize> = a.get(3).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![256, 192, 160]);
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let dev = match a.get(4).map(String::as_str) {
        #[cfg(feature = "gpu-core")]
        Some("wgpu") => Device::from(burn::backend::wgpu::WgpuDevice::default()),
        Some("flex") | None => Device::flex(),
        Some(o) => panic!("unknown device {o}"),
    };
    let t = Instant::now();
    let net = MoveNet::load_with(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"), &dev,
        if a.get(5).map(String::as_str) == Some("nhwc") { Layout::Nhwc } else { Layout::Nchw }).unwrap();
    println!("load {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    for n in sizes {
        // smooth deterministic pattern (no camera image)
        let rgb: Vec<u8> = (0..n * n * 3).map(|i| (((i / 3) % n * 7 + (i / 3) / n * 3 + i % 3 * 50) % 256) as u8).collect();
        pollster::block_on(net.run(&rgb)).unwrap(); // warm-up
        // MMLOG=1: which kernel ran each matmul in one frame ('wgsl' = fmm, 'cubecl' = burn's/fusion's)
        #[cfg(feature = "vendor-kernels")]
        if std::env::var("MMLOG").is_ok() {
            burn_cubecl::kernel::fmm_wgsl::mm_log_enable(true);
            let e0 = burn_cubecl::kernel::fmm_wgsl::epilogue_launches();
            let (dl, dd) = (burn_cubecl::kernel::dwconv_wgsl::dwconv_launches(), burn_cubecl::kernel::dwconv_wgsl::dwconv_declines());
            pollster::block_on(net.run(&rgb)).unwrap();
            println!("MMLOG size {n}: epilogue launches in one frame {}", burn_cubecl::kernel::fmm_wgsl::epilogue_launches() - e0);
            println!("MMLOG size {n}: dw kernel {} (launches {}, declines {})", net.dw_gpu(),
                burn_cubecl::kernel::dwconv_wgsl::dwconv_launches() - dl, burn_cubecl::kernel::dwconv_wgsl::dwconv_declines() - dd);
            let l = burn_cubecl::kernel::fmm_wgsl::mm_log_take();
            burn_cubecl::kernel::fmm_wgsl::mm_log_enable(false);
            let (w, c) = (l.iter().filter(|x| x.contains("wgsl")).count(), l.iter().filter(|x| x.contains("cubecl")).count());
            let ep = l.iter().filter(|x| x.starts_with("wgsl ep")).count();
            println!("MMLOG size {n}: {} lines, wgsl {w} (epilogue {ep}, plain {}), cubecl {c}", l.len(), w - ep);
            for x in l.iter().filter(|x| x.starts_with("wgsl lhs")) {
                println!("MMLOG plain {x}");
            }
            for x in l.iter().filter(|x| !x.starts_with("wgsl")) {
                println!("MMLOG other {x}");
            }
            for x in l.iter().take(12) {
                println!("MMLOG {x}");
            }
        }
        let mut ms = Vec::new();
        OPS.store(0, Ordering::Relaxed);
        for _ in 0..iters {
            let t = Instant::now();
            let rows = pollster::block_on(net.run(&rgb)).unwrap();
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(rows.len(), 6);
        }
        ms.sort_by(f64::total_cmp);
        let q = |p: f64| ms[((ms.len() - 1) as f64 * p).round() as usize];
        println!("BENCH size {n} iters {iters} p50 {:.1} p90 {:.1} min {:.1} ms ops/frame {}", q(0.5), q(0.9), ms[0], OPS.load(Ordering::Relaxed) / iters as u64);
    }
}
