//! PROTOTYPE face landmark net timing: ms per batch of N crops (forward + one readback), flex or wgpu (Metal on Mac).
//!   face_bench <dir with face.spec.json + face.safetensors> [iters] [batches, e.g. 1,2,4,6] [flex|wgpu]
//! Prints: FACEBENCH dev N p50 .. p90 .. ms per_face .. ms   (needs --features face)
use burn::tensor::Device;
use realtime_body_tracking::face::FaceMesh;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("usage: face_bench <dir> [iters] [batches] [flex|wgpu]");
    let iters: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let ns: Vec<usize> = a.get(3).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 4, 6]);
    let name = a.get(4).map(String::as_str).unwrap_or("flex");
    let dev = match name {
        #[cfg(feature = "gpu")]
        "wgpu" => Device::from(burn::backend::wgpu::WgpuDevice::default()),
        "flex" => Device::flex(),
        o => panic!("unknown device {o}"),
    };
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let t = Instant::now();
    let net = FaceMesh::load(&String::from_utf8(rd("face.spec.json")).unwrap(), &rd("face.safetensors"), &dev).unwrap();
    println!("load {:.1} ms ({name})", t.elapsed().as_secs_f64() * 1e3);
    let one: Vec<u8> = (0..256 * 256 * 3).map(|i| (((i / 3) % 256 * 7 + (i / 3) / 256 * 3 + i % 3 * 50) % 256) as u8).collect();
    for n in ns {
        let rgb = one.repeat(n);
        let t = Instant::now();
        pollster::block_on(net.run(&rgb)).unwrap(); // first: kernel compile / autotune
        let first = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..2 {
            pollster::block_on(net.run(&rgb)).unwrap();
        }
        let mut ms: Vec<f64> = (0..iters)
            .map(|_| {
                let t = Instant::now();
                pollster::block_on(net.run(&rgb)).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(|a, b| a.total_cmp(b));
        let (p50, p90) = (ms[ms.len() / 2], ms[(ms.len() * 9 / 10).min(ms.len() - 1)]);
        println!("FACEBENCH {name} N {n} p50 {p50:.2} p90 {p90:.2} ms per_face {:.2} ms first {first:.0} ms iters {iters}", p50 / n as f64);
    }
}
