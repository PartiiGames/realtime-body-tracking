//! BlazePose landmark net timing: ms per batch of N person crops (forward + one readback), flex or wgpu (Metal on Mac).
//!   blaze_bench <dir with blaze_<v>.spec.json + .safetensors> <variant lite|full|heavy> [iters] [batches, default 1,4] [flex|wgpu]
//! Prints: BLAZEBENCH dev variant N p50 .. p90 .. ms per_person .. ms   (needs --features blaze)
use burn::tensor::Device;
use realtime_body_tracking::blaze::BlazeNet;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("usage: blaze_bench <dir> <variant> [iters] [batches] [flex|wgpu]");
    let v = a.get(2).map(String::as_str).unwrap_or("lite");
    let iters: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let ns: Vec<usize> = a.get(4).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 4]);
    let name = a.get(5).map(String::as_str).unwrap_or("flex");
    let dev = match name {
        #[cfg(feature = "gpu")]
        "wgpu" => Device::from(burn::backend::wgpu::WgpuDevice::default()),
        "flex" => Device::flex(),
        o => panic!("unknown device {o}"),
    };
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let t = Instant::now();
    let net = BlazeNet::load(&String::from_utf8(rd(&format!("blaze_{v}.spec.json"))).unwrap(), &rd(&format!("blaze_{v}.safetensors")), &dev).unwrap();
    println!("load {:.1} ms ({name} {v})", t.elapsed().as_secs_f64() * 1e3);
    let one: Vec<u8> = (0..256 * 256 * 3).map(|i| (((i / 3) % 256 * 7 + (i / 3) / 256 * 3 + i % 3 * 50) % 256) as u8).collect();
    for n in ns {
        let rgb = one.repeat(n);
        let t = Instant::now();
        pollster::block_on(net.run(&rgb)).unwrap(); // first: kernel compile / autotune
        let first = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..5 {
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
        println!("BLAZEBENCH {name} {v} N {n} p50 {p50:.2} p90 {p90:.2} ms per_person {:.2} ms first {first:.0} ms iters {iters}", p50 / n as f64);
    }
}
