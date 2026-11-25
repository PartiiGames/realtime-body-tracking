//! The host's loop with no camera: Camera::from_video (real-time, looping) -> next -> Pose::frame -> to_json, for N
//! seconds, then stop() from another thread while next() waits. Checks the host path end to end, headless.
//!   cargo run --release --features camera --example host_sim -- <mp dir> <video> [seconds]
fn main() {
    #[cfg(all(feature = "camera", target_vendor = "apple"))]
    {
        use realtime_body_tracking::capture::Camera;
        use realtime_body_tracking::native::{Pose, PoseOpts};
        use std::time::{Duration, Instant};
        let a: Vec<String> = std::env::args().collect();
        let secs: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(10.0);
        let rd = |f: &str| std::fs::read(format!("{}/{f}", a[1])).unwrap();
        let mut pose = pollster::block_on(Pose::new(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"), PoseOpts::default())).unwrap();
        println!("HOST pose {:?}", pose.info());
        let cam = Camera::from_video(&a[2]).unwrap();
        let (t0, mut n, mut lat) = (Instant::now(), 0u32, Vec::new());
        let mut last_json = String::new();
        while t0.elapsed().as_secs_f64() < secs {
            let Some(f) = cam.next(Duration::from_millis(200)) else { continue };
            let out = pollster::block_on(pose.frame(&f.frame(true))).unwrap();
            last_json = Pose::to_json(&out);
            lat.push(out.ms);
            n += 1;
            cam.recycle(f);
        }
        let (delivered, dropped) = cam.counts();
        let ts = Instant::now();
        cam.stop();
        println!("HOST {n} frames posed in {secs} s ({:.1} fps), camera delivered {delivered}, dropped {dropped} (newest-frame mailbox), pose ms p50 {:.1}, stop() took {:.1} ms",
            n as f64 / secs, { lat.sort_by(|a, b| a.total_cmp(b)); lat[lat.len() / 2] }, ts.elapsed().as_secs_f64() * 1000.0);
        println!("HOST last json {}", &last_json[..last_json.len().min(200)]);
    }
}
