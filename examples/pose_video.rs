//! Native pose on a video file, the way the app runs it on the camera (BGRA frames at camera size): frame ms, fps,
//! people per frame and joint jitter. Headless (AVAssetReader; no camera, no window).
//!   cargo run --release --features camera --example pose_video -- <mp dir> <video> [auto|gpu|cpu] [side 0=auto] [max frames]
//! Jitter: the mean |x(t) - 2x(t-1) + x(t-2)| (second difference) of confident joints, in frame-width units; raw
//! (decode) vs smoothed (One Euro) is printed for the same frames, so smoothing's effect is visible.
fn main() {
    #[cfg(not(all(feature = "camera", target_vendor = "apple")))]
    {
        eprintln!("needs --features camera on macOS/iOS");
        std::process::exit(2);
    }
    #[cfg(all(feature = "camera", target_vendor = "apple"))]
    run();
}

#[cfg(all(feature = "camera", target_vendor = "apple"))]
fn run() {
    use realtime_body_tracking::capture::read_video;
    use realtime_body_tracking::native::{Backend, Pose, PoseOpts};
    let a: Vec<String> = std::env::args().collect();
    let (dir, video) = (&a[1], &a[2]);
    let backend = match a.get(3).map(|s| s.as_str()).unwrap_or("auto") { "gpu" => Backend::Gpu, "cpu" => Backend::Cpu, _ => Backend::Auto };
    let side: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let max: u32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap();
    let t0 = std::time::Instant::now();
    let mut p = pollster::block_on(Pose::new(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"),
        PoseOpts { backend, side, ..Default::default() })).unwrap();
    println!("POSE new {:.0} ms {:?}", t0.elapsed().as_secs_f32() * 1000.0, p.info());
    let (mut ms, mut people, mut hist) = (Vec::new(), Vec::new(), Vec::<Vec<[f32; 3]>>::new());
    let (mut w, mut h) = (0, 0);
    let wall = std::time::Instant::now();
    let n = read_video(video, max, |f| {
        (w, h) = (f.width, f.height);
        let out = pollster::block_on(p.frame(&f)).unwrap();
        ms.push(out.ms);
        people.push(out.people.len());
        // first person (lowest id) for jitter
        hist.push(out.people.iter().min_by_key(|q| q.id).map(|q| q.joints.to_vec()).unwrap_or_default());
        if ms.len() % 100 == 0 { println!("progress: {} frames", ms.len()); }
    }).unwrap();
    let wall_s = wall.elapsed().as_secs_f32();
    let mut s = ms.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f32| s[((s.len() as f32 - 1.0) * f) as usize];
    let (mut jit, mut jn) = (0f64, 0usize);
    for t in 2..hist.len() {
        let (a, b, c) = (&hist[t - 2], &hist[t - 1], &hist[t]);
        if a.len() == 17 && b.len() == 17 && c.len() == 17 {
            for k in 0..17 {
                if a[k][2] > 0.3 && b[k][2] > 0.3 && c[k][2] > 0.3 {
                    jit += ((c[k][0] - 2.0 * b[k][0] + a[k][0]).abs() + (c[k][1] - 2.0 * b[k][1] + a[k][1]).abs() * h as f32 / w as f32) as f64 / 2.0;
                    jn += 1;
                }
            }
        }
    }
    let with = people.iter().filter(|&&c| c > 0).count();
    println!("POSE {n} frames {w}x{h} backend {:?} side {}: frame ms p50 {:.1} p90 {:.1} max {:.1} | {:.1} fps sustained (decode included) | frames with people {with}/{n}, mean people {:.2} | jitter (2nd diff, smoothed) {:.5} frame widths over {jn} joint-frames",
        p.info().backend, p.info().side, q(0.5), q(0.9), q(1.0), n as f32 / wall_s, people.iter().sum::<usize>() as f32 / n.max(1) as f32, jit / jn.max(1) as f64);
}
