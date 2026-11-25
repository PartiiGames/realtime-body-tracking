//! Native pose timing with no camera and no AVFoundation (Linux/Windows GPU boxes): the same Pose::frame path as
//! pose_video (BGRA frame at camera size -> letterbox -> MoveNet MultiPose -> decode -> track -> One Euro), on a
//! synthetic 1280x720 frame (stick figures drawn here: no image file, nothing internal) or one raw BGRA frame
//! (`ffmpeg -i x.png -frames:v 1 -pix_fmt bgra -f rawvideo x.bgra`). 1 person and 4 people (a 2x2 tile) interleaved
//! ABAB in rounds, per side. Prints every wgpu adapter and the one a default device picks. Headless.
//!   pose_raw <mp dir> [gpu|cpu] [sides, e.g. 256,192] [frames per block] [rounds] [raw.bgra WxH]
//! The 4-person frame: four figures side by side at full height (a dance game's line-up), or, with a raw frame, the
//! raw frame shrunk 2x into each quadrant.
//! BODY_TRACKING_GPU_API=vulkan|dx12 pins the crate's GPU API (cubecl ignores WGPU_BACKEND). POSE_RAW_GL=1 also lists
//! wgpu's GL adapters (that loads libEGL: with NVIDIA the process then aborts at exit, see native::native_api). POSE_RAW_EXIT=sync (sync the device before main returns) | _exit (sync,
//! flush, then _exit(0): no atexit handlers) to bisect the teardown abort.
fn main() {
    use realtime_body_tracking::native::{Backend, Frame, PixelFormat, Pose, PoseOpts};
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("usage: pose_raw <mp dir> [gpu|cpu] [sides] [frames] [rounds] [raw WxH]");
    let backend = match a.get(2).map(String::as_str).unwrap_or("gpu") { "cpu" => Backend::Cpu, "auto" => Backend::Auto, _ => Backend::Gpu };
    let sides: Vec<u32> = a.get(3).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![256, 192]);
    let n: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(100);
    let rounds: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut four_raw = None;
    let (w, h, one) = match (a.get(6), a.get(7)) {
        (Some(p), Some(wh)) => {
            let (w, h) = wh.split_once('x').map(|(w, h)| (w.parse::<usize>().unwrap(), h.parse::<usize>().unwrap())).expect("WxH");
            let px = std::fs::read(p).unwrap();
            assert!(px.len() >= w * h * 4, "raw frame too short");
            four_raw = Some(());
            (w, h, px[..w * h * 4].to_vec())
        }
        _ => {
            let (w, h) = (1280, 720);
            let mut px = background(w, h);
            figure(&mut px, w, h, w as f32 / 2.0, h as f32 * 0.08, h as f32 * 0.84, 0);
            (w, h, px)
        }
    };
    let four = if four_raw.is_some() {
        // the raw frame shrunk 2x into each quadrant (nearest), so each person is half the size
        let mut four = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = ((x % (w / 2)) * 2, (y % (h / 2)) * 2);
                four[(y * w + x) * 4..][..4].copy_from_slice(&one[(sy * w + sx) * 4..][..4]);
            }
        }
        four
    } else {
        // four players side by side at full height, each in their own pose and clothes
        let mut px = background(w, h);
        for k in 0..4 {
            figure(&mut px, w, h, w as f32 * (k as f32 * 2.0 + 1.0) / 8.0, h as f32 * 0.1, h as f32 * 0.8, k + 1);
        }
        px
    };
    #[cfg(feature = "gpu")]
    if backend != Backend::Cpu {
        adapters();
    }
    println!("RAW cpu threads {} frame {w}x{h}", std::thread::available_parallelism().map(|x| x.get()).unwrap_or(0));
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let (spec, weights) = (String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), rd("movenet_mp.safetensors"));
    for side in sides {
        let t0 = std::time::Instant::now();
        let mut p = pollster::block_on(Pose::new(&spec, &weights, PoseOpts { backend, side, ..Default::default() })).unwrap();
        println!("RAW new {:.0} ms (load + first-run compile + warm-up) {:?}", t0.elapsed().as_secs_f32() * 1000.0, p.info());
        let (mut ms, mut ppl) = ([Vec::new(), Vec::new()], [0usize, 0]);
        let mut t_ms = 0.0;
        for r in 0..rounds {
            for (k, px) in [&one, &four].into_iter().enumerate() {
                p.reset();
                for _ in 0..n {
                    let f = Frame { px, format: PixelFormat::Bgra8, width: w as u32, height: h as u32, stride: w as u32 * 4, t_ms, mirror: false };
                    let out = pollster::block_on(p.frame(&f)).unwrap();
                    t_ms += 33.3;
                    ms[k].push(out.ms);
                    ppl[k] += out.people.len();
                }
            }
            println!("progress: side {side} round {}/{rounds}", r + 1);
        }
        if std::env::var("POSE_RAW_DUMP").is_ok() {
            // the 4-person frame's people (what the decode found), for checking the synthetic line-up
            p.reset();
            let f = Frame { px: &four, format: PixelFormat::Bgra8, width: w as u32, height: h as u32, stride: w as u32 * 4, t_ms, mirror: false };
            let out = pollster::block_on(p.frame(&f)).unwrap();
            for q in &out.people {
                let (xs, ys): (Vec<f32>, Vec<f32>) = q.joints.iter().map(|j| (j[0], j[1])).unzip();
                println!("DUMP side {side} person {} score {:.2} x {:.2}..{:.2} y {:.2}..{:.2}", q.id, q.score,
                    xs.iter().cloned().fold(9.0, f32::min), xs.iter().cloned().fold(-9.0, f32::max), ys.iter().cloned().fold(9.0, f32::min), ys.iter().cloned().fold(-9.0, f32::max));
            }
        }
        for (k, label) in ["1 person", "4 people"].into_iter().enumerate() {
            let mut s = ms[k].clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let q = |f: f32| s[((s.len() as f32 - 1.0) * f).round() as usize];
            println!("RAW backend {:?} side {} {label}: frame ms p50 {:.2} p90 {:.2} min {:.2} max {:.2} over {} frames (ABAB, {rounds} rounds) | detected {:.2} people/frame",
                p.info().backend, p.info().side, q(0.5), q(0.9), s[0], s[s.len() - 1], s.len(), ppl[k] as f32 / s.len() as f32);
        }
    }
    let mode = std::env::var("POSE_RAW_EXIT").unwrap_or_default();
    #[cfg(feature = "gpu")]
    if (mode == "sync" || mode == "_exit") && backend != Backend::Cpu {
        let r = burn::tensor::Device::from(burn_wgpu::WgpuDevice::default()).sync();
        println!("EXIT sync {r:?}");
    }
    println!("EXIT main returns ({})", if mode.is_empty() { "normal" } else { &mode });
    if mode == "_exit" {
        use std::io::Write;
        std::io::stdout().flush().ok();
        unsafe extern "C" {
            fn _exit(code: i32) -> !;
        }
        unsafe { _exit(0) }
    }
}

/// Every adapter wgpu sees on each API, and what a default device (HighPerformance, the API burn settles on) gets.
#[cfg(feature = "gpu")]
fn adapters() {
    use burn_wgpu::wgpu;
    let gl = std::env::var("POSE_RAW_GL").is_ok();
    let mut list = vec![wgpu::Backends::VULKAN, wgpu::Backends::DX12, wgpu::Backends::METAL];
    if gl {
        list.push(wgpu::Backends::GL);
    }
    for b in list {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: b, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        for ad in pollster::block_on(inst.enumerate_adapters(b)) {
            let i = ad.get_info();
            println!("ADAPTER {:?} {:?} '{}' vendor {:#06x} device {:#06x} driver '{}' '{}'", i.backend, i.device_type, i.name, i.vendor, i.device, i.driver, i.driver_info);
        }
    }
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: if gl { wgpu::Backends::all() } else { wgpu::Backends::PRIMARY }, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    match pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })) {
        Ok(ad) => {
            let i = ad.get_info();
            println!("ADAPTER default(HighPerformance) {:?} {:?} '{}' driver '{}' '{}'", i.backend, i.device_type, i.name, i.driver, i.driver_info);
        }
        Err(e) => println!("ADAPTER default: none ({e})"),
    }
}

fn background(w: usize, h: usize) -> Vec<u8> {
    let mut px = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let v = (150.0 + 60.0 * (y as f32 / h as f32) - 30.0 * (x as f32 / w as f32)) as u8;
            px[(y * w + x) * 4..][..4].copy_from_slice(&[v, v.saturating_sub(10), v.saturating_sub(25), 255]);
        }
    }
    px
}

/// A filled stick figure (head, torso, arms out and up, legs apart), top of head at y0, height ht, centred on cx.
fn figure(px: &mut [u8], w: usize, h: usize, cx: f32, y0: f32, ht: f32, seed: u32) {
    let u = ht / 8.0; // head heights
    let p = |x: f32, y: f32| (cx + x * u, y0 + y * u);
    let (neck, hip) = (p(0.0, 1.2), p(0.0, 4.0));
    let (ls, rs, lh, rh) = (p(-0.9, 1.5), p(0.9, 1.5), p(-0.6, 4.0), p(0.6, 4.0));
    // seed 0: arms out and up; 1: both up; 2: down at the sides; 3: one up one out; 4: hands on hips
    let (le, re, lw, rw) = match seed {
        1 => (p(-1.3, 0.8), p(1.3, 0.8), p(-1.0, -0.6), p(1.0, -0.6)),
        2 => (p(-1.1, 2.9), p(1.1, 2.9), p(-1.2, 4.1), p(1.2, 4.1)),
        3 => (p(-1.4, 0.7), p(1.7, 2.6), p(-1.1, -0.6), p(1.9, 3.9)),
        4 => (p(-1.6, 2.6), p(1.6, 2.6), p(-0.8, 3.7), p(0.8, 3.7)),
        _ => (p(-1.9, 2.4), p(1.9, 2.4), p(-2.4, 1.2), p(2.4, 1.2)),
    };
    let (lk, rk, la, ra) = (p(-0.9, 5.9), p(0.9, 5.9), p(-1.2, 7.9), p(1.2, 7.9));
    let shirts = [[60u8, 60, 190, 255], [180, 90, 40, 255], [50, 160, 60, 255], [40, 170, 220, 255], [150, 60, 150, 255]];
    let skins = [[120u8, 150, 205, 255], [70, 100, 150, 255], [150, 180, 225, 255], [60, 80, 120, 255], [110, 140, 190, 255]];
    let (shirt, pants, skin) = (shirts[seed as usize % 5], [120u8, 60, 40, 255], skins[seed as usize % 5]);
    let mut seg = |a: (f32, f32), b: (f32, f32), r: f32, c: [u8; 4]| {
        let (x0, x1) = ((a.0.min(b.0) - r).max(0.0) as usize, ((a.0.max(b.0) + r) as usize).min(w - 1));
        let (y0, y1) = ((a.1.min(b.1) - r).max(0.0) as usize, ((a.1.max(b.1) + r) as usize).min(h - 1));
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l2 = (dx * dx + dy * dy).max(1e-6);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let t = (((x as f32 - a.0) * dx + (y as f32 - a.1) * dy) / l2).clamp(0.0, 1.0);
                let (ex, ey) = (x as f32 - a.0 - t * dx, y as f32 - a.1 - t * dy);
                if ex * ex + ey * ey <= r * r {
                    px[(y * w + x) * 4..][..4].copy_from_slice(&c);
                }
            }
        }
    };
    seg(neck, hip, u * 0.85, shirt); // torso
    seg(ls, rs, u * 0.3, shirt);
    seg(lh, rh, u * 0.35, pants);
    for (a, b, c) in [(ls, le, shirt), (rs, re, shirt), (le, lw, skin), (re, rw, skin), (lh, lk, pants), (rh, rk, pants), (lk, la, pants), (rk, ra, pants)] {
        seg(a, b, u * 0.28, c);
    }
    seg(p(0.0, 0.5), p(0.0, 0.5), u * 0.5, skin); // head
}
