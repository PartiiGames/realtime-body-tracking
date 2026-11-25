//! Native pose speed bench (posii pose-speed): per-stage ms on video frames held in memory (no decode in the timing),
//! one person (the clip as is) or four (quad=1: four moments of the clip tiled 2x2 into one camera-size frame).
//!   cargo run --release --features camera --example speed -- run <mp dir> <video> key=value..
//!     frames=150 passes=2 side=256 half=0 pipe=0 quad=0 dw=auto|0|1 backend=gpu|cpu|auto|ane coreml=<dir> dump=<file>
//!   cargo run .. --example speed -- cmp <ref dump> <dump>     joints vs a reference run (same frames), people found
//! Prints SPEED (frame ms p50/p90, fps, stage p50s), KERN (kernel launches per frame: fmm, its epilogue variant, dwconv,
//! dwconv declines, graph ops), and with cmp, CMP (mean/p95 joint error in frame widths, people per frame).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("cmp") => cmp(&a[2], &a[3]),
        #[cfg(all(feature = "camera", target_vendor = "apple"))]
        Some("run") => run(&a[2..]),
        _ => {
            eprintln!("usage: speed run <mp> <video> k=v.. | speed cmp <ref> <dump> (run needs --features camera on Apple)");
            std::process::exit(2);
        }
    }
}

/// Frames as dumped: per frame, people as [x, y, c] x 17.
fn load(p: &str) -> Vec<Vec<Vec<[f32; 3]>>> {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{p}: {e}")).lines().map(|l| {
        let v: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        v.chunks(51).filter(|c| c.len() == 51).map(|c| (0..17).map(|k| [c[k * 3], c[k * 3 + 1], c[k * 3 + 2]]).collect()).collect()
    }).collect()
}

fn cmp(r: &str, d: &str) {
    let (ra, da) = (load(r), load(d));
    let n = ra.len().min(da.len());
    let (mut errs, mut missing, mut extra, mut pr, mut pd) = (Vec::new(), 0usize, 0usize, 0usize, 0usize);
    for f in 0..n {
        let (a, b) = (&ra[f], &da[f]);
        pr += a.len();
        pd += b.len();
        let mut used = vec![false; b.len()];
        for p in a {
            // nearest unused person by mean distance of joints confident in both
            let mut best: Option<(usize, f32, Vec<f32>)> = None;
            for (j, q) in b.iter().enumerate() {
                if used[j] { continue }
                let e: Vec<f32> = (0..17).filter(|&k| p[k][2] > 0.3 && q[k][2] > 0.3)
                    .map(|k| ((p[k][0] - q[k][0]).abs() + (p[k][1] - q[k][1]).abs()) / 2.0).collect();
                if e.is_empty() { continue }
                let m = e.iter().sum::<f32>() / e.len() as f32;
                if best.as_ref().is_none_or(|b| m < b.1) { best = Some((j, m, e)) }
            }
            match best {
                Some((j, m, e)) if m < 0.05 => { used[j] = true; errs.extend(e) }
                _ => missing += 1,
            }
        }
        extra += used.iter().filter(|u| !**u).count();
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f32| if errs.is_empty() { f32::NAN } else { errs[((errs.len() - 1) as f32 * p) as usize] };
    println!("CMP {d} vs {r}: {n} frames | joint err (frame units, conf>0.3 both) mean {:.5} p50 {:.5} p95 {:.5} max {:.5} over {} joints | people ref {:.2} this {:.2} per frame | unmatched ref {missing} extra {extra}",
        errs.iter().sum::<f32>() / errs.len().max(1) as f32, q(0.5), q(0.95), q(1.0), errs.len(), pr as f32 / n.max(1) as f32, pd as f32 / n.max(1) as f32);
}

#[cfg(all(feature = "camera", target_vendor = "apple"))]
fn run(a: &[String]) {
    use realtime_body_tracking::capture::read_video_while;
    use realtime_body_tracking::movenet::OPS;
    use realtime_body_tracking::native::{Backend, Frame, PixelFormat, Pose, PoseOpts};
    use std::sync::atomic::Ordering;
    use std::time::Instant;
    let (dir, video) = (&a[0], &a[1]);
    let kv = |k: &str, d: &str| -> String {
        a[2..].iter().find_map(|s| s.strip_prefix(&format!("{k}="))).unwrap_or(d).to_string()
    };
    let num = |k: &str, d: u32| kv(k, &d.to_string()).parse::<u32>().unwrap();
    let (nf, passes, side, half, pipe, quad) = (num("frames", 150) as usize, num("passes", 2), num("side", 256), num("half", 0) == 1,
        num("pipe", 0) == 1, num("quad", 0) == 1);
    let backend = match kv("backend", "gpu").as_str() { "cpu" => Backend::Cpu, "auto" => Backend::Auto, "ane" => Backend::Ane, _ => Backend::Gpu };
    // backend=ane: coreml=<dir with movenet_mp.mlpackage> (compiled once into <dir>/compiled)
    let coreml = kv("coreml", "");
    let models = realtime_body_tracking::native::CoreMlModels {
        body: std::path::PathBuf::from(format!("{coreml}/movenet_mp.mlpackage")),
        body_side: 256,
        cache_dir: Some(std::path::PathBuf::from(format!("{coreml}/compiled"))),
        ..Default::default()
    };
    let label = kv("label", "-");
    let dw = match kv("dw", "auto").as_str() { "1" => Some(true), "0" => Some(false), _ => None };

    // frames into memory: quad = four moments (0, 300, 600, 900 frames in) at half size, tiled 2x2
    let (mut frames, mut w, mut h) = (Vec::<Vec<u8>>::new(), 0u32, 0u32);
    let mut segs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); 4];
    let want = if quad { 900 + nf } else { nf };
    let mut i = 0usize;
    read_video_while(video, want as u32, |f| {
        (w, h) = (f.width, f.height);
        let tight: Vec<u8> = (0..f.height as usize).flat_map(|y| f.px[y * f.stride as usize..y * f.stride as usize + f.width as usize * 4].to_vec()).collect();
        if !quad {
            frames.push(tight);
        } else if i % 300 < nf {
            segs[i / 300].push(tight);
        }
        i += 1;
        true
    }).unwrap();
    if quad {
        let n = segs.iter().map(|s| s.len()).min().unwrap();
        let (hw, hh) = (w as usize / 2, h as usize / 2);
        for k in 0..n {
            let mut o = vec![0u8; (w * h * 4) as usize];
            for (q, s) in segs.iter().enumerate() {
                let src = &s[k];
                let (ox, oy) = ((q % 2) * hw, (q / 2) * hh);
                for y in 0..hh {
                    for x in 0..hw {
                        for c in 0..4 {
                            let g = |dx: usize, dy: usize| src[((y * 2 + dy) * w as usize + x * 2 + dx) * 4 + c] as u32;
                            o[((oy + y) * w as usize + ox + x) * 4 + c] = ((g(0, 0) + g(1, 0) + g(0, 1) + g(1, 1) + 2) / 4) as u8;
                        }
                    }
                }
            }
            frames.push(o);
        }
    }
    drop(segs);
    let nf = frames.len();
    assert!(nf > 0, "no frames");
    println!("progress: {nf} frames {w}x{h} in memory (quad {quad})");

    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap();
    let t0 = Instant::now();
    let mut p = pollster::block_on(Pose::new_with(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"),
        PoseOpts { backend, side, half, dw, warmup: 10, ..Default::default() }, (!coreml.is_empty()).then_some(&models))).unwrap();
    println!("{}", p.info().kernels_line());
    println!("POSE new {:.0} ms {:?} dw_gpu {} half {}", t0.elapsed().as_secs_f32() * 1000.0, p.info(), p.net().is_some_and(|n| n.dw_gpu()), p.net().is_some_and(|n| n.half()));

    let fr = |k: usize, t: f64| Frame { px: &frames[k], format: PixelFormat::Bgra8, width: w, height: h, stride: w * 4, t_ms: t, mirror: false };
    // warm the real frame size path (autotune on real shapes is the same; letterbox buffers)
    for k in 0..10.min(nf) {
        pollster::block_on(p.frame(&fr(k, k as f64 * 33.3))).unwrap();
    }
    p.reset();
    #[cfg(feature = "vendor-kernels")]
    let k0 = (burn_cubecl::kernel::fmm_wgsl::launches(), burn_cubecl::kernel::fmm_wgsl::epilogue_launches(),
        burn_cubecl::kernel::dwconv_wgsl::dwconv_launches(), burn_cubecl::kernel::dwconv_wgsl::dwconv_declines());
    OPS.store(0, Ordering::Relaxed);
    let (mut call_ms, mut lat_ms, mut stages, mut dump) = (Vec::new(), Vec::new(), Vec::new(), String::new());
    let mut people = 0usize;
    let mut out_frames = 0usize;
    let push = |o: realtime_body_tracking::native::PoseFrame, lat: &mut Vec<f32>, dump: &mut String, people: &mut usize| {
        lat.push(o.ms);
        *people += o.people.len();
        let mut ps = o.people.clone();
        ps.sort_by_key(|q| q.id);
        for q in &ps {
            for j in &q.joints {
                dump.push_str(&format!("{:.5} {:.5} {:.3} ", j[0], j[1], j[2]));
            }
        }
        dump.push('\n');
    };
    let wall = Instant::now();
    let total = nf * passes as usize;
    for n in 0..total {
        let f = fr(n % nf, n as f64 * 33.3);
        let t = Instant::now();
        if pipe {
            if let Some(o) = pollster::block_on(p.frame_pipelined(&f)).unwrap() {
                push(o, &mut lat_ms, &mut dump, &mut people);
                out_frames += 1;
            }
        } else {
            let o = pollster::block_on(p.frame(&f)).unwrap();
            push(o, &mut lat_ms, &mut dump, &mut people);
            out_frames += 1;
        }
        call_ms.push(t.elapsed().as_secs_f32() * 1000.0);
        stages.push(p.stages());
        if n % 100 == 99 {
            println!("progress: {} frames", n + 1);
        }
    }
    if pipe {
        if let Some(o) = pollster::block_on(p.flush()).unwrap() {
            push(o, &mut lat_ms, &mut dump, &mut people);
            out_frames += 1;
        }
    }
    let wall_s = wall.elapsed().as_secs_f32();
    #[cfg(feature = "vendor-kernels")]
    {
        let fpk = total as u64;
        let k1 = (burn_cubecl::kernel::fmm_wgsl::launches(), burn_cubecl::kernel::fmm_wgsl::epilogue_launches(),
            burn_cubecl::kernel::dwconv_wgsl::dwconv_launches(), burn_cubecl::kernel::dwconv_wgsl::dwconv_declines());
        println!("KERN {label}: per frame fmm {} (epilogue {}) dwconv {} dw-declines {} graph-ops {} | fmm wanted {} dw wanted {}",
            (k1.0 - k0.0) / fpk, (k1.1 - k0.1) / fpk, (k1.2 - k0.2) / fpk, (k1.3 - k0.3) / fpk, OPS.load(Ordering::Relaxed) / fpk,
            burn_cubecl::kernel::fmm_wgsl::wanted(), burn_cubecl::kernel::dwconv_wgsl::wanted());
    }
    let pct = |v: &mut Vec<f32>, q: f32| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f32 * q) as usize]
    };
    let mut st_p50 = [0f32; 6];
    for s in 0..6 {
        let mut v: Vec<f32> = stages.iter().map(|x| x[s]).collect();
        st_p50[s] = pct(&mut v, 0.5);
    }
    let (c50, c90) = (pct(&mut call_ms.clone(), 0.5), pct(&mut call_ms.clone(), 0.9));
    let (l50, l90) = (pct(&mut lat_ms.clone(), 0.5), pct(&mut lat_ms.clone(), 0.9));
    println!("SPEED {label}: side {side} half {half} pipe {pipe} quad {quad} | per call p50 {c50:.2} p90 {c90:.2} ms | latency p50 {l50:.2} p90 {l90:.2} ms | {:.1} fps back-to-back | people/frame {:.2} | stages p50 letterbox {:.2} pre+upload {:.2} record {:.2} read-wait {:.2} decode {:.2} track {:.2}",
        total as f32 / wall_s, people as f32 / out_frames.max(1) as f32, st_p50[0], st_p50[1], st_p50[2], st_p50[3], st_p50[4], st_p50[5]);
    let d = kv("dump", "");
    if !d.is_empty() {
        // first pass only: same frames in every variant
        let first: String = dump.lines().take(nf).map(|l| format!("{l}\n")).collect();
        std::fs::write(&d, first).unwrap();
    }
}
