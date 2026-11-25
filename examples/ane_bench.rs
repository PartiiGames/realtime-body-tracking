//! Backend::Ane (Core ML, Neural Engine) vs Backend::Gpu (burn, Metal) through the public Pose API, the whole per-frame
//! path: body (letterbox + MoveNet + decode + tracker + One Euro), heads (face crops + face net + fit) and world
//! (BlazePose crops + landmark net + 3D), for 1 person (the video frame) and 4 people (a 2x2 composite of the video).
//! 1. Parity: body joints on ref_person and on video / composite frames (PCK within 1% / 2% of the frame); heads and
//!    world from the SAME people on both backends (angles in degrees; world joints mm; image landmarks px).
//! 2. Timing, ABAB in one process: per round Metal then ANE, 1 then 4 people; p50 / p90 / p99 per stage and total,
//!    per round with load1 and the top CPU process (the pooled SUMMARY is secondary).
//!   cargo run --release --features camera,face,blaze,coreml,internals --example ane_bench -- \
//!     <mp dir> <video> <coreml dir> <face dir> <blaze dir> [rounds] [frames per run] [variant]
fn main() {
    #[cfg(not(all(feature = "camera", feature = "face", feature = "blaze", feature = "coreml", target_vendor = "apple")))]
    {
        eprintln!("needs --features camera,face,blaze,coreml on macOS/iOS");
        std::process::exit(2);
    }
    #[cfg(all(feature = "camera", feature = "face", feature = "blaze", feature = "coreml", target_vendor = "apple"))]
    imp::run();
}

#[cfg(all(feature = "camera", feature = "face", feature = "blaze", feature = "coreml", target_vendor = "apple"))]
mod imp {
    use realtime_body_tracking::capture::read_video_while;
    use realtime_body_tracking::native::{Backend, CoreMlModels, Frame, PixelFormat, Pose, PoseFrame, PoseOpts};
    use realtime_body_tracking::st::St;
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    fn pct(v: &[f64], q: f64) -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        let mut v = v.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f64 * q).round() as usize]
    }
    fn q3(v: &[f64]) -> String {
        format!("[{:.2},{:.2},{:.2}]", pct(v, 0.5), pct(v, 0.9), pct(v, 0.99))
    }

    /// An owned frame.
    struct Img {
        px: Vec<u8>,
        fmt: PixelFormat,
        w: u32,
        h: u32,
        stride: u32,
    }
    impl Img {
        fn frame(&self, t_ms: f64) -> Frame<'_> {
            Frame { px: &self.px, format: self.fmt, width: self.w, height: self.h, stride: self.stride, t_ms, mirror: false }
        }
        /// 2x2 composite at the same size: each tile is the source rect (centre crop of `zoom` x the frame) scaled to a
        /// quarter (bilinear-free nearest: compositing is not timed); tiles 1 and 2 mirrored.
        fn quad(&self, zoom: f32) -> Img {
            let (w, h) = (self.w as usize, self.h as usize);
            let (tw, th) = (w / 2, h / 2);
            let (sw, sh) = (w as f32 * zoom, h as f32 * zoom);
            let (x0, y0) = ((w as f32 - sw) * 0.5, (h as f32 - sh) * 0.5);
            let mut px = vec![0u8; w * h * 4];
            for t in 0..4 {
                let (ox, oy) = ((t % 2) * tw, (t / 2) * th);
                let flip = t == 1 || t == 2;
                for y in 0..th {
                    let sy = (y0 + (y as f32 + 0.5) * sh / th as f32) as usize;
                    for x in 0..tw {
                        let xx = if flip { tw - 1 - x } else { x };
                        let sx = (x0 + (xx as f32 + 0.5) * sw / tw as f32) as usize;
                        let s = sy.min(h - 1) * self.stride as usize + sx.min(w - 1) * 4;
                        let d = ((oy + y) * w + ox + x) * 4;
                        px[d..d + 4].copy_from_slice(&self.px[s..s + 4]);
                    }
                }
            }
            Img { px, fmt: self.fmt, w: self.w, h: self.h, stride: self.w * 4 }
        }
    }

    #[derive(Default)]
    struct Body {
        n: usize,
        in1: usize,
        in2: usize,
        err: f64,
        max: f64,
        people: (usize, usize),
    }
    impl Body {
        fn add(&mut self, a: &PoseFrame, b: &PoseFrame) {
            self.people.0 += a.people.len();
            self.people.1 += b.people.len();
            // match people by nearest hip/shoulder centre (both lists are score-sorted, but ties can swap)
            for p in &a.people {
                let c = |q: &realtime_body_tracking::native::Person| {
                    let j = &q.joints;
                    ((j[5][0] + j[6][0] + j[11][0] + j[12][0]) / 4.0, (j[5][1] + j[6][1] + j[11][1] + j[12][1]) / 4.0)
                };
                let (px, py) = c(p);
                let Some(q) = b.people.iter().min_by(|x, y| {
                    let (ax, ay) = c(x);
                    let (bx, by) = c(y);
                    ((ax - px).powi(2) + (ay - py).powi(2)).total_cmp(&((bx - px).powi(2) + (by - py).powi(2)))
                }) else { continue };
                for (j, k) in p.joints.iter().zip(&q.joints) {
                    if j[2] < 0.3 {
                        continue;
                    }
                    let d = ((j[0] - k[0]).abs()).max((j[1] - k[1]).abs()) as f64;
                    self.n += 1;
                    self.in1 += (d <= 0.01) as usize;
                    self.in2 += (d <= 0.02) as usize;
                    self.err += d;
                    self.max = self.max.max(d);
                }
            }
        }
        fn json(&self, tag: &str) -> String {
            let n = self.n.max(1) as f64;
            format!("{{\"tag\":\"{tag}\",\"joints\":{},\"pck1\":{:.4},\"pck2\":{:.4},\"mean_err\":{:.5},\"max_err\":{:.4},\"people_metal\":{},\"people_ane\":{}}}",
                self.n, self.in1 as f64 / n, self.in2 as f64 / n, self.err / n, self.max, self.people.0, self.people.1)
        }
    }

    #[derive(Default)]
    struct Sub {
        head_deg: Vec<f64>,
        world_mm: Vec<f64>,
        img_px: Vec<f64>,
        presence: Vec<f64>,
        some: (usize, usize),
    }
    impl Sub {
        /// heads and world from the same people on both backends
        fn add(&mut self, a: &mut Pose, b: &mut Pose, f: &Frame, people: &[realtime_body_tracking::native::Person]) {
            let ha = pollster::block_on(a.heads(f, people)).unwrap();
            let hb = pollster::block_on(b.heads(f, people)).unwrap();
            for (x, y) in ha.iter().zip(&hb) {
                if let (Some(x), Some(y)) = (x, y) {
                    self.head_deg.push((x.yaw - y.yaw).abs().max((x.pitch - y.pitch).abs()).max((x.roll - y.roll).abs()) as f64);
                }
            }
            let wa = pollster::block_on(a.world(f, people)).unwrap();
            let wb = pollster::block_on(b.world(f, people)).unwrap();
            for (x, y) in wa.iter().zip(&wb) {
                self.some.0 += x.is_some() as usize;
                self.some.1 += y.is_some() as usize;
                if let (Some(x), Some(y)) = (x, y) {
                    self.presence.push((x.presence - y.presence).abs() as f64);
                    for k in 0..x.joints.len() {
                        if x.vis[k] < 0.5 {
                            continue;
                        }
                        let d = (0..3).map(|c| (x.joints[k][c] - y.joints[k][c]).abs()).fold(0f32, f32::max);
                        self.world_mm.push(d as f64 * 1000.0);
                        let dx = (x.img[k][0] - y.img[k][0]).abs() * f.width as f32;
                        let dy = (x.img[k][1] - y.img[k][1]).abs() * f.height as f32;
                        self.img_px.push(dx.max(dy) as f64);
                    }
                }
            }
        }
        fn json(&self, tag: &str) -> String {
            format!("{{\"tag\":\"{tag}\",\"heads\":{},\"head_deg_p50_p90_p99\":{},\"bodies3d_metal\":{},\"bodies3d_ane\":{},\"world_joints\":{},\"world_mm_p50_p90_p99\":{},\"world_mm_max\":{:.1},\"img_px_p50_p90_p99\":{},\"img_px_max\":{:.2},\"presence_diff_max\":{:.4}}}",
                self.head_deg.len(), q3(&self.head_deg), self.some.0, self.some.1, self.world_mm.len(), q3(&self.world_mm), pct(&self.world_mm, 1.0),
                q3(&self.img_px), pct(&self.img_px, 1.0), pct(&self.presence, 1.0))
        }
    }

    /// load1 and the top CPU process (runs are not behind a clean gate: noisy rounds must be visible)
    fn sys() -> String {
        let sh = |c: &str| {
            std::process::Command::new("/bin/sh").arg("-c").arg(c).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
        };
        let l = sh("sysctl -n vm.loadavg");
        let l1 = l.trim_matches(|c| c == '{' || c == '}' || c == ' ').split_whitespace().next().unwrap_or("?").to_string();
        let top: String = sh("ps -Ao pcpu=,comm= -r | head -1").split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
        format!("load1 {l1} top \"{top}\"")
    }

    pub fn run() {
        let a: Vec<String> = std::env::args().collect();
        let (mp, video, cm, fd, bd) = (&a[1], &a[2], &a[3], &a[4], &a[5]);
        let rounds: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);
        let frames: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(150);
        let var = a.get(8).cloned().unwrap_or("lite".into());
        let rd = |d: &str, f: &str| std::fs::read(format!("{d}/{f}")).unwrap_or_else(|e| panic!("{d}/{f}: {e}"));
        let spec = String::from_utf8(rd(mp, "movenet_mp.spec.json")).unwrap();
        let w = rd(mp, "movenet_mp.safetensors");
        let pk = |n: &str| PathBuf::from(format!("{cm}/{n}.mlpackage"));
        let models = CoreMlModels {
            body: pk("movenet_mp"),
            body_side: 256,
            face: vec![(1, pk("face_b1")), (4, pk("face_b4"))],
            blaze: vec![(1, pk(&format!("blaze_{var}_b1"))), (4, pk(&format!("blaze_{var}_b4")))],
            cache_dir: Some(PathBuf::from(format!("{cm}/compiled"))),
        };
        let t = Instant::now();
        let mut metal = pollster::block_on(Pose::new_with(&spec, &w, PoseOpts { backend: Backend::Gpu, ..Default::default() }, None)).unwrap();
        println!("NEW metal {:.0} ms {:?}", t.elapsed().as_secs_f64() * 1000.0, metal.info());
        let t = Instant::now();
        let mut ane = pollster::block_on(Pose::new_with(&spec, &w, PoseOpts { backend: Backend::Ane, ..Default::default() }, Some(&models))).unwrap();
        println!("NEW ane {:.0} ms (compile once + load + warm-up) {:?}", t.elapsed().as_secs_f64() * 1000.0, ane.info());
        let t = Instant::now();
        let auto = pollster::block_on(Pose::new_with(&spec, &w, PoseOpts::default(), Some(&models))).unwrap();
        println!("NEW auto {:.0} ms picked {:?} tried {:?}", t.elapsed().as_secs_f64() * 1000.0, auto.info().backend, auto.info().tried);
        drop(auto);
        let fspec = String::from_utf8(rd(fd, "face.spec.json")).unwrap();
        metal.load_face(&fspec, &rd(fd, "face.safetensors")).unwrap();
        let bspec = String::from_utf8(rd(bd, &format!("blaze_{var}.spec.json"))).unwrap();
        metal.load_blaze(&bspec, &rd(bd, &format!("blaze_{var}.safetensors"))).unwrap();
        let t = Instant::now();
        ane.load_face_coreml(&models).unwrap();
        ane.load_blaze_coreml(&models).unwrap();
        println!("NEW ane sub-models {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);

        // frames in memory (decode is not part of the timing)
        let mut one: Vec<Img> = Vec::new();
        read_video_while(video, 40, |f| {
            one.push(Img { px: f.px.to_vec(), fmt: f.format, w: f.width, h: f.height, stride: f.stride });
            true
        })
        .unwrap();
        println!("FRAMES {} of {}x{} {:?}", one.len(), one[0].w, one[0].h, one[0].fmt);
        // the 4-person composite: the zoom where MoveNet (Metal) finds 4 people most often
        let mut best = (0usize, 1.0f32);
        for zoom in [1.0f32, 0.8, 0.65, 0.5] {
            metal.reset();
            let mut c4 = 0;
            let mut hist = [0usize; 7];
            for (i, f) in one.iter().enumerate() {
                let q = f.quad(zoom);
                let n = pollster::block_on(metal.frame(&q.frame(i as f64 * 33.3))).unwrap().people.len();
                hist[n.min(6)] += 1;
                c4 += (n == 4) as usize;
            }
            println!("QUAD zoom {zoom} frames with 4 people {c4}/{} people histogram {hist:?}", one.len());
            if c4 > best.0 {
                best = (c4, zoom);
            }
        }
        let four: Vec<Img> = one.iter().map(|f| f.quad(best.1)).collect();
        println!("QUAD picked zoom {} ({} of {} frames have all 4)", best.1, best.0, one.len());

        // --- parity
        let r = St::parse(&rd(mp, "ref_person.safetensors")).unwrap();
        let rgb: Vec<u8> = r.tensors["input"].1.iter().map(|v| *v as u8).collect();
        let side = ((rgb.len() / 3) as f64).sqrt() as u32;
        let mut px = vec![0u8; (side * side * 4) as usize];
        for i in 0..(side * side) as usize {
            px[i * 4..i * 4 + 4].copy_from_slice(&[rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], 255]);
        }
        let refimg = Img { px, fmt: PixelFormat::Rgba8, w: side, h: side, stride: side * 4 };
        for (tag, set) in [("ref_person", std::slice::from_ref(&refimg)), ("video", &one[..]), ("quad4", &four[..])] {
            let (mut b, mut s) = (Body::default(), Sub::default());
            for (i, im) in set.iter().enumerate() {
                metal.reset();
                ane.reset();
                let f = im.frame(i as f64 * 33.3);
                let oa = pollster::block_on(metal.frame(&f)).unwrap();
                let ob = pollster::block_on(ane.frame(&f)).unwrap();
                b.add(&oa, &ob);
                s.add(&mut metal, &mut ane, &f, &oa.people);
            }
            println!("PARITY body {}", b.json(tag));
            println!("PARITY sub {}", s.json(tag));
        }
        std::io::stdout().flush().ok();

        // --- timing, ABAB
        let mut all: BTreeMap<String, [Vec<f64>; 4]> = Default::default();
        let mut ppl: BTreeMap<String, [usize; 7]> = Default::default();
        for round in 0..rounds {
            for (name, pose) in [("metal", &mut metal), ("ane", &mut ane)] {
                for (np, set) in [(1usize, &one), (4, &four)] {
                    pose.reset();
                    let mut st: [Vec<f64>; 4] = Default::default();
                    let mut hist = [0usize; 7];
                    for i in 0..frames + 10 {
                        let f = set[i % set.len()].frame(i as f64 * 33.3);
                        let t0 = Instant::now();
                        let out = pollster::block_on(pose.frame(&f)).unwrap();
                        let t1 = Instant::now();
                        std::hint::black_box(pollster::block_on(pose.heads(&f, &out.people)).unwrap());
                        let t2 = Instant::now();
                        std::hint::black_box(pollster::block_on(pose.world(&f, &out.people)).unwrap());
                        let t3 = Instant::now();
                        if i >= 10 {
                            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1000.0;
                            st[0].push(ms(t0, t1));
                            st[1].push(ms(t1, t2));
                            st[2].push(ms(t2, t3));
                            st[3].push(ms(t0, t3));
                            hist[out.people.len().min(6)] += 1;
                        }
                    }
                    let key = format!("{name} people {np}");
                    println!("TIME r{round} {key} body {} heads {} world {} total {} people {hist:?} {}", q3(&st[0]), q3(&st[1]), q3(&st[2]), q3(&st[3]), sys());
                    std::io::stdout().flush().ok();
                    let e = all.entry(key.clone()).or_default();
                    for k in 0..4 {
                        e[k].extend_from_slice(&st[k]);
                    }
                    let h = ppl.entry(key).or_default();
                    for k in 0..7 {
                        h[k] += hist[k];
                    }
                }
            }
            println!("progress: round {}/{rounds} {}", round + 1, sys());
        }
        for (k, st) in &all {
            println!("SUMMARY {{\"cfg\":\"{k}\",\"n\":{},\"p50_p90_p99\":{{\"body\":{},\"heads\":{},\"world\":{},\"total\":{}}},\"people_hist\":{:?}}}",
                st[3].len(), q3(&st[0]), q3(&st[1]), q3(&st[2]), q3(&st[3]), ppl[k]);
        }
    }
}
