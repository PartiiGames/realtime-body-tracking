//! Where pose's frame time goes on the GPU backend: CPU phases (letterbox, upload, graph build, decode, tracker + One
//! Euro) vs the GPU sync wait, plus GPU-busy time two ways (cubecl's device timestamps):
//!   window: a device-time profile window over upload + forward + readback (first pass start .. last pass end on the
//!           GPU clock; includes GPU idle gaps between passes, so an upper bound on busy time)
//!   kern:   every kernel timed on its own (TimingRequest::Resolved: kernels run one at a time, each on the device
//!           clock); their sum per frame is the GPU-busy time with no gaps (a lower bound, no overlap)
//! Headless: frames come from a video file (AVAssetReader), no camera, no window.
//!   cargo run --release --features camera,face --example gpu_split -- <mp dir> <video> <mode> [frames|secs] [hz] [side]
//!     [faces] [face dir]
//!   faces: face-landmark crops per frame after the body (0 = body only; 4 = Sterling's 4-person target). The test
//!   video has one dancer, so the first person's crop is used N times (same cost as N people: one batched forward).
//!   mode split: `frames` frames as fast as possible, phases + window on alternate frames
//!   mode kern:  `frames` frames with every kernel timed
//!   mode paced: run `secs` seconds at `hz` (the host's camera rate; video looped), print READY after warm-up,
//!               pose ms p50/p99 per 5 s and a final JSON line (for the contention test)
fn main() {
    #[cfg(not(all(feature = "camera", feature = "gpu", feature = "face", target_vendor = "apple")))]
    {
        eprintln!("needs --features camera,face (and gpu) on macOS/iOS");
        std::process::exit(2);
    }
    #[cfg(all(feature = "camera", feature = "gpu", feature = "face", target_vendor = "apple"))]
    imp::run();
}

#[cfg(all(feature = "camera", feature = "gpu", feature = "face", target_vendor = "apple"))]
mod imp {
    use burn::tensor::{Device, ProfileOptions, Tensor};
    use burn_cubecl::cubecl::logging::{Duration as CDuration, LaunchObservation, LaunchObserver, TimingMethod, TimingRequest};
    use realtime_body_tracking::capture::read_video_while;
    use realtime_body_tracking::decode::{self, Heads};
    use realtime_body_tracking::face::{self, Crop, FaceMesh};
    use realtime_body_tracking::movenet::{Layout, MoveNet};
    use realtime_body_tracking::native::{Frame, letterbox};
    use realtime_body_tracking::one_euro::{OneEuro, Params};
    use realtime_body_tracking::skeleton;
    use realtime_body_tracking::track::Tracker;
    use std::collections::HashMap;
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct Kern {
        on: AtomicBool,
        // (frame sum ms, kernels, system-timed fallbacks), per-kernel-name totals
        cur: Mutex<(f64, u32, u32)>,
        names: Mutex<HashMap<&'static str, (f64, u32)>>,
    }
    impl LaunchObserver for Kern {
        fn launched(&self, _k: &'static str) {}
        fn timing(&self) -> TimingRequest {
            TimingRequest::Resolved
        }
        fn timed(&self, k: &'static str, d: CDuration, m: TimingMethod) {
            if !self.on.load(Ordering::Relaxed) {
                return;
            }
            let ms = d.as_secs_f64() * 1000.0;
            let mut c = self.cur.lock().unwrap();
            c.0 += ms;
            c.1 += 1;
            if m != TimingMethod::Device {
                c.2 += 1;
            }
            let mut n = self.names.lock().unwrap();
            let e = n.entry(k).or_default();
            e.0 += ms;
            e.1 += 1;
        }
    }

    struct St {
        net: MoveNet,
        dev: Device,
        side: u32,
        buf: Vec<u8>,
        tracker: Tracker,
        smooth: HashMap<u32, [[OneEuro; 2]; skeleton::N]>,
        face: Option<FaceMesh>,
        faces: usize,
        fbuf: Vec<u8>,
    }

    /// Per-frame phase times, ms.
    #[derive(Default, Clone, Copy)]
    struct Ph {
        lb: f64,
        pre: f64,
        fwd: f64,
        rb: f64,
        dec: f64,
        post: f64,
        total: f64,
        gpu_window: f64,
        /// face crops: sample (CPU) and forward + readback, ms
        fsample: f64,
        fnet: f64,
        people: usize,
    }

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1000.0
    }

    impl St {
        /// The same steps as native::Pose::frame, timed one by one.
        fn frame(&mut self, f: &Frame, window: bool) -> Ph {
            let mut p = Ph::default();
            let t0 = Instant::now();
            let mut buf = std::mem::take(&mut self.buf);
            let (scale, pad_x, pad_y) = letterbox(f, self.side, &mut buf);
            p.lb = ms(t0);
            let net = &self.net;
            let mut inner = |p: &mut Ph| -> (Vec<f32>, Vec<usize>, usize, usize) {
                let t = Instant::now();
                let x = net.preprocess(&buf);
                p.pre = ms(t);
                let t = Instant::now();
                let out = net.forward(x, &[]);
                let heads = net.head_ids();
                let parts: Vec<Tensor<1>> = heads.iter().map(|h| out[h].clone().flatten::<1>(0, 3)).collect();
                let lens: Vec<usize> = parts.iter().map(|q| q.dims()[0]).collect();
                let d = out[&heads[0]].dims();
                let (gh, gw) = if net.layout() == Layout::Nhwc { (d[1], d[2]) } else { (d[2], d[3]) };
                let all = Tensor::<1>::cat(parts, 0);
                p.fwd = ms(t);
                let t = Instant::now();
                let v = pollster::block_on(all.into_data_async()).unwrap().try_to_vec::<f32>().unwrap();
                p.rb = ms(t);
                (v, lens, gh, gw)
            };
            let (v, lens, gh, gw) = if window {
                let mut pp = p;
                let (v, d) = self.dev.profile_with(ProfileOptions::default().flush(), || inner(&mut pp)).unwrap();
                pp.gpu_window = pollster::block_on(d.resolve()).map(|t| t.duration().as_secs_f64() * 1000.0).unwrap_or(-1.0);
                p = pp;
                v
            } else {
                inner(&mut p)
            };
            self.buf = buf;
            let t = Instant::now();
            let mut s = Vec::new();
            let mut o = 0;
            for l in &lens {
                s.push(&v[o..o + l]);
                o += l;
            }
            let hd = Heads { h: gh, w: gw, hwc: self.net.layout() == Layout::Nhwc, center: s[0], kpt_heat: s[1], kpt_regress: s[2], kpt_offset: s[3], box_scale: s[4], box_offset: s[5] };
            let rows = decode::decode(&hd);
            p.dec = ms(t);
            let t = Instant::now();
            let dets = decode::people(&rows, 0.2);
            let ids = self.tracker.update(&dets);
            let live: Vec<u32> = self.tracker.tracks.iter().map(|t| t.id).collect();
            self.smooth.retain(|id, _| live.contains(id));
            let (sd, w, h) = (self.side as f32, f.width as f32, f.height as f32);
            let ts = f.t_ms / 1000.0;
            for (id, di) in &ids {
                let d = &dets[*di];
                let fl = self.smooth.entry(*id).or_insert_with(|| [[OneEuro::default(); 2]; skeleton::N]);
                for (k, j) in d.joints.iter().enumerate() {
                    let x = ((j[1] * sd - pad_x) / scale) / w;
                    let y = ((j[0] * sd - pad_y) / scale) / h;
                    std::hint::black_box((fl[k][0].filter(&Params::DANCE, ts, x), fl[k][1].filter(&Params::DANCE, ts, y)));
                }
            }
            p.post = ms(t);
            p.people = ids.len();
            if let (Some(fm), true) = (&self.face, self.faces > 0) {
                let t = Instant::now();
                // the first person's face crop (frame px), else a centred one
                let crop = dets.first().and_then(|d| {
                    let mut j = [[0f32; 3]; skeleton::N];
                    for (k, q) in d.joints.iter().enumerate() {
                        j[k] = [((q[1] * sd - pad_x) / scale), ((q[0] * sd - pad_y) / scale), q[2]];
                    }
                    face::crop_for(&j)
                });
                let crop = crop.unwrap_or(Crop { cx: w / 2.0, cy: h / 3.0, side: h / 3.0, theta: 0.0 });
                self.fbuf.clear();
                for _ in 0..self.faces {
                    face::sample(f.px, f.width as usize, f.height as usize, f.stride as usize, 2, 0, &crop, &mut self.fbuf);
                }
                p.fsample = ms(t);
                let t = Instant::now();
                let o = pollster::block_on(fm.run(&self.fbuf)).unwrap();
                std::hint::black_box(o);
                p.fnet = ms(t);
            }
            p.total = ms(t0);
            p
        }
    }

    fn pct(v: &mut Vec<f64>, q: f64) -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f64 * q).round() as usize]
    }

    fn summary(tag: &str, ph: &[Ph]) -> String {
        let col = |f: fn(&Ph) -> f64| ph.iter().map(f).collect::<Vec<f64>>();
        let mut o = format!("{{\"tag\":\"{tag}\",\"n\":{}", ph.len());
        let cols: [(&str, fn(&Ph) -> f64); 10] = [
            ("lb", |p| p.lb), ("pre", |p| p.pre), ("fwd", |p| p.fwd), ("rb", |p| p.rb), ("dec", |p| p.dec), ("post", |p| p.post),
            ("fsample", |p| p.fsample), ("fnet", |p| p.fnet), ("total", |p| p.total), ("gpu_window", |p| p.gpu_window),
        ];
        for (n, f) in cols {
            let mut v = col(f);
            v.retain(|x| *x >= 0.0);
            o.push_str(&format!(",\"{n}_p50\":{:.3},\"{n}_p90\":{:.3},\"{n}_p99\":{:.3}", pct(&mut v, 0.5), pct(&mut v, 0.9), pct(&mut v, 0.99)));
        }
        let ppl = ph.iter().map(|p| p.people).sum::<usize>() as f64 / ph.len().max(1) as f64;
        o.push_str(&format!(",\"people_mean\":{ppl:.2}}}"));
        o
    }

    /// Frames from the video, looping, until `f` returns false.
    fn frames(video: &str, mut f: impl FnMut(&Frame) -> bool) {
        let mut go = true;
        while go {
            let mut any = false;
            read_video_while(video, 0, |fr| {
                any = true;
                go = f(&fr);
                go
            })
            .unwrap();
            if !any {
                panic!("no frames in {video}");
            }
        }
    }

    pub fn run() {
        let a: Vec<String> = std::env::args().collect();
        let (dir, video, mode) = (&a[1], &a[2], a[3].as_str());
        let n_arg: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(300.0);
        let hz: f64 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(30.0);
        let side: u32 = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(256);
        let faces: usize = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(0);
        let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap();
        let dev = Device::from(burn::backend::wgpu::WgpuDevice::default());
        let net = MoveNet::load_with(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"), &dev, Layout::Nhwc).unwrap();
        let face = if faces > 0 {
            let fd = a.get(8).expect("faces > 0 needs the face dir (face.spec.json + face.safetensors)");
            let rf = |f: &str| std::fs::read(format!("{fd}/{f}")).unwrap();
            Some(FaceMesh::load(&String::from_utf8(rf("face.spec.json")).unwrap(), &rf("face.safetensors"), &dev).unwrap())
        } else {
            None
        };
        let mut st = St { net, dev, side, buf: Vec::new(), tracker: Tracker::default(), smooth: HashMap::new(), face, faces, fbuf: Vec::new() };
        // warm-up: kernel compile + Metal autotune (30 frames)
        let t = Instant::now();
        let mut k = 0;
        frames(video, |f| {
            st.frame(f, false);
            k += 1;
            k < 30
        });
        println!("WARM 30 frames {:.0} ms side {side} faces {faces}", ms(t));
        std::io::stdout().flush().ok();
        match mode {
            "split" => {
                let n = n_arg as usize;
                let (mut plain, mut win) = (Vec::new(), Vec::new());
                let mut i = 0;
                frames(video, |f| {
                    let w = i % 2 == 1;
                    let p = st.frame(f, w);
                    if w { win.push(p) } else { plain.push(p) }
                    i += 1;
                    if i % 100 == 0 {
                        println!("progress: {i}/{n}");
                    }
                    i < n
                });
                println!("SPLIT {}", summary("plain", &plain));
                println!("SPLIT {}", summary("window", &win));
            }
            "kern" => {
                let n = n_arg as usize;
                let obs = Arc::new(Kern::default());
                let _g = LaunchObservation::new(obs.clone());
                let (mut sums, mut cnts, mut sys, mut ph) = (Vec::new(), Vec::new(), 0u32, Vec::new());
                let mut i = 0;
                frames(video, |f| {
                    // first 10 observed frames warm the timed path; not counted
                    obs.on.store(true, Ordering::Relaxed);
                    *obs.cur.lock().unwrap() = (0.0, 0, 0);
                    let p = st.frame(f, false);
                    let c = *obs.cur.lock().unwrap();
                    if i >= 10 {
                        sums.push(c.0);
                        cnts.push(c.1 as f64);
                        sys += c.2;
                        ph.push(p);
                    } else {
                        obs.names.lock().unwrap().clear();
                    }
                    i += 1;
                    if i % 50 == 0 {
                        println!("progress: {i}/{n}");
                    }
                    i < n + 10
                });
                obs.on.store(false, Ordering::Relaxed);
                let nf = sums.len().max(1) as f64;
                println!("KERN {{\"n\":{},\"gpu_busy_p50\":{:.3},\"gpu_busy_p90\":{:.3},\"kernels_p50\":{},\"system_timed\":{sys}}}",
                    sums.len(), pct(&mut sums.clone(), 0.5), pct(&mut sums, 0.9), pct(&mut cnts, 0.5));
                println!("KERN {}", summary("kern-serialised", &ph));
                let mut names: Vec<_> = obs.names.lock().unwrap().iter().map(|(k, v)| (*k, *v)).collect();
                names.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                for (k, (t, c)) in names.iter().take(12) {
                    let short: String = k.rsplit("::").next().unwrap_or(k).chars().take(60).collect();
                    println!("KERN top {:>7.3} ms/frame {:>5.1} launches/frame {short}", t / nf, *c as f64 / nf);
                }
            }
            "paced" => {
                let secs = n_arg;
                let period = Duration::from_secs_f64(1.0 / hz);
                println!("READY hz {hz} side {side} faces {faces} secs {secs}");
                std::io::stdout().flush().ok();
                let t0 = Instant::now();
                let mut next = Instant::now();
                let (mut all, mut win, mut late) = (Vec::new(), Vec::new(), 0u32);
                let mut last_print = Instant::now();
                frames(video, |f| {
                    let now = Instant::now();
                    if now < next {
                        std::thread::sleep(next - now);
                    } else if now > next + period {
                        late += 1;
                        next = now;
                    }
                    next += period;
                    let p = st.frame(f, false);
                    all.push(p);
                    win.push(p.total);
                    if last_print.elapsed().as_secs_f64() >= 5.0 {
                        println!("progress: t {:.0} s pose ms p50 {:.2} p99 {:.2} n {}", t0.elapsed().as_secs_f64(), pct(&mut win, 0.5), pct(&mut win, 0.99), win.len());
                        std::io::stdout().flush().ok();
                        win.clear();
                        last_print = Instant::now();
                    }
                    t0.elapsed().as_secs_f64() < secs
                });
                let el = t0.elapsed().as_secs_f64();
                let s = summary("paced", &all);
                println!("PACED {{\"hz\":{hz},\"side\":{side},\"faces\":{faces},\"fps\":{:.2},\"late\":{late},\"s\":{s}}}", all.len() as f64 / el);
            }
            m => panic!("mode {m}?"),
        }
        std::io::stdout().flush().ok();
    }
}
