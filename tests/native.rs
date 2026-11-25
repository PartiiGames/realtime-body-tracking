//! The native API end to end on the real model: a BGRA camera frame in -> tracked people out, matching the model's own
//! post-processing on the person reference (tools/export.sh). Skipped unless MP_DIR is set.
#![cfg(not(target_arch = "wasm32"))]
use realtime_body_tracking::decode::OUT;
use realtime_body_tracking::native::{Backend, Frame, PixelFormat, Pose, PoseOpts};
use realtime_body_tracking::{decode, skeleton, st::St};

fn run(backend: Backend) {
    let Ok(dir) = std::env::var("MP_DIR") else { eprintln!("MP_DIR not set: skipped"); return };
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    if !std::path::Path::new(&format!("{dir}/ref_person.safetensors")).exists() { eprintln!("no ref_person: skipped"); return }
    let r = St::parse(&rd("ref_person.safetensors")).unwrap();
    let rgb: Vec<u8> = r.tensors["input"].1.iter().map(|v| *v as u8).collect();
    let side = (rgb.len() / 3) as f64;
    let side = side.sqrt() as u32;
    // the reference input as a BGRA frame with row padding (stride > width*4), exactly the model's side: letterbox = identity
    let stride = side * 4 + 16;
    let mut px = vec![0u8; (stride * side) as usize];
    for y in 0..side as usize {
        for x in 0..side as usize {
            let (i, o) = ((y * side as usize + x) * 3, y * stride as usize + x * 4);
            px[o] = rgb[i + 2]; px[o + 1] = rgb[i + 1]; px[o + 2] = rgb[i]; px[o + 3] = 255;
        }
    }
    let t0 = std::time::Instant::now();
    let mut p = pollster::block_on(Pose::new(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"),
        PoseOpts { backend, side, min_score: 0.2, warmup: 3,
            // POSE_DW=1/0 forces the fused depthwise kernel on/off (unset: decided at start)
            dw: std::env::var("POSE_DW").ok().map(|v| v == "1"), ..Default::default() })).unwrap();
    println!("NATIVE {backend:?} new {:?} info {:?}", t0.elapsed(), p.info());
    let want = &r.tensors["final"].1;
    let rows: Vec<[f32; OUT]> = want.chunks(OUT).map(|c| c.try_into().unwrap()).collect();
    let dets = decode::people(&rows, 0.2);
    assert!(!dets.is_empty(), "reference has no person over 0.2");
    let mut f = Frame { px: &px, format: PixelFormat::Bgra8, width: side, height: side, stride, t_ms: 0.0, mirror: false };
    let out = pollster::block_on(p.frame(&f)).unwrap();
    println!("NATIVE {backend:?} frame {:.1} ms people {} json {}", out.ms, out.people.len(), &Pose::to_json(&out)[..160.min(Pose::to_json(&out).len())]);
    assert_eq!(out.people.len(), dets.len());
    // people come out in tracker order (highest person score first), the reference rows in centre-peak order:
    // pair each person with the reference person it matches best
    let err = |pp: &realtime_body_tracking::native::Person, d: &realtime_body_tracking::Pose2D| {
        let mut w = 0f32;
        for k in 0..skeleton::N {
            if d.joints[k][2] < 0.3 { continue }
            w = w.max((pp.joints[k][0] - d.joints[k][1]).abs()).max((pp.joints[k][1] - d.joints[k][0]).abs());
        }
        w
    };
    let mut worst = 0f32;
    for pp in &out.people {
        worst = worst.max(dets.iter().map(|d| err(pp, d)).fold(f32::MAX, f32::min));
    }
    println!("NATIVE {backend:?} worst joint err vs model post-processing {worst:.4} (frame units)");
    assert!(worst < 0.02, "worst {worst}");
    // same frame again, mirrored, 33 ms later: same id, x flipped with left/right swapped
    let id0 = out.people[0].id;
    f.t_ms = 33.0; f.mirror = true;
    let m = pollster::block_on(p.frame(&f)).unwrap();
    assert_eq!(m.people[0].id, id0);
    let (a, b) = (&out.people[0].joints, &m.people[0].joints);
    assert!((b[skeleton::MIRROR[9]][0] - (1.0 - a[9][0])).abs() < 0.02, "mirror: {:?} vs {:?}", b[10], a[9]);
    // ~2 s of frames: steady-state ms
    let mut ms = Vec::new();
    for i in 0..30 { f.t_ms = 66.0 + 33.0 * i as f64; f.mirror = false; ms.push(pollster::block_on(p.frame(&f)).unwrap().ms) }
    ms.sort_by(|a, b| a.total_cmp(b));
    println!("NATIVE {backend:?} side {side} frame ms p50 {:.1} p90 {:.1}", ms[15], ms[27]);
}

#[test]
fn native_cpu_end_to_end() { run(Backend::Cpu) }

#[cfg(feature = "gpu-core")]
#[test]
fn native_gpu_end_to_end() { run(Backend::Gpu) }
