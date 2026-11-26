//! Parity vs ONNX Runtime on the exported references (tools/export.sh). Skipped unless MP_DIR is set.
//! Prints "PARITY t<id> maxabs .. rel .." per checkpoint and per head, then decode rows vs the model's [6,56].
//! Runs on ref.safetensors (a test pattern) and, when present, ref_person.safetensors (a render of people from
//! tools/render_people.py: Partii-internal, kept on the machine that made it), which must also find the same people.
use burn::tensor::{Device, Tensor};
use realtime_body_tracking::{decode::OUT, movenet::{Layout, MoveNet, OPS}, st::St};
use std::sync::atomic::Ordering;

fn stats(a: &[f32], b: &[f32]) -> (f32, f32) {
    let m = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let s = b.iter().map(|x| x.abs()).fold(0f32, f32::max).max(1e-6);
    (m, m / s)
}

#[test]
fn movenet_matches_onnx() {
    let Ok(dir) = std::env::var("MP_DIR") else { eprintln!("MP_DIR not set: skipped"); return };
    for (r, tag) in refs(&dir) {
        check(&dir, r, Device::flex(), &format!("flex{tag}"), Layout::Nchw, 1e-3, 2e-3);
        check(&dir, r, Device::flex(), &format!("flex-nhwc{tag}"), Layout::Nhwc, 1e-3, 2e-3);
    }
}

/// wgpu (WebGPU / Vulkan / Metal). On CI: lavapipe (software Vulkan). Skipped unless POSE_GPU=1.
#[cfg(feature = "gpu-core")]
#[test]
fn movenet_wgpu_matches_onnx() {
    let Ok(dir) = std::env::var("MP_DIR") else { eprintln!("MP_DIR not set: skipped"); return };
    if std::env::var("POSE_GPU").as_deref() != Ok("1") { eprintln!("POSE_GPU!=1: skipped"); return }
    let dev = Device::from(burn::backend::wgpu::WgpuDevice::default());
    for (r, tag) in refs(&dir) {
        check(&dir, r, dev.clone(), &format!("wgpu{tag}"), Layout::Nchw, 2e-3, 5e-3);
        check(&dir, r, dev.clone(), &format!("wgpu-nhwc{tag}"), Layout::Nhwc, 2e-3, 5e-3);
    }
}

/// The reference files present in `dir`, with a label suffix.
fn refs(dir: &str) -> Vec<(&'static str, &'static str)> {
    let mut v = vec![("ref.safetensors", "")];
    if std::path::Path::new(&format!("{dir}/ref_person.safetensors")).exists() {
        v.push(("ref_person.safetensors", " person"));
    }
    v
}

fn check(dir: &str, ref_file: &str, dev: Device, label: &str, layout: Layout, tol_rel: f32, tol_dec: f32) {
    let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{f}: {e}"));
    let t0 = std::time::Instant::now();
    let net = MoveNet::load_with(&String::from_utf8(rd("movenet_mp.spec.json")).unwrap(), &rd("movenet_mp.safetensors"), &dev, layout).unwrap();
    println!("load {:?}", t0.elapsed());
    let r = St::parse(&rd(ref_file)).unwrap();
    let rgb: Vec<u8> = r.tensors["input"].1.iter().map(|v| *v as u8).collect();
    let ids: Vec<usize> = r.tensors.keys().filter_map(|k| k.strip_prefix('t')?.parse().ok()).collect();
    let x = net.preprocess(&rgb);
    OPS.store(0, Ordering::Relaxed);
    let t1 = std::time::Instant::now();
    let out = net.forward(x, &ids);
    let mut worst = 0f32;
    let mut ids_sorted = ids.clone();
    ids_sorted.sort();
    for id in ids_sorted {
        let t = if layout == Layout::Nhwc { out[&id].clone().permute([0, 3, 1, 2]) } else { out[&id].clone() };
        let got: Vec<f32> = t.into_data().to_vec().unwrap();
        let (shape, want) = &r.tensors[&format!("t{id}")];
        assert_eq!(got.len(), want.len(), "t{id} size, ref shape {shape:?}, got {:?}", out[&id].dims());
        let (m, rel) = stats(&got, want);
        let head = net.head_ids().contains(&id);
        println!("PARITY {label} t{id}{} {:?} maxabs {m:.3e} rel {rel:.3e}", if head { " (head)" } else { "" }, shape);
        worst = worst.max(rel);
    }
    println!("forward {:?} ops {}", t1.elapsed(), OPS.load(Ordering::Relaxed));
    println!("PARITY {label} worst rel {worst:.3e}");
    assert!(worst < tol_rel, "{label}: worst rel {worst}");

    // decode vs the model's own post-processing
    let rows = pollster::block_on(net.run(&rgb)).unwrap();
    let want = &r.tensors["final"].1;
    let mut dmax = 0f32;
    for (p, row) in rows.iter().enumerate() {
        let w = &want[p * OUT..(p + 1) * OUT];
        let (m, _) = stats(row, w);
        println!("DECODE {label} person {p}: maxabs {m:.3e} score {:.4} vs {:.4}", row[OUT - 1], w[OUT - 1]);
        if m > 1e-3 {
            println!("  ours {:?}\n  onnx {:?}", &row[..], w);
        }
        dmax = dmax.max(m);
    }
    let t2 = std::time::Instant::now();
    for _ in 0..5 {
        pollster::block_on(net.run(&rgb)).unwrap();
    }
    println!("run x5 {:?} per frame ({label}, threads {:?})", t2.elapsed() / 5, std::env::var("RAYON_NUM_THREADS"));
    let _ = Tensor::<1>::zeros([1], &dev);
    assert!(dmax < tol_dec, "{label}: decode maxabs {dmax}");
    // people above a typical game threshold: ours and the model's own must agree; a person render must find someone
    let n = |rows: &mut dyn Iterator<Item = f32>| rows.filter(|s| *s > 0.2).count();
    let (ours, onnx) = (n(&mut rows.iter().map(|r| r[OUT - 1])), n(&mut want.chunks(OUT).map(|r| r[OUT - 1])));
    println!("PEOPLE {label}: ours {ours} onnx {onnx} (score > 0.2)");
    assert_eq!(ours, onnx, "{label}: people count");
    if ref_file.contains("person") {
        assert!(onnx > 0, "{label}: the person render finds nobody (bad render?)");
    }
}
